"""Step-budgeted eight-device residual comparisons on the SWE-PreTrain Qwen3 ladder."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import time

import numpy as np
import torch
import torch.distributed as dist

from baselines.qwen3_130m import train as recipe
from baselines.qwen3_340m.model import CONFIG, METHODS, Qwen3, base
from swe_pretrain import score

STEPS = 61_655
MILESTONES = (6_166, 12_331, 18_496)
BATCH = 32
CONTEXT = CONFIG["seq_len"]
SEED = 0
TOKENS = 64_650_629_491
RANKS = 8


def options():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", required=True, choices=METHODS)
    parser.add_argument("--chord-w-zero-adam", action="store_true",
                        help="Initialize four-head Chord projections at zero and train them with the query Adam group")
    parser.add_argument("--data", required=True, type=Path, help="Root containing train, dev and tokenizer")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--resume", type=Path, help="Completed checkpoint directory")
    parser.add_argument("--freeze-lr", action="store_true",
                        help="On resume, hold all groups at the rates used for the last completed update")
    parser.add_argument("--lr-mult", type=float, default=1.0, help="Scale all three optimizer learning rates")
    parser.add_argument("--schedule-steps", type=int, default=STEPS,
                        help="Total updates in the LR schedule, including any resumed segment")
    parser.add_argument("--stop-step", type=int, default=MILESTONES[-1],
                        help="Absolute end step. Extending past 30%% requires a checkpoint at or beyond 30%%.")
    parser.add_argument("--smoke", action="store_true", help="Two full updates on public data, scoring eight dev sessions")
    args = parser.parse_args()
    if args.freeze_lr and not args.resume:
        parser.error("--freeze-lr requires --resume")
    if args.chord_w_zero_adam and args.method != "chord_multihead":
        parser.error("--chord-w-zero-adam requires --method chord_multihead")
    if not 1 <= args.stop_step <= args.schedule_steps <= STEPS:
        parser.error("stop step outside the schedule")
    if not np.isfinite(args.lr_mult) or args.lr_mult <= 0:
        parser.error("--lr-mult must be finite and positive")
    return args


def sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def dataset(root, smoke):
    train = root / "train"
    tok = root / "tokenizer/tokenizer.json"
    sessions = root / "dev/sessions.jsonl.gz"
    tokens = recipe.load_tokens(train)
    meta = train / ("stats.json" if smoke and not (train / "manifest.json").exists() else "manifest.json")
    manifest = json.loads(meta.read_text())
    if len(tokens) != manifest["tokens"] or len(tokens) < BATCH * CONTEXT:
        raise ValueError("training token buffer size differs from the manifest or is too small")
    if not smoke:
        spec = json.loads((Path(__file__).resolve().parents[2] / "data/mix_sources.json").read_text())
        expected = [(s["source"], s["expected_sessions"], s["expected_bytes"], s["expected_tokens"])
                    for s in spec["sources"]]
        actual = [(s["source"], s["sessions"], s["bytes"], s["tokens"]) for s in manifest["sources"]]
        if actual != expected or len(tokens) != TOKENS or manifest["sessions"] != 1_756_559:
            raise ValueError("expected the full official 21-source mix in its published order")
    return tokens, dict(manifest=sha256(meta), tokenizer=sha256(tok), dev=sha256(sessions),
                        offsets=sha256(train / "offsets.npy"))


def save_checkpoint(path, model, opt, step, experiment, rank):
    """All ranks have identical master parameters and optimizer states. Commit only after the last shard."""
    tmp = path.with_suffix(".incomplete")
    if rank == 0:
        tmp.mkdir(parents=True, exist_ok=False)
    dist.barrier()
    torch.save(dict(torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state()), tmp / f"rng-{rank}.pt")
    if rank == 0:
        torch.save(model.state_dict(), tmp / "model.pt")
        torch.save(opt.state_dict(), tmp / "optimizer.pt")
        shutil.copyfile(experiment["tokenizer"], tmp / "tokenizer.json")
    dist.barrier()
    if rank == 0:
        config = dict(experiment["identity"], step=step, next_window=step * BATCH,
                      tokens_seen=step * BATCH * CONTEXT)
        (tmp / "config.json").write_text(json.dumps(config, indent=2) + "\n")
        tmp.rename(path)
    dist.barrier()


def restore(path, identity, model, opt, rank, device):
    record = json.loads((path / "config.json").read_text())
    if any(record.get(k) != v for k, v in identity.items()):
        raise ValueError("checkpoint belongs to a different experiment, dataset or schedule")
    step = record["step"]
    if record["next_window"] != step * BATCH or record["tokens_seen"] != step * BATCH * CONTEXT:
        raise ValueError("inconsistent data cursor")
    model.load_state_dict(torch.load(path / "model.pt", map_location=device, weights_only=True))
    opt.load_state_dict(torch.load(path / "optimizer.pt", map_location=device, weights_only=True))
    if opt.t != step:
        raise ValueError("optimizer and data cursor disagree")
    rng = torch.load(path / f"rng-{rank}.pt", map_location="cpu", weights_only=True)
    torch.set_rng_state(rng["torch"])
    torch.cuda.set_rng_state(rng["cuda"], device)
    return step


def evaluation(ckpt, sessions, rank, device, smoke):
    """Run the official per-session scorer and its causal/offset/roundtrip checks."""
    start = time.monotonic()
    parts = ckpt / "score"
    parts.mkdir(exist_ok=True)
    score.worker(str(Path(__file__).parent), str(ckpt), str(sessions), rank, RANKS,
                 str(parts / f"{rank}.json"), limit=8 if smoke else None, device=device)
    dist.barrier()
    records = [json.loads((parts / f"{i}.json").read_text()) for i in range(RANKS)]
    result = score.aggregate(records, RANKS, time.monotonic() - start)
    if not all(result[k] for k in ("causal_check", "offsets_check", "roundtrip_check")):
        raise RuntimeError("official scorer consistency check failed")
    if result["sessions"] != (8 if smoke else 495) or not np.isfinite(result["bpb_tool_args"]):
        raise ValueError("unexpected dev coverage")
    if rank == 0:
        (ckpt / "score.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


@torch.no_grad()
def tiled_ce(h, head, targets, weights, chunk=2048):
    """Use the reference CE kernel but consume each vocabulary-gradient tile immediately."""
    weight = head.to(h.dtype)
    dh = torch.empty_like(h)
    dw = torch.zeros_like(head)
    grad = h.new_empty(chunk, weight.size(0))
    loss = h.new_zeros((), dtype=torch.float32)
    ce = recipe._ce_chunk_c or recipe._ce_chunk
    inv_n = weights.sum().reciprocal()
    for start in range(0, len(h), chunk):
        rows = slice(start, start + chunk)
        g = grad[:len(h[rows])]
        loss += ce(h[rows], weight, targets[rows], weights[rows], inv_n, g)
        torch.mm(g, weight, out=dh[rows])
        dw.add_(torch.mm(g.T, h[rows], out_dtype=torch.float32))
    # Match the reference BF16 head-gradient output before FP32 accumulation across windows.
    return loss * inv_n, dh, dw.to(h.dtype)


def learning_rates(step, lr_mult, schedule_steps=STEPS, *, freeze_lr_at_step=None):
    if freeze_lr_at_step is not None:
        # Checkpoints count completed updates. The scheduler is zero-based.
        step = min(step, freeze_lr_at_step - 1)
    factor = lr_mult * recipe.lr_factor(step, schedule_steps)
    return .02 * factor, .008 * factor


def update(model, opt, loader, rope, rates, device):
    # Each rank processes its original four windows in order. Reduce and clip once per global update.
    ids, _, _ = loader.next(device)
    unique = loader.uniq
    windows = ids.view(-1, CONTEXT)
    head = model.lm_head.weight
    weights = torch.ones(CONTEXT, device=device)
    weights[-1] = 0
    total = torch.zeros((), device=device)
    for window in windows:
        cu, _ = base.doc_boundaries(window[None])
        h = model.hidden(window, *rope, cu, CONTEXT)
        loss, dh, head_grad = tiled_ce(h, head, window.roll(-1), weights)
        h.backward(dh)
        if head.grad is None:
            head.grad = head_grad.float()
        else:
            head.grad.add_(head_grad)
        total += loss.detach()
    groups = dict(muon=opt.muon, head=[head], adam=opt.adam_params)
    handles = {k: [] for k in groups}
    for key, params in groups.items():
        for p in params:
            grad = p.grad.div_(len(windows))
            if p is model.embed.weight:
                rows = grad.index_select(0, unique)
                grad = rows
            handles[key].append(dist.all_reduce(grad, op=dist.ReduceOp.AVG, async_op=True))

    def wait(group):
        for handle in handles[group]:
            handle.wait()
        if group == "adam":
            model.embed.weight.grad.index_copy_(0, unique, rows)

    norms = opt.step(*rates, wait)
    model.zero_grad(set_to_none=True)
    dist.all_reduce(total, op=dist.ReduceOp.AVG)
    return total / len(windows), norms


@torch.no_grad()
def initialize_training(model, *, chord_w_zero_adam=False):
    model.init_weights(SEED)
    if not chord_w_zero_adam:
        return recipe.MuonH(model)
    if model.method != "chord_multihead" or model.chord_norm_version != 2:
        raise ValueError("Zero-init Adam requires four-head Chord with version 2 normalization")
    # Keep every original RNG draw. Zero only W and never give it to norm-preserving MuonH.
    weights = [w for block in model.layers for site in block.sites for w in site.weights]
    for w in weights:
        w.zero_()
    return recipe.MuonH(model, adam_matrices=weights)


def train(args, rank, device):
    torch.manual_seed(SEED)
    torch.backends.cuda.matmul.allow_tf32 = True
    tokens, data = dataset(args.data, args.smoke)
    identity = dict(method=args.method, model=CONFIG, seed=SEED, data_seed=42 + SEED, data=data,
                    batch=BATCH, context=CONTEXT, world_size=RANKS,
                    schedule_steps=args.schedule_steps, lr_mult=args.lr_mult, decay=.8, smoke=args.smoke)
    zero_adam = args.chord_w_zero_adam
    if args.resume:
        record = json.loads((args.resume / "config.json").read_text())
        if zero_adam and not record.get("chord_w_zero_adam"):
            raise ValueError("Cannot change Chord projection grouping on resume")
        zero_adam = record.get("chord_w_zero_adam", False)
        model = Qwen3(args.method, chord_norm_version=record.get("chord_norm_version", 1))
        head_seed = record.get("lm_head_seed")
    else:
        model = Qwen3(args.method)
        head_seed = model.lm_head_seed(SEED)
    if zero_adam:
        identity["chord_w_zero_adam"] = True
    if head_seed is not None:
        identity["lm_head_seed"] = head_seed
    if model.chord and model.chord_norm_version != 1:
        identity["chord_norm_version"] = model.chord_norm_version
    model.to(device)
    model.deterministic = args.smoke
    opt = initialize_training(model, chord_w_zero_adam=zero_adam)
    start = restore(args.resume, identity, model, opt, rank, device) if args.resume else 0
    freeze_at = record.get("freeze_lr_at_step") if args.resume else None
    if args.freeze_lr and freeze_at is None:
        freeze_at = start
    if freeze_at is not None:
        if not 1 <= freeze_at <= start:
            raise ValueError("LR freeze must refer to a completed update")
        _, saved_adam_lr = learning_rates(freeze_at - 1, args.lr_mult, args.schedule_steps)
        if opt.adam.param_groups[0]["lr"] != saved_adam_lr:
            raise ValueError("LR freeze disagrees with the restored Adam rate")
        identity["freeze_lr_at_step"] = freeze_at
    experiment = dict(identity=identity, tokenizer=args.data / "tokenizer/tokenizer.json")
    stop = 2 if args.smoke else args.stop_step
    if start >= stop or (stop > MILESTONES[-1] and start < MILESTONES[-1]):
        raise ValueError("check --stop-step against the resumed checkpoint and the 30% limit")
    milestones = (1, 2) if args.smoke else tuple(s for s in MILESTONES if s <= stop)
    loader = recipe.Loader(tokens, CONTEXT, BATCH, rank, RANKS, 42 + SEED, start_step=start)
    rope = base.rope_tables(CONTEXT, CONFIG["head_dim"], CONFIG["rope_theta"], device)
    model.compile_branches()
    recipe._ce_chunk_c = torch.compile(recipe._ce_chunk)
    recipe._adamh_c = torch.compile(recipe._adamh)
    total = sum(p.numel() for p in model.parameters())
    non_emb = total - model.embed.weight.numel() - model.lm_head.weight.numel()
    if rank == 0:
        args.out.mkdir(parents=True, exist_ok=True)
        if any(args.out.iterdir()):
            raise FileExistsError("use a fresh output directory for each run or continuation")
        metadata = dict(identity, parameters=total, non_embedding=non_emb, resumed_step=start,
                        torch=str(torch.__version__), milestones=milestones)
        (args.out / f"run-{start}.json").write_text(json.dumps(metadata, indent=2) + "\n")
        print(json.dumps(metadata), flush=True)
    dist.barrier()

    def log(values):
        if rank == 0:
            line = json.dumps(values, allow_nan=False)
            with (args.out / "metrics.jsonl").open("a") as f:
                f.write(line + "\n")
            print(line, flush=True)

    interval_steps, interval_seconds, interval_peak = 0, 0., 0.
    for index in range(start, stop):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        begin = time.monotonic()
        rates = learning_rates(index, args.lr_mult, args.schedule_steps, freeze_lr_at_step=freeze_at)
        loss, norms = update(model, opt, loader, rope, rates, device)
        torch.cuda.synchronize()
        elapsed = time.monotonic() - begin
        step = index + 1
        timing = torch.tensor([elapsed, torch.cuda.max_memory_allocated() / 2**30],
                              dtype=torch.float64, device=device)
        dist.all_reduce(timing, op=dist.ReduceOp.MAX)
        seconds, peak = timing.tolist()
        interval_steps += 1
        interval_seconds += seconds
        interval_peak = max(interval_peak, peak)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite loss at step {step}")
        if step <= start + 3 or step % 50 == 0 or step in milestones or step == stop:
            log(dict(event="train", step=step, tokens=step * BATCH * CONTEXT, loss=loss.item(),
                     muonh_lr=rates[0], adam_lr=rates[1], seconds=interval_seconds / interval_steps,
                     tokens_per_second=interval_steps * BATCH * CONTEXT / interval_seconds,
                     peak_GiB=interval_peak, measured_steps=interval_steps,
                     **{k: v.item() for k, v in norms.items()}))
            interval_steps, interval_seconds, interval_peak = 0, 0., 0.
        if step in milestones or step == stop:
            ckpt = args.out / f"checkpoint_{step:05d}"
            save_checkpoint(ckpt, model, opt, step, experiment, rank)
        if step in milestones:
            model.eval()
            torch.cuda.reset_peak_memory_stats()
            result = evaluation(ckpt, args.data / "dev/sessions.jsonl.gz", rank, device, args.smoke)
            peak = torch.tensor(torch.cuda.max_memory_allocated() / 2**30, device=device)
            dist.all_reduce(peak, op=dist.ReduceOp.MAX)
            model.train()
            log(dict(event="dev", step=step, peak_GiB=peak.item(),
                     **{k: v for k, v in result.items() if k.startswith("bpb") or k in ("seconds", "sessions")}))


def main():
    args = options()
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", device_id=device)
    try:
        if dist.get_world_size() != RANKS:
            raise ValueError("the 340M comparison requires eight ranks")
        train(args, dist.get_rank(), device)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
