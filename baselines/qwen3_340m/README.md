# Qwen3-340M residual comparison

These runs use the [published Qwen3-340M architecture](https://huggingface.co/wchai/swe-pretrain-baseline-340m/blob/ef10094a64a1e698a20f7fa9b2791c40bef2aee2/config.json) and the [22.8M architecture ablation recipe](../../docs/BASELINES.md). The [experiment report](https://wenhaochai.com/exps/swe-pretrain.html) describes the full-data ladder and Dev AgenticBPB.

## Data and launch

Run from the repository root with an activated Python environment. The tested stack is Python 3.12, PyTorch 2.9.1+cu128, Triton 3.5.1, kernels 0.17.2, tokenizers 0.22.1 and eight Hopper GPUs. Install the dependencies declared in the root pyproject. Use the same Hugging Face cache for prefetch and training. The preparation script downloads the pinned datasets, builds both sets of decontamination splits, and tokenizes the 21 sources in the official order. Allow about 700 GB of disk space for a fresh build.

```bash
export DATA=/path/to/mix
export OUTPUT=/path/to/runs
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
bash baselines/qwen3_340m/prepare.sh "$DATA"
```

The prepared root contains `train/{tokens.bin,offsets.npy,manifest.json}`, `dev/sessions.jsonl.gz` and `tokenizer/tokenizer.json`. The full trainer checks all source counts, byte totals, token totals and order before starting. The Flash subset is pinned to the same Open-SWE-Traces commit as the other OpenHands sources because the old v1.1 tag is unavailable. Its train and dev counts match the published splits.

Choose one method and a fresh output directory. A smoke test runs two updates and scores eight public development sessions after each update. It uses deterministic FA3 backward for replay comparisons and can also use the smaller public split.

```bash
bash baselines/qwen3_340m/run.sh --method vanilla --data "$DATA" --out "$OUTPUT/smoke" --smoke
```

The following command starts the 30% experiment for the selected method. Run it separately with each method from the table. Each launch uses all eight GPUs.

```bash
method=vanilla
bash baselines/qwen3_340m/run.sh --method "$method" --lr-mult 0.5 --schedule-steps 18496 --data "$DATA" --out "$OUTPUT/$method"
```

| Method | Parameters | Residual path |
| --- | ---: | --- |
| `vanilla` | 602,509,312 | Add each Sandwich Norm branch to the current hidden state |
| `attnres` | 602,559,488 | Eight groups of three blocks, 48 learned sublayer queries and one final query, all starting at zero |
| `mhc` | 607,229,200 | Four streams, 20 iterations of column-first log-Sinkhorn, sum readout |
| `chord` | 602,801,580 | Unit-RMS position, tangent velocity from rest and six position-conditioned controls |
| `chord_multihead` | 602,802,864 | Four local 256-channel heads with initial retention biases for 0.2, 0.4, 0.6 and 0.8 |
| `chord_phase` | 602,806,984 | Four-head Chord plus a final velocity lookahead |
| `chord_phase_hv` | 602,808,012 | Phase Read with a single final coefficient conditioned on both position and velocity |
| `chord_phase_sw2` | 602,856,136 | Phase Read plus attention over the current position and two recent block boundaries |

All models have 24 layers, width 1024, intermediate width 3584, 16 query and eight KV heads of width 64, 500,000 RoPE base, QK RMSNorm and untied 128,256-row input and output weights. Vanilla, Block AttnRes and mHC use the original learned pre- and post-branch RMSNorms.

All current Chord variants use the baseline's learned pre- and post-branch channel gains. Each head computes its lookahead, RMSNorm (ε = 1e-5) and pre-branch gain in FP32 with a single cast to BF16 at the branch input. The write kernel computes `post_gain * F / sqrt(mean(F²) + 0.05²)` per head before splitting the force along and across the velocity. This is the only branch-output normalization. Pre- and post-branch gains start at one and use the same Adam settings as Vanilla.

Each head has its own spherical state. Position steps start at 0.05, the two velocity-write gains at 0.5, and single-head retention at 0.5. For `chord` and `chord_multihead` only the first three controls are needed in the terminal FFN.

## Phase Read and SW2

Use `chord_multihead` → `chord_phase` → `chord_phase_sw2` for the incremental comparison. These methods have identical shared initial weights, including the first three rows of each terminal FFN projection. They use the same four-head recipe, LM head seed and optimizer groups.

**Phase Read.** The terminal FFN now updates velocity with all six controls. Immediately before the LM head, a new per-head projection computes just one scalar μ from the final h, using the same parameterization as each branch. The read kernel applies the lookahead and the existing final RMSNorm gain once per local group. It returns BF16 directly to the head. No extra residual stream is carried across layers.

**Phase Read with a velocity-conditioned gate.** Compare `chord_phase_hv` directly with `chord_phase`. Only the final coefficient changes. Each local head uses its existing position projection and a new projection of the unnormalized velocity.

```text
μ = b + s_h dot(W_h, RMSNorm(h, eps=1e-6)) + s_v dot(W_v, v)
offset = μ v
read = gain × RMSNorm((h + offset) / sqrt(1 + mean(offset²)))
```

The four additional 1 × 256 matrices use MuonH and the original normal initialization with standard deviation 0.006. Their four scales start at 0.01 and use Adam. These 1,028 new parameters are initialized after all shared weights. The Triton read reuses the velocity already in registers. Its backward includes the direct offset gradient and the gradient through μ. All 48 branch sites still use position alone to compute their six controls. The original Phase and SW2 checkpoints keep their own method names and layouts.

**SW2.** Each sublayer and the final readout mix the current h with up to two earlier positions. Only h enters the attention keys and values. For the full-width query q and available positions x, the kernel computes the following in FP32.

```text
scoreᵢ = dot(q, RMSNorm(xᵢ))
r      = sumᵢ softmax(score)ᵢ xᵢ
offset = μ(h) v
read   = gain × RMSNorm((r + offset) / sqrt(1 + mean(offset²)))
```

The last two lines run within each head. Phase Read alone uses r = h. The six controls still depend on the current h, and writes still update the original h and v. Zero query initialization gives uniform attention among the available positions. Each query uses Adam, just like AttnRes. The first attention has only one position and needs no query. The other 47 sublayers and the final readout have one independent 1,024-element query each.

History starts empty. At the start of each three-layer block the first attention reads the current position once, then keeps that position for subsequent reads. The first block starts at h₀. The final read uses h₂₄, h₂₁ and h₁₈. The two snapshots are references to out-of-place Chord states. Older snapshots leave the window without detaching gradients. This bounds inference residual state at 3h + 1v per token, excluding ordinary attention KV and training activations. The fused kernel reads snapshots directly and recomputes attention in backward. It does not pack a history tensor or store an attention map for backward.

## Training and checkpoints

- Seed 0 and data seed 42. The reference loader selects each rank's four windows from one coprime permutation. Each update accumulates all four, averages across eight ranks, and clips each optimizer group once. Each window has 32,768 tokens, with per-document causal attention and the last position masked in the loss. Vocabulary-gradient tiles have 2,048 rows. Parameters, optimizer states and communication stay on GPU during training.
- The reference recipe draws the embedding and LM head from the same random matrix. Fresh four-head Chord runs use an independent LM head draw (`lm_head_seed = seed + 2`) to avoid initial copying of the input token. It uses the same truncated normal divided by √1024. All other methods keep the common draw. The backbone uses the original seed and the residual matrices use seed + 1. As in [NextTransformer's MuonH recipe](https://github.com/lululu39/NextTransformer/blob/7ca9884/docs/runs/2026-12-05-moe-chord-optimizer-alignment.md), mHC and Chord projections start at normal standard deviation 0.006, since norm-preserving updates would freeze an all-zero matrix. Modulation scales start at 0.01. By default, each local Chord projection is a separate MuonH matrix. Vectors including queries, gains and biases use Adam.
- `--lr-mult 0.5` sets the peak to 0.01 for MuonH on block matrices and AdamH on the LM head, and 0.004 for Adam on embeddings and vectors. Omitting the flag retains the original multiplier of 1.0 (0.02 and 0.008). There is no wall-clock budget.
- The four-head control adds `--chord-w-zero-adam` to `--method chord_multihead`. All 192 site projection matrices start at zero and join the same Adam group as AttnRes queries (peak 0.004 at multiplier 0.5, betas 0.9/0.98, zero weight decay). Biases, modulation scales, the independent LM head draw and version 2 normalization are unchanged. The checkpoint records this setting and resume inherits it. This comparison changes both initialization and optimizer assignment.
- The five-run comparison uses `--schedule-steps 18496` to fit the full 20% constant and 80% linear decay schedule into 19,394,461,696 input tokens. The reference scheduler uses zero-based indices. Decay starts at index 3,700, the last update uses 1/14,796 of the peak and the schedule reaches zero at the end. The default stop is 18,496 updates. Omitting `--schedule-steps` preserves the historical 61,655-update schedule.
- At steps 6,166, 12,331 and 18,496, the official scorer evaluates all 495 public Dev sessions with its sliding windows, roundtrip, offset and causality checks. The five metrics are `bpb_tool_args` (AgenticBPB), `bpb_tool_call`, `bpb_reply`, `bpb` (assistant turns) and `bpb_all`. See `metrics.jsonl`, the per-rank files under each checkpoint's `score/`, and `score.json`. The run JSON records parameter counts. Training throughput uses the slowest rank per update, excluding scoring and checkpoint I/O. The first update includes compilation. Peak allocated GPU memory is the maximum across ranks in the interval.
- Each committed checkpoint contains the model, tokenizer, configuration, optimizer including momentum, eight RNG files, completed step and next data window. Resume into a fresh directory using the same data, method, LR multiplier and schedule length. The LR uses the absolute update index after resume.

```bash
bash baselines/qwen3_340m/run.sh --method "$method" --lr-mult 0.5 --schedule-steps 18496 --data "$DATA" \
    --resume "$OUTPUT/$method/checkpoint_12331" --out "$OUTPUT/$method-resumed"
```

For a constant-LR diagnostic, add `--freeze-lr` to the resume command above and choose a separate output directory. This holds every group at its last completed rate. With the 18,496-step schedule and multiplier 0.5, resuming at 12,331 uses 0.004167342525006759 for MuonH and AdamH and 0.0016669370100027034 for Adam. The checkpoint records `freeze_lr_at_step` so later resumes inherit the same rates. Other resumes continue the original schedule.

Only the historical long schedule can continue beyond 30% with a higher `--stop-step`. The short schedule finishes at 30%. The scoring entry point also works with `python -m swe_pretrain.score --submission baselines/qwen3_340m --ckpt CHECKPOINT --sessions "$DATA/dev/sessions.jsonl.gz" --out score.json --gpus 8`.

New Chord checkpoints record `chord_norm_version=2`. For scoring and resume, unversioned Chord checkpoints retain the original intermediate BF16 roundings, FP32 machine epsilon for the lookahead RMSNorm and no post-branch gain.

## Bounded verification

See the [Phase Read and SW2 checks](../../docs/runs/2026-12-16-swe-phase-read.md) for the eight-GPU readout comparison, short throughput measurements and resume verification.

For Chord version 2, eight H100s passed the PyTorch reference checks for fused outputs and gradients and a 24-layer FSDP forward and backward at 256 tokens per rank. All 48 pre-branch and 48 post-branch gains received finite, nonzero gradients for each method. A separate two-layer synthetic test used compiled branches, 256-token sequences and the training optimizer. Reloading the first checkpoint reproduced the second loss and parameters exactly. On the original single-head checkpoint at step 18,496, the legacy path reproduced the original hidden states exactly on the sampled inputs.

The original five variants (including version 1 of both Chord methods) completed two global updates from the same full-mix windows, two official scoring passes on eight Dev sessions (including a session longer than the context), and a replay of update two from checkpoint one. The deterministic replay matched the uninterrupted loss, model tensors and optimizer state on all eight ranks. All five BPBs were finite and all causal, roundtrip and offset checks passed. The tests used eight H100 80GB GPUs. The following observations describe the second smoke update only. They include data loading and exclude evaluation and checkpoint writes.

| Method | Tokens/s (8 GPUs) | Peak training allocation per GPU |
| --- | ---: | ---: |
| Vanilla | 424,362 | 42.36 GiB |
| Block AttnRes | 412,172 | 47.76 GiB |
| mHC | 373,148 | 70.58 GiB |
| ChordRes | 420,984 | 48.50 GiB |
| Multi-Head ChordRes | 406,148 | 48.61 GiB |

The first ChordRes losses were 29.63 and 29.62 nats, falling to 11.24 and 11.25 on the second update. Vanilla started at 12.23. The input embedding and output head share their initial random draw. Chord starts with the embedding direction at unit RMS. These start-up measurements cover two updates and give no convergence estimate.

## Kernel provenance

The [NextTransformer fork](https://github.com/lululu39/NextTransformer/tree/053c6f624011115d4f51c0b302e7590779c64d02) supplies the NeMo Triton block-history kernels, NeMo AutoModel projection/collapse/expand and Transformer Engine log-Sinkhorn, plus Chord's fused grouped read and soft write. The read kernel supports one and four groups. The local adapters use the same math on flattened windows. See [MIT](kernels/LICENSE-NextTransformer) and [Apache 2.0](kernels/LICENSE-Apache-2.0).
