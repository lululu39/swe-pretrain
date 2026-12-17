"""SWE-PreTrain Qwen3-340M residual comparison. Run from the repository root."""
from functools import cache
import json
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from baselines.qwen3_130m import model as base
from baselines.qwen3_340m.kernels import mhc
from baselines.qwen3_340m.kernels.attnres import DepthMix
from baselines.qwen3_340m.kernels.chord_read import GroupedRead
from baselines.qwen3_340m.kernels.chord_write import SoftUpdateWrite

CONFIG = dict(base.CONFIG, hidden=1024, inter=3584, layers=24, heads=16, kv_heads=8)
PHASE_METHODS = ("chord_phase", "chord_phase_sw2", "chord_phase_hv")
METHODS = ("vanilla", "attnres", "mhc", "chord", "chord_multihead", *PHASE_METHODS)
BLOCK_LAYERS = 3
BETA = (.2, .4, .6, .8)
INIT_STD = .006


@cache
def fa3():
    from huggingface_hub.constants import HF_HUB_CACHE
    from kernels import get_local_kernel

    # The official prefetch caches just the current ABI build. The Hub's offline
    # snapshot resolver can insist on every other CUDA variant as well.
    revision = "7cb368cf8278b583132eb72cbf312d54586df2e2"
    return get_local_kernel(Path(HF_HUB_CACHE) / "kernels--kernels-community--flash-attn3" / "snapshots" / revision)


class HyperConnection(nn.Module):
    iterations = 20

    def __init__(self, width, index):
        super().__init__()
        self.index = index
        self.projection = nn.Parameter(torch.empty(4 * width, 24))
        self.bias = nn.Parameter(torch.empty(24))
        self.gates = nn.Parameter(torch.empty(3))

    def reset(self, generator):
        nn.init.normal_(self.projection, std=INIT_STD, generator=generator)
        self.gates.fill_(.01)
        self.bias.zero_()
        self.bias[self.index % 4] = 1.
        self.bias[4:8].fill_(1.)
        self.bias[8:].copy_(torch.eye(4, device=self.bias.device).flatten())


class ChordSite(nn.Module):
    """One matrix per local head so MuonH normalizes each projection independently."""
    def __init__(self, width, heads, terminal=False, *, readout=False, window=False, velocity_gate=False):
        super().__init__()
        if velocity_gate and (not readout or window):
            raise ValueError("The velocity gate is exclusive to the local Phase readout")
        self.count = 1 if readout else (3 if terminal else 6)
        self.query = nn.Parameter(torch.zeros(width)) if window else None
        self.weights = nn.ParameterList(
            nn.Parameter(torch.empty(self.count, width // heads)) for _ in range(heads)
        )
        self.velocity_weights = nn.ParameterList(
            nn.Parameter(torch.empty(1, width // heads)) for _ in range(heads)
        ) if velocity_gate else None
        self.velocity_scales = nn.Parameter(torch.empty(heads)) if velocity_gate else None
        self.bias = nn.Parameter(torch.empty(heads * self.count))
        self.scales = nn.Parameter(torch.empty(heads * (1 if readout else 2 if terminal else 3)))

    def reset(self, generator, *, extend_terminal=False):
        # Preserve the original three terminal rows for every head before drawing
        # the additional velocity controls consumed by the phase readout.
        for rows in ([slice(3), slice(3, None)] if extend_terminal else [slice(None)]):
            for weight in self.weights:
                nn.init.normal_(weight[rows], std=INIT_STD, generator=generator)
        if self.query is not None:
            self.query.zero_()
        if self.velocity_weights is not None:
            for weight in self.velocity_weights:
                nn.init.normal_(weight, std=INIT_STD, generator=generator)
            self.velocity_scales.fill_(.01)
        self.scales.fill_(.01)
        b = self.bias.view(-1, self.count)
        b.zero_()
        b[:, 1:3].fill_(math.log(math.expm1(.05)))
        if self.count == 6:
            b[:, 4:].fill_(.5)
            if len(self.weights) == 4:
                b[:, 3].copy_(b.new_tensor([math.log(p / (1 - p)) for p in BETA]))

    def forward(self, h, v, pre_gain, eps, history=()):
        heads = len(self.weights)
        args = (h, v, torch.stack(list(self.weights)), self.bias.view(heads, -1),
                self.scales.view(heads, -1), pre_gain, eps)
        if self.velocity_weights is not None:
            # Scale each projection once, outside the token loop.
            wv = torch.cat(list(self.velocity_weights)) * self.velocity_scales[:, None]
            return GroupedRead.apply(*args, None, None, None, wv)
        return GroupedRead.apply(*args, self.query, *history)


def qkv(block, x, cos, sin, chord):
    h = x if chord else base.rms_norm(x, block.input_layernorm, block.eps)
    return base.project_qkv(h, block.q_proj.weight, block.k_proj.weight, block.v_proj.weight,
                            block.q_norm, block.k_norm, cos, sin, block.H, block.KV, block.hd, block.eps)


def attention_out(block, o, chord):
    x = F.linear(o.flatten(1), block.o_proj.weight.to(o.dtype))
    return x if chord else base.rms_norm(x, block.post_attn_layernorm, block.eps)


def mlp(block, x, chord):
    h = x if chord else base.rms_norm(x, block.post_attention_layernorm, block.eps)
    gated = F.silu(F.linear(h, block.gate_proj.weight.to(h.dtype))) * F.linear(h, block.up_proj.weight.to(h.dtype))
    m = F.linear(gated, block.down_proj.weight.to(h.dtype))
    return m if chord else base.rms_norm(m, block.post_mlp_layernorm, block.eps)


def depth_read(partial, history, ones, query):
    return DepthMix.apply(partial, history, ones, query.to(partial.dtype))


class Qwen3(base.Qwen3):
    def __init__(self, method, config=CONFIG, *, chord_norm_version=2):
        if method not in METHODS:
            raise ValueError(method)
        super().__init__(config)
        self.method = method
        self.deterministic = False
        self.phase = method in PHASE_METHODS
        self.sw2 = method == "chord_phase_sw2"
        self.chord = self.phase or method in ("chord", "chord_multihead")
        if self.phase and chord_norm_version != 2:
            raise ValueError("Phase Read requires Chord normalization version 2")
        if self.chord and chord_norm_version not in (1, 2):
            raise ValueError(f"Unknown Chord normalization version {chord_norm_version}")
        self.chord_norm_version = chord_norm_version if self.chord else None
        self.groups = 4 if self.phase or method == "chord_multihead" else 1
        width = config["hidden"]
        for i, block in enumerate(self.layers):
            if self.chord:
                if self.chord_norm_version == 1:
                    del block.post_attn_layernorm, block.post_mlp_layernorm
                block.sites = nn.ModuleList(
                    ChordSite(width, self.groups, terminal=not self.phase and i == len(self.layers) - 1 and j == 1,
                              window=self.sw2 and 2 * i + j > 0)
                    for j in range(2)
                )
            elif method == "mhc":
                block.sites = nn.ModuleList(HyperConnection(width, 2 * i + j) for j in range(2))
            elif method == "attnres":
                block.queries = nn.ParameterList(nn.Parameter(torch.zeros(width)) for _ in range(2))
        if method == "attnres":
            self.final_query = nn.Parameter(torch.zeros(width))
        if self.phase:
            self.layers[-1].phase_read = ChordSite(
                width, self.groups, readout=True, window=self.sw2, velocity_gate=method == "chord_phase_hv"
            )
        self.qkv, self.attention_out, self.mlp = qkv, attention_out, mlp

    def lm_head_seed(self, seed):
        # Keep the backbone and residual generators at seed and seed + 1.
        return seed + 2 if self.groups == 4 and self.chord_norm_version == 2 else None

    @torch.no_grad()
    def init_weights(self, seed):
        super().init_weights(seed)
        # The spherical state retains the embedding direction. A shared draw
        # would make the initial head predict the current token almost surely.
        head_seed = self.lm_head_seed(seed)
        if head_seed is not None:
            head = self.lm_head.weight
            gen = torch.Generator(device=head.device).manual_seed(head_seed)
            nn.init.trunc_normal_(head, 0., 1., -3., 3., generator=gen)
            head.div_(math.sqrt(self.c["hidden"]))
        # Draw the extra weights separately to keep shared backbone draws identical.
        gen = torch.Generator(device=self.norm.device).manual_seed(seed + 1)
        for block in self.layers:
            for site in getattr(block, "sites", ()):
                if self.phase and site is self.layers[-1].sites[1]:
                    site.reset(gen, extend_terminal=True)
                else:
                    site.reset(gen)
            for query in getattr(block, "queries", ()):
                query.zero_()
        if self.method == "attnres":
            self.final_query.zero_()
        if self.phase:
            self.layers[-1].phase_read.reset(gen)

    def compile_branches(self):
        self.qkv, self.attention_out, self.mlp = (torch.compile(f, dynamic=False)
                                                 for f in (qkv, attention_out, mlp))

    def hidden(self, ids, cos, sin, cu_seqlens, max_seqlen):
        x = self.embed(ids).bfloat16()
        if self.chord:
            h = x.unflatten(-1, (self.groups, -1)).float()
            h = (h * h.square().mean(-1, keepdim=True).clamp_min(1e-12).rsqrt()).to(x.dtype)
            v = torch.zeros_like(h)
            history = ()
        elif self.method == "mhc":
            streams = x[None, :, None].expand(-1, -1, 4, -1)
        elif self.method == "attnres":
            history = x.new_empty((x.size(0), 0, x.size(-1)))
            ones = torch.ones_like(self.norm)
        for i, block in enumerate(self.layers):
            for j in range(2):
                if self.chord:
                    pre = block.input_layernorm if j == 0 else block.post_attention_layernorm
                    legacy = self.chord_norm_version == 1
                    read, controls = block.sites[j](h, v, None if legacy else pre, block.eps, history)
                    if self.sw2 and j == 0 and i % BLOCK_LAYERS == 0:
                        # Promote h only after its last read as the current position.
                        # Out-of-place writes keep both snapshots live without copying.
                        history = (h, *history[:1])
                    read = read.flatten(-2)
                    if legacy:
                        read = (read.float() * pre).to(read.dtype)
                elif self.method == "mhc":
                    read, residual, post = mhc.read(block.sites[j], streams)
                    read = read.squeeze(0)
                elif self.method == "attnres":
                    read = depth_read(x, history, ones, block.queries[j])
                    boundary = j == 0 and i % BLOCK_LAYERS == 0  # eight groups of three transformer blocks
                    if boundary:
                        history = torch.cat((history, x[:, None]), dim=1)
                else:
                    read = x
                if j == 0:
                    q, k, value = self.qkv(block, read, cos, sin, self.chord)
                    o = fa3().flash_attn_varlen_func(q, k, value, cu_seqlens, cu_seqlens,
                                                          max_seqlen, max_seqlen, causal=True,
                                                          deterministic=self.deterministic)
                    out = self.attention_out(block, o[0] if isinstance(o, tuple) else o, self.chord)
                else:
                    out = self.mlp(block, read, self.chord)
                if self.chord:
                    post = None if legacy else (block.post_attn_layernorm if j == 0 else block.post_mlp_layernorm)
                    h, v = SoftUpdateWrite.apply(h, v, out.view_as(h), controls, post)
                elif self.method == "mhc":
                    streams = mhc.write(residual, out[None], post)
                elif self.method == "attnres" and boundary:
                    x = out
                else:
                    x = x + out
        if self.phase:
            # One more per-head lookahead, using the existing final gain exactly once.
            read, _ = self.layers[-1].phase_read(h, v, self.norm, self.c["eps"], history)
            return read.flatten(-2)
        if self.chord:
            x = h.flatten(-2)
        elif self.method == "mhc":
            x = streams.sum(2).squeeze(0)
        elif self.method == "attnres":
            x = depth_read(x, history, ones, self.final_query)
        return base.rms_norm(x, self.norm, self.c["eps"])


class Scorer(base._M):
    @torch.no_grad()
    def logits(self, ids):
        # Variable evaluation windows must not specialize the fixed training graphs.
        with torch.compiler.set_stance("force_eager"):
            if self.model.method != "attnres":
                return super().logits(ids)
            from baselines.qwen3_340m.kernels.attnres_triton import _attn_res_fwd_kernel as kernel

            # Skip per-length autotuning during scoring, then restore the training tuner.
            choices = kernel.configs
            kernel.configs = [c for c in choices if c.kwargs["C"] == 2048 and c.num_warps == 4]
            try:
                return super().logits(ids)
            finally:
                kernel.configs = choices


def load(out_dir, device):
    from tokenizers import Tokenizer
    root = Path(out_dir)
    cfg = json.loads((root / "config.json").read_text())
    model = Qwen3(cfg["method"], cfg["model"], chord_norm_version=cfg.get("chord_norm_version", 1)).to(device)
    model.load_state_dict(torch.load(root / "model.pt", map_location=device, weights_only=True))
    tok = Tokenizer.from_file(str(root / "tokenizer.json"))
    return Scorer(model.eval(), tok, torch.device(device), model.c["seq_len"])
