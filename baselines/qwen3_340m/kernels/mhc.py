# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""NeMo AutoModel DeepSeek V4 compiled mHC stream operations for NextTransformer.

collapse and expand come from DeepseekV4HyperConnection at cb998c99824d.
Keep the native Next projection and log-Sinkhorn semantics at their interface.
"""

import torch

from .sinkhorn import LogSinkhorn


@torch.compile(dynamic=False, fullgraph=True)
def project(streams, projection, bias, scales):
    """Use the native activation-precision projection and gate biases."""
    count = streams.size(-2)
    inputs = torch.nn.functional.rms_norm(streams.flatten(-2), (streams.size(-1) * count,))
    logits = (inputs @ projection.to(inputs.dtype)).float()
    pre, post, mix = logits.split((count, count, count * count), dim=-1)
    pre_bias, post_bias, mix_bias = bias.split((count, count, count * count))
    pre = torch.sigmoid(scales[0] * pre + pre_bias)
    post = 2 * torch.sigmoid(scales[1] * post + post_bias)
    mix = (scales[2] * mix + mix_bias).unflatten(-1, (count, count))
    return pre.to(streams.dtype).float(), post, mix


@torch.compile(dynamic=False, fullgraph=True)
def collapse(hidden_streams, pre):
    return (pre.unsqueeze(-1) * hidden_streams).sum(dim=2).to(hidden_streams.dtype)


@torch.compile(dynamic=False, fullgraph=True)
def expand(output, residual, post, comb):
    dtype = residual.dtype
    mixed = (comb.to(dtype).float().unsqueeze(-1) * residual.float().unsqueeze(-2)).sum(dim=2).to(dtype)
    update = post.to(dtype).unsqueeze(-1) * output.unsqueeze(-2)
    return update + mixed


def read(site, streams):
    pre, post, logits = project(streams, site.projection, site.bias, site.gates)
    matrix = LogSinkhorn.apply(logits, site.iterations)
    # NeMo indexes its matrix by (input stream, output stream).
    return collapse(streams, pre), (streams, matrix.transpose(-1, -2)), post


def write(residual, output, post):
    streams, matrix = residual
    return expand(output, streams, post, matrix)
