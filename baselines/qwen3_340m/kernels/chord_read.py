"""Read one or four interleaved channel groups without packing or transposing states."""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

GATE_EPS = 1e-6
LEGACY_NORM_EPS = 1.1920928955078125e-7
# Head width -> (token rows per program, warps) for the H100 grouped read.
READ_TILES = {256: (4, 1), 1024: (2, 2)}


@triton.jit
def _positive(x):
    # Same softplus evaluation order as the scalar reference.
    shift = tl.maximum(x, 0.0)
    return shift + libdevice.log(libdevice.exp(-shift) + libdevice.exp(x - shift))


@triton.jit
def _scale_group(k):
    # Preview (mu), position (two alphas), velocity (beta and two gammas).
    return tl.where(k == 0, 0, tl.where(k <= 2, 1, 2))


@triton.jit
def _finish_parameters(
    PW,
    PB,
    W,
    SCALES,
    SCALE_PARTS,
    DW,
    DM,
    DS,
    DB,
    DG,
    SPLITS,
    D: tl.constexpr,
    K: tl.constexpr,
    BS: tl.constexpr,
    BC: tl.constexpr,
):
    tile = tl.program_id(0)
    k = tl.program_id(1)
    col = tile * BC + tl.arange(0, BC)
    split = tl.arange(0, BS)
    ptrs = (split[:, None].to(tl.int64) * K + k) * D + col[None, :]
    part = tl.load(PW + ptrs, (split[:, None] < SPLITS) & (col[None, :] < D), 0.0)
    effective_dw = tl.sum(part, 0)
    weight = tl.load(W + k * D + col, col < D, 0.)
    gain = tl.load(SCALES + _scale_group(k))
    tl.store(DW + k * D + col, gain * effective_dw, col < D)
    tl.store(SCALE_PARTS + k * tl.cdiv(D, BC) + tile, tl.sum(weight * effective_dw, 0))
    if tile == 0:
        val = tl.sum(tl.load(PB + split * K + k, split < SPLITS, 0.0), 0)
        if k == 0:
            tl.store(DM, val)
        elif k <= 2:
            tl.store(DS + k - 1, val)
        elif K == 6:
            if k == 3:
                tl.store(DB, val)
            else:
                tl.store(DG + k - 4, val)


@triton.jit
def _finish_scales(PART, OUT, N: tl.constexpr, K: tl.constexpr, BLOCK: tl.constexpr):
    group = tl.program_id(0)
    lane = tl.arange(0, BLOCK)
    k = lane // N
    valid = (lane < K * N) & (_scale_group(k) == group)
    tl.store(OUT + group, tl.sum(tl.load(PART + lane, valid, 0.), 0))


@triton.jit
def _coordinates(G: tl.constexpr, D: tl.constexpr, BT: tl.constexpr, BD: tl.constexpr,
                 WINDOW: tl.constexpr):
    # A window tile covers all the heads of each token. The original path
    # broadcasts one head's weights over BT consecutive tokens.
    i = tl.arange(0, BT)
    if WINDOW:
        flat = tl.program_id(0).to(tl.int64) * BT + i
        group = i % G
    else:
        group = tl.program_id(1) + i * 0
        flat = (tl.program_id(0).to(tl.int64) * BT + i) * G + group
    lane = tl.arange(0, BD)
    ix = flat[:, None] * D + lane[None, :]
    channel = group[:, None] * D + lane[None, :]
    return flat, group, lane, ix, channel


@triton.jit
def _score(x, q, WIDTH: tl.constexpr):
    # Same unscaled query dot RMS-normalized key as Block AttnRes.
    inv = tl.rsqrt(tl.sum(x * x, 1) / WIDTH + 1.1920928955078125e-7)
    return tl.sum(x * q, 1) * inv, inv


@triton.jit
def _mix(h, RECENT, OLDER, QUERY, ix, valid, B: tl.constexpr, WIDTH: tl.constexpr):
    # No packed history or rounded intermediate hidden state. The third
    # source is compiled out while the window contains only the initial h.
    x = tl.reshape(h, (B, WIDTH))
    y = tl.reshape(tl.load(RECENT + ix, valid, 0.).to(tl.float32), (B, WIDTH))
    q = tl.load(QUERY + tl.arange(0, WIDTH)).to(tl.float32)[None, :]
    sx, rx = _score(x, q, WIDTH)
    sy, ry = _score(y, q, WIDTH)
    if OLDER is not None:
        z = tl.reshape(tl.load(OLDER + ix, valid, 0.).to(tl.float32), (B, WIDTH))
        sz, rz = _score(z, q, WIDTH)
    else:
        z = tl.full((B, WIDTH), 0., tl.float32)
        sz = tl.full((B,), -float("inf"), tl.float32)
        rz = tl.full((B,), 0., tl.float32)
    peak = tl.maximum(tl.maximum(sx, sy), sz)
    ex, ey, ez = tl.exp(sx - peak), tl.exp(sy - peak), tl.exp(sz - peak)
    inv = 1. / (ex + ey + ez)
    px, py, pz = ex * inv, ey * inv, ez * inv
    mix = px[:, None] * x + py[:, None] * y + pz[:, None] * z
    return mix, q, x, y, z, px, py, pz, rx, ry, rz, sx, sy, sz


@triton.jit
def _source_grad(dout, mix, query, x, prob, inv, score, WIDTH: tl.constexpr):
    # Softmax Jacobian times the upstream gradient, followed by the RMS key VJP.
    ds = prob * tl.sum(dout * (x - mix), 1)
    key = inv[:, None] * x
    dx = prob[:, None] * dout + (ds * inv)[:, None] * (query - (score / WIDTH)[:, None] * key)
    return dx, ds[:, None] * key


@triton.jit
def _window_readout(H, RECENT, OLDER, QUERY, GAIN, OUT, DOUT, DH, DRECENT, DOLDER, DQUERY, DGAIN,
                    ROWS, WIDTH: tl.constexpr, EPS: tl.constexpr, B: tl.constexpr):
    # The LM head reads positions only. Normalize across the full model width.
    col = tl.arange(0, WIDTH)
    row = tl.program_id(0) * B + tl.arange(0, B)
    ix = row[:, None].to(tl.int64) * WIDTH + col[None, :]
    mask = row[:, None] < ROWS
    h = tl.load(H + ix, mask, 0.).to(tl.float32)
    mix, q, x, y, z, px, py, pz, rx, ry, rz, sx, sy, sz = _mix(
        h, RECENT, OLDER, QUERY, ix, mask, B, WIDTH)
    inv = tl.rsqrt(tl.sum(mix * mix, 1) / WIDTH + EPS)
    unit = mix * inv[:, None]
    gain = tl.load(GAIN + col)
    if DOUT is None:
        tl.store(OUT + ix, unit * gain[None, :], mask)
    else:
        grad = tl.load(DOUT + ix, mask, 0.).to(tl.float32)
        partial = tl.program_id(0) * WIDTH + col
        tl.store(DGAIN + partial, tl.sum(grad * unit, 0))
        du = grad * gain[None, :]
        dm = (du - unit * (tl.sum(du * unit, 1) / WIDTH)[:, None]) * inv[:, None]
        dx, dq0 = _source_grad(dm, mix, q, x, px, rx, sx, WIDTH)
        dy, dq1 = _source_grad(dm, mix, q, y, py, ry, sy, WIDTH)
        tl.store(DH + ix, dx, mask)
        tl.store(DRECENT + ix, dy, mask)
        dq = dq0 + dq1
        if OLDER is not None:
            dz, dq2 = _source_grad(dm, mix, q, z, pz, rz, sz, WIDTH)
            tl.store(DOLDER + ix, dz, mask)
            dq += dq2
        tl.store(DQUERY + partial, tl.sum(dq, 0))


class WindowReadout(torch.autograd.Function):
    """SW2 depth mix followed by the original full-width output RMSNorm."""

    @staticmethod
    def forward(ctx, h, query, gain, eps, recent, older=None):
        width = query.numel()
        rows = h.numel() // width
        if triton.next_power_of_2(width) != width:
            raise ValueError("SW2 requires a power-of-two model width")
        ctx.grid = (triton.cdiv(rows, 2),)
        ctx.args = (rows, width, eps, 2)
        out = h.new_empty((rows, width))
        _window_readout[ctx.grid](h, recent, older, query, gain, out, None, None, None, None, None, None,
                                  *ctx.args)
        ctx.save_for_backward(h, recent, older, query, gain)
        return out

    @staticmethod
    def backward(ctx, grad):
        h, recent, older, query, gain = ctx.saved_tensors
        dh, dr = torch.empty_like(h), torch.empty_like(recent)
        do = torch.empty_like(older) if older is not None else None
        dq = query.new_empty((ctx.grid[0], query.numel()))
        dg = torch.empty_like(dq)
        _window_readout[ctx.grid](h, recent, older, query, gain, None, grad.contiguous(), dh, dr, do, dq, dg,
                                  *ctx.args)
        return (dh, dq.sum(0), dg.sum(0), None, dr, do)[:len(ctx.needs_input_grad)]


@triton.jit
def _group_read_forward(
    H, V, W, SCALES, BIAS, PRE, QUERY, RECENT, OLDER, Q, C, ROWS,
    G: tl.constexpr, D: tl.constexpr, K: tl.constexpr, BT: tl.constexpr, BD: tl.constexpr,
    EPS: tl.constexpr, NORM_EPS: tl.constexpr,
):
    flat, group, lane, ix, channel = _coordinates(G, D, BT, BD, QUERY is not None)
    valid = flat < ROWS * G
    mask = valid[:, None] & (lane[None, :] < D)
    h = tl.load(H + ix, mask, 0.).to(tl.float32)
    v = tl.load(V + ix, mask, 0.).to(tl.float32)
    gate_inv = tl.rsqrt(tl.sum(h * h, 1) / D + EPS)
    # Controls always see the current h. Only the branch read mixes history.
    NS: tl.constexpr = 2 if K == 3 else 3
    for k in tl.static_range(K):
        wh = tl.load(W + (group[:, None] * K + k) * D + lane[None, :], lane[None, :] < D, 0.)
        gain = tl.load(SCALES + group * NS + _scale_group(k))
        b = tl.load(BIAS + group * K + k)
        t = b + (gain * gate_inv) * tl.sum(h * wh, 1)
        if k == 0:
            mu = t
        elif k == 1 or k == 2:
            t = _positive(t)
        elif k == 3:
            t = tl.sigmoid(t)
        tl.store(C + flat * 6 + k, t, valid)
    if K == 3:
        for k in tl.static_range(3, 6):
            tl.store(C + flat * 6 + k, 0.5, valid)
    off = mu[:, None] * v
    inv = tl.rsqrt(1. + tl.sum(off * off, 1) / D)
    if QUERY is not None:
        mixed = _mix(h, RECENT, OLDER, QUERY, ix, mask, BT // G, G * D)
        pos = tl.reshape(mixed[0], (BT, BD))
    else:
        pos = h
    q = (pos + off) * inv[:, None]
    if PRE is None:
        q = q.to(tl.bfloat16).to(tl.float32)
    scale = 1. / tl.sqrt(tl.sum(q * q, 1) / D + NORM_EPS)
    normed = q * scale[:, None]
    if PRE is not None:
        normed *= tl.load(PRE + channel, lane[None, :] < D, 0.)
    tl.store(Q + ix, normed, mask)


@triton.jit
def _group_read_backward(
    H, V, W, SCALES, C, PRE, DPRE, QUERY, RECENT, OLDER, DQUERY, DRECENT, DOLDER,
    DQ, DC, DH, DV, DZ, ROWS,
    G: tl.constexpr, D: tl.constexpr, K: tl.constexpr, BT: tl.constexpr, BD: tl.constexpr,
    EPS: tl.constexpr, NORM_EPS: tl.constexpr,
):
    flat, group, lane, ix, channel = _coordinates(G, D, BT, BD, QUERY is not None)
    valid = flat < ROWS * G
    mask = valid[:, None] & (lane[None, :] < D)
    h = tl.load(H + ix, mask, 0.).to(tl.float32)
    v = tl.load(V + ix, mask, 0.).to(tl.float32)
    gate_inv = tl.rsqrt(tl.sum(h * h, 1) / D + EPS)
    NS: tl.constexpr = 2 if K == 3 else 3
    offc = flat * 6
    mu = tl.load(C + offc, valid, 0.)
    off = mu[:, None] * v
    inv = tl.rsqrt(1. + tl.sum(off * off, 1) / D)
    if QUERY is not None:
        mix, query, x, y, z, px, py, pz, rx, ry, rz, sx, sy, sz = _mix(
            h, RECENT, OLDER, QUERY, ix, mask, BT // G, G * D)
        pos = tl.reshape(mix, (BT, BD))
    else:
        pos = h
    raw = pos + off
    q = raw * inv[:, None]
    if PRE is None:
        q = q.to(tl.bfloat16).to(tl.float32)
    scale = 1. / tl.sqrt(tl.sum(q * q, 1) / D + NORM_EPS)
    normed = q * scale[:, None]
    dy = tl.load(DQ + ix, mask, 0.).to(tl.float32)
    if PRE is not None:
        if QUERY is not None:
            cols = tl.program_id(0) * (G * D) + tl.arange(0, G * D)
            tl.store(DPRE + cols, tl.sum(tl.reshape(dy * normed, (BT // G, G * D)), 0))
        else:
            tile = (tl.program_id(0) * G + tl.program_id(1)) * D
            tl.store(DPRE + tile + lane, tl.sum(dy * normed, 0), lane < D)
        dy *= tl.load(PRE + channel, lane[None, :] < D, 0.)
    dq = (dy - normed * (tl.sum(dy * normed, 1) / D)[:, None]) * scale[:, None]
    if PRE is None:
        dq = dq.to(tl.bfloat16).to(tl.float32)
    direct = dq * inv[:, None]
    coeff = tl.sum(dq * raw, 1) / D * inv * inv * inv
    d_off = direct - off * coeff[:, None]
    if QUERY is not None:
        dout = tl.reshape(direct, (BT // G, G * D))
        dx, dw0 = _source_grad(dout, mix, query, x, px, rx, sx, G * D)
        dy1, dw1 = _source_grad(dout, mix, query, y, py, ry, sy, G * D)
        tl.store(DRECENT + ix, tl.reshape(dy1, (BT, BD)), mask)
        dwq = dw0 + dw1
        if OLDER is not None:
            dz2, dw2 = _source_grad(dout, mix, query, z, pz, rz, sz, G * D)
            tl.store(DOLDER + ix, tl.reshape(dz2, (BT, BD)), mask)
            dwq += dw2
        tl.store(DQUERY + tl.program_id(0) * (G * D) + tl.arange(0, G * D), tl.sum(dwq, 0))
        dh = tl.reshape(dx, (BT, BD))
    else:
        dh = direct
    dv = mu[:, None] * d_off
    grad_gate_h = tl.full((BT, BD), 0., tl.float32)
    query_mu_grad = tl.sum(v * d_off, 1)
    grad_row = DZ + flat * (K + 1)
    tl.store(grad_row + K, gate_inv, valid)
    for k in tl.static_range(K):
        g = tl.load(DC + offc + k, valid, 0.) if DC is not None else tl.full((BT,), 0., tl.float32)
        if k == 0:
            g += query_mu_grad
        elif k == 1 or k == 2:
            alpha = tl.load(C + offc + k, valid, 0.)
            g *= -libdevice.expm1(-alpha)
        elif k == 3:
            beta = tl.load(C + offc + k, valid, 0.)
            g *= beta * (1. - beta)
        tl.store(grad_row + k, g, valid)
        wh = tl.load(W + (group[:, None] * K + k) * D + lane[None, :], lane[None, :] < D, 0.)
        grad_gate_h += (g * tl.load(SCALES + group * NS + _scale_group(k)))[:, None] * wh
    gate_h = h * gate_inv[:, None]
    radial = tl.sum(grad_gate_h * gate_h, 1) / D
    dh += gate_inv[:, None] * (grad_gate_h - radial[:, None] * gate_h)
    tl.store(DH + ix, dh, mask)
    tl.store(DV + ix, dv, mask)


@triton.jit
def _group_partials(
    H,
    DZ,
    PW,
    PB,
    ROWS,
    D: tl.constexpr,
    K: tl.constexpr,
    G: tl.constexpr,
    CHUNK: tl.constexpr,
    BR: tl.constexpr,
    BC: tl.constexpr,
):
    tile = tl.program_id(0)
    split = tl.program_id(1)
    col = tile * BC + tl.arange(0, BC)
    group = tl.program_id(2)
    group_split = group * tl.cdiv(ROWS, CHUNK) + split
    controls = tl.arange(0, 16)
    sums = tl.full((16, BC), 0, tl.float32)
    biases = tl.full((16,), 0, tl.float32)
    for offset in tl.static_range(0, CHUNK, BR):
        row = split * CHUNK + offset + tl.arange(0, BR)
        ptrs = (row[:, None].to(tl.int64) * G + group) * D + col[None, :]
        valid = (row[:, None] < ROWS) & (col[None, :] < D)
        x = tl.load(H + ptrs, valid, 0)
        z = tl.load(
            DZ + (row[:, None].to(tl.int64) * G + group) * (K + 1) + controls[None, :],
            (row[:, None] < ROWS) & (controls[None, :] < K),
            0.0,
        )
        # Two BF16 limbs retain small FP32 control gradients in tensor-core dot products.
        if tile == 0:
            biases += tl.sum(z, 0)
        # Weight gradients use dz * inverse RMS.
        gate_inv = tl.load(
            DZ + (row.to(tl.int64) * G + group) * (K + 1) + K, row < ROWS, 0.0
        )
        z = z * gate_inv[:, None]
        hi = z.to(tl.bfloat16)
        lo = (z - hi.to(tl.float32)).to(tl.bfloat16)
        sums = tl.dot(tl.trans(hi), x, sums)
        sums = tl.dot(tl.trans(lo), x, sums)
    ptrs = (group_split * K + controls[:, None].to(tl.int64)) * D + col[None, :]
    tl.store(PW + ptrs, sums, (controls[:, None] < K) & (col[None, :] < D))
    if tile == 0:
        tl.store(PB + group_split * K + controls, biases, controls < K)


@triton.jit
def _reduce_group(
    PW,
    PB,
    W,
    SCALES,
    SP,
    DW,
    DB,
    DS,
    SPLITS,
    D: tl.constexpr,
    K: tl.constexpr,
    BS: tl.constexpr,
    BC: tl.constexpr,
):
    group = tl.program_id(2)
    weight = group * K * D
    scale = group * DS
    bias = DB + group * K
    _finish_parameters(
        PW + group * SPLITS * K * D,
        PB + group * SPLITS * K,
        W + weight,
        SCALES + scale,
        SP + group * K * tl.cdiv(D, BC),
        DW + weight,
        bias,
        bias + 1,
        bias + 3,
        bias + 4,
        SPLITS,
        D,
        K,
        BS,
        BC,
    )


@triton.jit
def _reduce_scale(
    PART, OUT, N: tl.constexpr, K: tl.constexpr, S: tl.constexpr, B: tl.constexpr
):
    group = tl.program_id(1)
    _finish_scales(PART + group * K * N, OUT + group * S, N, K, B)


class GroupedRead(torch.autograd.Function):
    @staticmethod
    def forward(ctx, h, v, weight, bias, scales, pre_gain, eps, query=None, recent=None, older=None):
        h, v = h.contiguous(), v.contiguous()
        groups, count, d = weight.shape
        rows = h.numel() // (groups * d)
        if query is not None:
            if (recent is None or query.shape != (groups * d,) or pre_gain is None
                    or triton.next_power_of_2(groups * d) != groups * d):
                raise ValueError("Window attention needs a full-width query, gain and at least one snapshot")
            for x in (recent, older):
                if x is not None and (x.shape != h.shape or not x.is_contiguous() or x.dtype != h.dtype):
                    raise ValueError("Expected contiguous Chord snapshots with the same layout as h")
        elif recent is not None or older is not None:
            raise ValueError("A window requires an attention query")
        # SW2 reduces across the full width. Independent 256-channel heads
        # fit in one warp, so their reductions need no cross-warp exchange.
        if query is not None:
            bt, ctx.warps = 2 * groups, 4
            ctx.grid = (triton.cdiv(rows, 2), 1)
        else:
            bt, ctx.warps = READ_TILES.get(d, (4, 4)) if pre_gain is not None else (4, 4)
            ctx.grid = (triton.cdiv(rows, bt), groups)
        ctx.constants = (groups, d, count, bt, triton.next_power_of_2(d), GATE_EPS,
                         eps if pre_gain is not None else LEGACY_NORM_EPS)
        q = torch.empty_like(h)
        c = weight.new_empty((*h.shape[:-1], 6))
        _group_read_forward[ctx.grid](
            h, v, weight, scales, bias, pre_gain, query, recent, older, q, c, rows, *ctx.constants,
            num_warps=ctx.warps,
        )
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(h, v, weight, c, scales, pre_gain, query, recent, older)
        return q, c

    @staticmethod
    def backward(ctx, gq, gc):
        h, v, weight, c, scales, pre_gain, query, recent, older = ctx.saved_tensors
        groups, count, d = weight.shape
        rows = h.numel() // (groups * d)
        dh, dv = torch.empty_like(h), torch.empty_like(v)
        dz = weight.new_empty((rows, groups, count + 1))
        shape = (ctx.grid[0], groups * d)
        dpre = pre_gain.new_empty(shape) if pre_gain is not None else None
        dquery = query.new_empty(shape) if query is not None else None
        drecent = torch.empty_like(recent) if recent is not None else None
        dolder = torch.empty_like(older) if older is not None else None
        _group_read_backward[ctx.grid](
            h, v, weight, scales, c, pre_gain, dpre, query, recent, older, dquery, drecent, dolder,
            gq.contiguous() if gq is not None else torch.zeros_like(h),
            gc.contiguous() if gc is not None else None, dh, dv, dz, rows, *ctx.constants,
            num_warps=ctx.warps,
        )
        chunk, cols = 256, 64
        splits, tiles = triton.cdiv(rows, chunk), triton.cdiv(d, cols)
        pw = weight.new_empty((groups, splits, count, d))
        pb = weight.new_empty((groups, splits, count))
        _group_partials[(tiles, splits, groups)](
            h, dz, pw, pb, rows, d, count, groups, chunk, 32, cols
        )
        dw, db, ds = (
            torch.empty_like(weight),
            weight.new_empty((groups, count)),
            torch.empty_like(scales),
        )
        sp = weight.new_empty((groups, count, tiles))
        _reduce_group[(tiles, count, groups)](
            pw,
            pb,
            weight,
            scales,
            sp,
            dw,
            db,
            scales.size(1),
            splits,
            d,
            count,
            triton.next_power_of_2(splits),
            cols,
        )
        _reduce_scale[(scales.size(1), groups)](
            sp, ds, tiles, count, scales.size(1), triton.next_power_of_2(tiles * count)
        )
        gain_grad = dpre.sum(0) if dpre is not None else None
        query_grad = dquery.sum(0) if dquery is not None else None
        return (dh, dv, dw, db, ds, gain_grad, None, query_grad, drecent, dolder)[:len(ctx.needs_input_grad)]
