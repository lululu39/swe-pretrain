"""Read one or four interleaved channel groups without packing or transposing states."""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

GATE_EPS = 1e-6
LEGACY_NORM_EPS = 1.1920928955078125e-7


@triton.jit
def _positive(x):
    # Same softplus evaluation order as the scalar reference.
    shift = tl.maximum(x, 0.0)
    return shift + libdevice.log(libdevice.exp(-shift) + libdevice.exp(x - shift))


@triton.jit
def _project(h, W, lane, D: tl.constexpr, k: tl.constexpr):
    w = tl.load(W + k * D + lane, lane < D, 0.0)
    return tl.sum(h * w[None, :], 1)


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
def _group_read_forward(
    H,
    V,
    W,
    SCALES,
    BIAS,
    PRE,
    Q,
    C,
    ROWS,
    G: tl.constexpr,
    D: tl.constexpr,
    K: tl.constexpr,
    BT: tl.constexpr,
    BD: tl.constexpr,
    EPS: tl.constexpr,
    NORM_EPS: tl.constexpr,
):
    row = tl.program_id(0) * BT + tl.arange(0, BT)
    lane = tl.arange(0, BD)
    group = tl.program_id(1)
    flat = row.to(tl.int64) * G + group
    ix = flat[:, None] * D + lane[None, :]
    W += group * K * D
    SCALES += group * (2 if K == 3 else 3)
    mask = (row[:, None] < ROWS) & (lane[None, :] < D)
    h = tl.load(H + ix, mask, 0.0).to(tl.float32)
    v = tl.load(V + ix, mask, 0.0).to(tl.float32)
    gate_inv = tl.rsqrt(tl.sum(h * h, 1) / D + EPS)
    BIAS += group * K
    mu = tl.load(BIAS) + (tl.load(SCALES + 0) * gate_inv) * _project(h, W, lane, D, 0)
    ap = _positive(
        tl.load(BIAS + 1)
        + (tl.load(SCALES + 1) * gate_inv) * _project(h, W, lane, D, 1)
    )
    al = _positive(
        tl.load(BIAS + 2)
        + (tl.load(SCALES + 1) * gate_inv) * _project(h, W, lane, D, 2)
    )
    if K == 6:
        beta = tl.sigmoid(
            tl.load(BIAS + 3)
            + (tl.load(SCALES + 2) * gate_inv) * _project(h, W, lane, D, 3)
        )
        gp = tl.load(BIAS + 4) + (tl.load(SCALES + 2) * gate_inv) * _project(
            h, W, lane, D, 4
        )
        gt = tl.load(BIAS + 5) + (tl.load(SCALES + 2) * gate_inv) * _project(
            h, W, lane, D, 5
        )
    else:
        beta, gp, gt = 0.5, 0.5, 0.5
    dest = C + flat * 6
    tl.store(dest, mu, row < ROWS)
    tl.store(dest + 1, ap, row < ROWS)
    tl.store(dest + 2, al, row < ROWS)
    tl.store(dest + 3, beta, row < ROWS)
    tl.store(dest + 4, gp, row < ROWS)
    tl.store(dest + 5, gt, row < ROWS)
    off = mu[:, None] * v
    inv = tl.rsqrt(1.0 + tl.sum(off * off, 1) / D)
    q = (h + off) * inv[:, None]
    if PRE is None:  # Preserve the original checkpoint's intermediate roundings.
        q = q.to(tl.bfloat16).to(tl.float32)
    scale = 1.0 / tl.sqrt(tl.sum(q * q, 1) / D + NORM_EPS)
    normed = q * scale[:, None]
    if PRE is not None:
        normed *= tl.load(PRE + group * D + lane, lane < D, 0.0)[None, :]
    tl.store(Q + ix, normed, mask)


@triton.jit
def _group_read_backward(
    H,
    V,
    W,
    SCALES,
    C,
    PRE,
    DPRE,
    DQ,
    DC,
    DH,
    DV,
    DZ,
    ROWS,
    G: tl.constexpr,
    D: tl.constexpr,
    K: tl.constexpr,
    BT: tl.constexpr,
    BD: tl.constexpr,
    EPS: tl.constexpr,
    NORM_EPS: tl.constexpr,
):
    row = tl.program_id(0) * BT + tl.arange(0, BT)
    lane = tl.arange(0, BD)
    group = tl.program_id(1)
    flat = row.to(tl.int64) * G + group
    ix = flat[:, None] * D + lane[None, :]
    W += group * K * D
    SCALES += group * (2 if K == 3 else 3)
    mask = (row[:, None] < ROWS) & (lane[None, :] < D)
    h = tl.load(H + ix, mask, 0.0).to(tl.float32)
    v = tl.load(V + ix, mask, 0.0).to(tl.float32)
    gate_inv = tl.rsqrt(tl.sum(h * h, 1) / D + EPS)
    offc = flat * 6
    mu = tl.load(C + offc, row < ROWS, 0.0)
    off = mu[:, None] * v
    inv = tl.rsqrt(1.0 + tl.sum(off * off, 1) / D)
    raw = h + off
    q = raw * inv[:, None]
    if PRE is None:
        q = q.to(tl.bfloat16).to(tl.float32)
    scale = 1.0 / tl.sqrt(tl.sum(q * q, 1) / D + NORM_EPS)
    normed = q * scale[:, None]
    dy = tl.load(DQ + ix, mask, 0.0).to(tl.float32)
    if PRE is not None:
        tile = (tl.program_id(0) * G + group) * D
        tl.store(DPRE + tile + lane, tl.sum(dy * normed, 0), lane < D)
        dy *= tl.load(PRE + group * D + lane, lane < D, 0.0)[None, :]
    dq = (dy - normed * (tl.sum(dy * normed, 1) / D)[:, None]) * scale[:, None]
    if PRE is None:
        dq = dq.to(tl.bfloat16).to(tl.float32)
    direct = dq * inv[:, None]
    coeff = tl.sum(dq * raw, 1) / D * inv * inv * inv
    d_off = direct - off * coeff[:, None]
    dh = direct
    dv = mu[:, None] * d_off
    grad_gate_h = tl.full((BT, BD), 0.0, tl.float32)
    query_mu_grad = tl.sum(v * d_off, 1)
    grad_row = DZ + flat * (K + 1)
    # Partials compute dL/d(effective weight), with the original
    # inverse RMS. Final reduction differentiates effective W[k] = s[group] * W[k].
    tl.store(grad_row + K, gate_inv, row < ROWS)
    for k in tl.static_range(K):
        g = tl.load(DC + offc + k, row < ROWS, 0.0)
        if k == 0:
            g += query_mu_grad
        elif k == 1 or k == 2:
            alpha = tl.load(C + offc + k, row < ROWS, 0.0)
            g *= -libdevice.expm1(-alpha)
        elif k == 3:
            beta = tl.load(C + offc + k, row < ROWS, 0.0)
            g *= beta * (1.0 - beta)
        tl.store(grad_row + k, g, row < ROWS)
        wh = tl.load(W + k * D + lane, lane < D, 0.0)
        grad_gate_h += (g * tl.load(SCALES + _scale_group(k)))[:, None] * wh[None, :]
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
    def forward(ctx, h, v, weight, bias, scales, pre_gain, eps):
        h, v = h.contiguous(), v.contiguous()
        groups, count, d = weight.shape
        rows = h.numel() // (groups * d)
        ctx.norm_eps = eps if pre_gain is not None else LEGACY_NORM_EPS
        q = torch.empty_like(h)
        c = weight.new_empty((*h.shape[:-1], 6))
        _group_read_forward[(triton.cdiv(rows, 4), groups)](
            h,
            v,
            weight,
            scales,
            bias,
            pre_gain,
            q,
            c,
            rows,
            groups,
            d,
            count,
            4,
            triton.next_power_of_2(d),
            GATE_EPS,
            ctx.norm_eps,
        )
        ctx.save_for_backward(h, v, weight, c, scales, pre_gain)
        return q, c

    @staticmethod
    def backward(ctx, gq, gc):
        h, v, weight, c, scales, pre_gain = ctx.saved_tensors
        groups, count, d = weight.shape
        rows = h.numel() // (groups * d)
        dh, dv = torch.empty_like(h), torch.empty_like(v)
        dz = weight.new_empty((rows, groups, count + 1))
        tiles = triton.cdiv(rows, 4)
        dpre = pre_gain.new_empty((tiles, groups * d)) if pre_gain is not None else None
        _group_read_backward[(tiles, groups)](
            h,
            v,
            weight,
            scales,
            c,
            pre_gain,
            dpre,
            gq.contiguous(),
            gc.contiguous(),
            dh,
            dv,
            dz,
            rows,
            groups,
            d,
            count,
            4,
            triton.next_power_of_2(d),
            GATE_EPS,
            ctx.norm_eps,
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
        return dh, dv, dw, db, ds, dpre.sum(0) if dpre is not None else None, None
