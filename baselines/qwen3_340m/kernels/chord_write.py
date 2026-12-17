"""Fused Chord write, optional two-block Soft Force attention, and backward."""
import torch
import triton
import triton.language as tl

FORCE_TAU = 0.05
# Keep 256-channel projections within one warp. Wider heads need more registers.
WRITE_WARPS = {256: 1, 1024: 2}


@triton.jit
def _score(x, q, width: tl.constexpr):
    # A single unscaled dot product over the full model width, as in Block AttnRes.
    inv = tl.rsqrt(tl.sum(x * x) / width + 1.1920928955078125e-7)
    return tl.sum(x * q) * inv, inv


@triton.jit
def _force_mix(x, RECENT, OLDER, QUERY, idx, channel, mask, WIDTH: tl.constexpr):
    q = tl.load(QUERY + channel, mask, 0.).to(tl.float32)
    y = tl.load(RECENT + idx, mask, 0.).to(tl.float32)
    sx, rx = _score(x, q, WIDTH)
    sy, ry = _score(y, q, WIDTH)
    if OLDER is not None:
        z = tl.load(OLDER + idx, mask, 0.).to(tl.float32)
        sz, rz = _score(z, q, WIDTH)
    else:
        z = tl.full(x.shape, 0., tl.float32)
        sz, rz = -float("inf"), 0.
    peak = tl.maximum(tl.maximum(sx, sy), sz)
    ex, ey, ez = tl.exp(sx - peak), tl.exp(sy - peak), tl.exp(sz - peak)
    inv = 1. / (ex + ey + ez)
    px, py, pz = ex * inv, ey * inv, ez * inv
    return px * x + py * y + pz * z, q, y, z, px, py, pz, rx, ry, rz, sx, sy, sz


@triton.jit
def _source_grad(g, ds, x, q, prob, inv, score, WIDTH: tl.constexpr):
    key = inv * x
    dx = prob * g + (ds * inv) * (q - (score / WIDTH) * key)
    return dx, ds * key


@triton.jit
def _head_sum(x):
    return tl.sum(x, 1, keep_dims=True)


@triton.jit
def _soft_update_write(
    H, V, F, P, POST, QUERY, RECENT, OLDER, PARTIAL, TOTAL,
    NH, NV, GH, GV, GTOTAL, DH, DV, DF, DP, DPOST, DQUERY, DRECENT, DOLDER,
    G: tl.constexpr, D: tl.constexpr, BLOCK: tl.constexpr, BACKWARD: tl.constexpr,
    TAU_SQ: tl.constexpr,
):
    # Only cross-head attention requires all heads of the token in one program.
    HEADS: tl.constexpr = 1 if QUERY is None else G
    row = tl.program_id(0) * HEADS + tl.arange(0, HEADS)[:, None]
    lane = tl.arange(0, BLOCK)[None, :]
    idx = row.to(tl.int64) * D + lane
    channel = (row % G) * D + lane
    h = tl.load(H + idx, lane < D, 0).to(tl.float32)
    v = tl.load(V + idx, lane < D, 0).to(tl.float32)
    force = tl.load(F + idx, lane < D, 0).to(tl.float32)
    perp = tl.load(P + 6 * row + 1)
    gain = tl.load(P + 6 * row + 2) - perp
    beta = tl.load(P + 6 * row + 3)
    gamma_par = tl.load(P + 6 * row + 4)
    gamma_perp = tl.load(P + 6 * row + 5)
    gamma_diff = gamma_par - gamma_perp
    f2 = _head_sum(force * force) / D
    fi = tl.rsqrt(f2 + TAU_SQ)
    soft = force * fi
    delta = soft
    if POST is not None:
        post = tl.load(POST + channel, lane < D, 0.0)
        delta = soft * post
    # Cache the unmixed post-gain force. An addition needs no saved activation.
    if TOTAL is not None:
        total = delta
        if PARTIAL is not None:
            total += tl.load(PARTIAL + idx, lane < D, 0.).to(tl.float32)
        tl.store(TOTAL + idx, total, lane < D)
    if QUERY is not None:
        current = delta
        delta, q, y, z, px, py, pz, rx, ry, rz, sx, sy, sz = _force_mix(
            current, RECENT, OLDER, QUERY, idx, channel, lane < D, G * D)
    v2 = _head_sum(v * v) / D
    den = tl.maximum(v2, 1e-12)
    along = _head_sum(delta * v) / D / den
    mixed = h + perp * delta + (gain * along) * v
    m2 = _head_sum(mixed * mixed) / D
    mi = tl.rsqrt(tl.maximum(m2, 1e-12))
    nxt = mixed * mi
    chord = nxt - h
    # Project both vectors in FP32 before rounding the new position to BF16.
    v_radial = _head_sum(v * nxt) / D
    chord_radial = _head_sum(chord * nxt) / D
    u = v - v_radial * nxt
    d = chord - chord_radial * nxt
    u2 = _head_sum(u * u) / D
    u_den = tl.maximum(u2, 1e-12)
    parallel = (_head_sum(d * u) / D) / u_den
    # Project the common displacement term once, in the same order as the baseline.
    mix = beta * v + gamma_perp * chord
    radial = _head_sum(mix * nxt) / D
    correction = gamma_diff * parallel
    if BACKWARD:
        gh = tl.load(GH + idx, lane < D, 0).to(tl.float32)
        gv = tl.load(GV + idx, lane < D, 0).to(tl.float32)
        # VJP of beta*u + gamma_perp*d + (gamma_par-gamma_perp)*parallel*u.
        coeff = gamma_diff * (_head_sum(gv * u) / D) / u_den
        gd = gamma_perp * gv + coeff * u
        gu = (beta + correction) * gv + coeff * (
            d - tl.where(u2 >= 1e-12, 2.0 * parallel * u, 0.0)
        )
        gu_radial = _head_sum(gu * nxt) / D
        gd_radial = _head_sum(gd * nxt) / D
        gv_direct = gu - gu_radial * nxt
        g_chord = gd - gd_radial * nxt
        g_nxt = (
            gh
            + g_chord
            - v_radial * gu
            - gu_radial * v
            - chord_radial * gd
            - gd_radial * chord
        )
        g_mixed = mi * (
            g_nxt - tl.where(m2 >= 1e-12, nxt * (_head_sum(g_nxt * nxt) / D), 0.0)
        )
        g_dot = gain * (_head_sum(g_mixed * v) / D) / den
        g_delta = perp * g_mixed + g_dot * v
        g_v = gv_direct + (gain * along) * g_mixed
        g_v += g_dot * (delta - tl.where(v2 >= 1e-12, 2.0 * along * v, 0.0))
        # Retire the large Chord intermediates before the depth-attention VJP.
        tl.store(DH + idx, g_mixed - g_chord, lane < D)
        tl.store(DV + idx, g_v, lane < D)
        tl.store(DP + 6 * row, 0.0)
        tl.store(DP + 6 * row + 1, _head_sum(g_mixed * (delta - along * v)))
        tl.store(DP + 6 * row + 2, _head_sum(g_mixed * (along * v)))
        tl.store(DP + 6 * row + 3, _head_sum(gv * u))
        parallel_vec = parallel * u
        tl.store(DP + 6 * row + 4, _head_sum(gv * parallel_vec))
        tl.store(DP + 6 * row + 5, _head_sum(gv * (d - parallel_vec)))
        if QUERY is not None:
            # Pairwise softmax VJP avoids subtracting two nearly identical
            # vectors when one source has almost all of the attention.
            gx = tl.sum(g_delta * current)
            gy = tl.sum(g_delta * y)
            xy = px * py * (gx - gy)
            if OLDER is not None:
                gz = tl.sum(g_delta * z)
                xz = px * pz * (gx - gz)
                yz = py * pz * (gy - gz)
                dz, dqz = _source_grad(g_delta, -xz - yz, z, q, pz, rz, sz, G * D)
                tl.store(DOLDER + idx, dz, lane < D)
            else:
                xz, yz = 0., 0.
            dy, dqy = _source_grad(g_delta, yz - xy, y, q, py, ry, sy, G * D)
            tl.store(DRECENT + idx, dy, lane < D)
            g_delta, dqx = _source_grad(g_delta, xy + xz, current, q, px, rx, sx, G * D)
            dq = dqx + dqy
            if OLDER is not None:
                dq += dqz
            tl.store(DQUERY + idx, dq, lane < D)
        if GTOTAL is not None:
            g_delta += tl.load(GTOTAL + idx, lane < D, 0.).to(tl.float32)
        # Both gradient paths pass through the original Soft Force exactly once.
        if POST is not None:
            tl.store(DPOST + idx, g_delta * soft, lane < D)
            g_delta *= post
        g_force = fi * (g_delta - soft * (_head_sum(g_delta * soft) / D))
        tl.store(DF + idx, g_force, lane < D)
    else:
        tl.store(NH + idx, nxt, lane < D)
        tl.store(NV + idx, (mix - radial * nxt) + correction * u, lane < D)


class SoftUpdateWrite(torch.autograd.Function):
    """Write a Chord state and optionally accumulate raw Soft Forces for future blocks."""

    @staticmethod
    @torch.amp.custom_fwd(device_type="cuda")
    def forward(ctx, h, v, force, controls, post_gain, collect=False, partial=None,
                query=None, recent=None, older=None):
        h, v, force = h.contiguous(), v.contiguous(), force.contiguous()
        groups, width = h.shape[-2:]
        if (query is None) != (recent is None) or (older is not None and recent is None):
            raise ValueError("Force attention requires a query and one or two completed blocks")
        if query is not None and (query.shape != (groups * width,) or not query.is_contiguous()
                                  or groups != 4 or post_gain is None):
            raise ValueError("Force attention requires four heads and a full-width query")
        for x in (partial, recent, older):
            if x is not None and (x.shape != h.shape or not x.is_contiguous() or x.dtype != h.dtype):
                raise ValueError("Force history must match the Chord state layout")
        if partial is not None and not collect:
            raise ValueError("A partial sum requires an active block")
        ctx.has_partial = partial is not None
        ctx.grid = (h.numel() // (width * (groups if query is not None else 1)),)
        ctx.shape = (groups, width, triton.next_power_of_2(width))
        ctx.warps = WRITE_WARPS.get(width, 4) if post_gain is not None and query is None else 4
        nh, nv = torch.empty_like(h), torch.empty_like(v)
        total = torch.empty_like(h) if collect else None
        _soft_update_write[ctx.grid](
            h, v, force, controls, post_gain, query, recent, older, partial, total,
            nh, nv, None, None, None, None, None, None, None, None, None, None, None,
            *ctx.shape, False, FORCE_TAU**2, num_warps=ctx.warps,
        )
        ctx.save_for_backward(h, v, force, controls, post_gain, query, recent, older)
        return (nh, nv, total) if collect else (nh, nv)

    @staticmethod
    @torch.amp.custom_bwd(device_type="cuda")
    def backward(ctx, gh, gv, gtotal=None):
        h, v, force, controls, post_gain, query, recent, older = ctx.saved_tensors
        dh, dv, df = torch.empty_like(h), torch.empty_like(v), torch.empty_like(force)
        dc = torch.empty_like(controls)
        shape = (h.size(0), h.size(1) * h.size(2))
        dpost = post_gain.new_empty(shape) if post_gain is not None else None
        dquery = query.new_empty(shape) if query is not None else None
        drecent = torch.empty_like(recent) if recent is not None else None
        dolder = torch.empty_like(older) if older is not None else None
        _soft_update_write[ctx.grid](
            h, v, force, controls, post_gain, query, recent, older, None, None,
            None, None, gh.contiguous(), gv.contiguous(), gtotal.contiguous() if gtotal is not None else None,
            dh, dv, df, dc, dpost, dquery, drecent, dolder,
            *ctx.shape, True, FORCE_TAU**2, num_warps=ctx.warps,
        )
        grads = (dh, dv, df, dc, dpost.sum(0) if dpost is not None else None, None,
                 gtotal if ctx.has_partial else None, dquery.sum(0) if dquery is not None else None,
                 drecent, dolder)
        return grads[:len(ctx.needs_input_grad)]
