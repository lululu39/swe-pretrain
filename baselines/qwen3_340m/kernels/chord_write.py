"""Fused update-based Chord write and backward with a soft RMS force denominator."""
import torch
import triton
import triton.language as tl

FORCE_TAU = 0.05
# Keep 256-channel projections within one warp. Wider heads need more registers.
WRITE_WARPS = {256: 1, 1024: 2}


@triton.jit
def _soft_update_write(
    H,
    V,
    F,
    P,
    POST,
    DPOST,
    NH,
    NV,
    GH,
    GV,
    DH,
    DV,
    DF,
    DP,
    G: tl.constexpr,
    D: tl.constexpr,
    BLOCK: tl.constexpr,
    BACKWARD: tl.constexpr,
    TAU_SQ: tl.constexpr,
):
    row = tl.program_id(0)
    lane = tl.arange(0, BLOCK)
    idx = row.to(tl.int64) * D + lane
    h = tl.load(H + idx, lane < D, 0).to(tl.float32)
    v = tl.load(V + idx, lane < D, 0).to(tl.float32)
    force = tl.load(F + idx, lane < D, 0).to(tl.float32)
    perp = tl.load(P + 6 * row + 1)
    gain = tl.load(P + 6 * row + 2) - perp
    beta = tl.load(P + 6 * row + 3)
    gamma_par = tl.load(P + 6 * row + 4)
    gamma_perp = tl.load(P + 6 * row + 5)
    gamma_diff = gamma_par - gamma_perp
    f2 = tl.sum(force * force, 0) / D
    fi = tl.rsqrt(f2 + TAU_SQ)
    soft = force * fi
    delta = soft
    if POST is not None:
        post = tl.load(POST + (row % G) * D + lane, lane < D, 0.0)
        delta = soft * post
    v2 = tl.sum(v * v, 0) / D
    den = tl.maximum(v2, 1e-12)
    along = tl.sum(delta * v, 0) / D / den
    mixed = h + perp * delta + (gain * along) * v
    m2 = tl.sum(mixed * mixed, 0) / D
    mi = tl.rsqrt(tl.maximum(m2, 1e-12))
    nxt = mixed * mi
    chord = nxt - h
    # Project both vectors in FP32 before rounding the new position to BF16.
    v_radial = tl.sum(v * nxt, 0) / D
    chord_radial = tl.sum(chord * nxt, 0) / D
    u = v - v_radial * nxt
    d = chord - chord_radial * nxt
    u2 = tl.sum(u * u, 0) / D
    u_den = tl.maximum(u2, 1e-12)
    parallel = (tl.sum(d * u, 0) / D) / u_den
    # Project the common displacement term once, in the same order as the baseline.
    mix = beta * v + gamma_perp * chord
    radial = tl.sum(mix * nxt, 0) / D
    correction = gamma_diff * parallel
    if BACKWARD:
        gh = tl.load(GH + idx, lane < D, 0).to(tl.float32)
        gv = tl.load(GV + idx, lane < D, 0).to(tl.float32)
        # VJP of beta*u + gamma_perp*d + (gamma_par-gamma_perp)*parallel*u.
        coeff = gamma_diff * (tl.sum(gv * u, 0) / D) / u_den
        gd = gamma_perp * gv + coeff * u
        gu = (beta + correction) * gv + coeff * (
            d - tl.where(u2 >= 1e-12, 2.0 * parallel * u, 0.0)
        )
        gu_radial = tl.sum(gu * nxt, 0) / D
        gd_radial = tl.sum(gd * nxt, 0) / D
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
            g_nxt - tl.where(m2 >= 1e-12, nxt * (tl.sum(g_nxt * nxt, 0) / D), 0.0)
        )
        g_dot = gain * (tl.sum(g_mixed * v, 0) / D) / den
        g_delta = perp * g_mixed + g_dot * v
        g_v = gv_direct + (gain * along) * g_mixed
        g_v += g_dot * (delta - tl.where(v2 >= 1e-12, 2.0 * along * v, 0.0))
        # Differentiate the channel gain before the smooth RMS denominator.
        if POST is not None:
            tl.store(DPOST + idx, g_delta * soft, lane < D)
            g_delta *= post
        g_force = fi * (g_delta - soft * (tl.sum(g_delta * soft, 0) / D))
        tl.store(DH + idx, g_mixed - g_chord, lane < D)
        tl.store(DV + idx, g_v, lane < D)
        tl.store(DF + idx, g_force, lane < D)
        tl.store(DP + 6 * row, 0.0)
        tl.store(DP + 6 * row + 1, tl.sum(g_mixed * (delta - along * v), 0))
        tl.store(DP + 6 * row + 2, tl.sum(g_mixed * (along * v), 0))
        tl.store(DP + 6 * row + 3, tl.sum(gv * u, 0))
        parallel_vec = parallel * u
        tl.store(DP + 6 * row + 4, tl.sum(gv * parallel_vec, 0))
        tl.store(DP + 6 * row + 5, tl.sum(gv * (d - parallel_vec), 0))
    else:
        tl.store(NH + idx, nxt, lane < D)
        tl.store(NV + idx, (mix - radial * nxt) + correction * u, lane < D)


class SoftUpdateWrite(torch.autograd.Function):
    @staticmethod
    @torch.amp.custom_fwd(device_type="cuda")
    def forward(ctx, h, v, force, controls, post_gain):
        h, v, force = h.contiguous(), v.contiguous(), force.contiguous()
        width = h.size(-1)
        rows = h.numel() // width
        ctx.warps = WRITE_WARPS.get(width, 4) if post_gain is not None else 4
        nh, nv = torch.empty_like(h), torch.empty_like(v)
        _soft_update_write[(rows,)](
            h,
            v,
            force,
            controls,
            post_gain,
            None,
            nh,
            nv,
            None,
            None,
            None,
            None,
            None,
            None,
            h.size(-2),
            width,
            triton.next_power_of_2(width),
            False,
            FORCE_TAU**2,
            num_warps=ctx.warps,
        )
        ctx.save_for_backward(h, v, force, controls, post_gain)
        return nh, nv

    @staticmethod
    @torch.amp.custom_bwd(device_type="cuda")
    def backward(ctx, gh, gv):
        h, v, force, controls, post_gain = ctx.saved_tensors
        width = h.size(-1)
        rows = h.numel() // width
        dh, dv, df = torch.empty_like(h), torch.empty_like(v), torch.empty_like(force)
        dc = torch.empty_like(controls)
        dpost = post_gain.new_empty((h.size(0), post_gain.numel())) if post_gain is not None else None
        _soft_update_write[(rows,)](
            h,
            v,
            force,
            controls,
            post_gain,
            dpost,
            None,
            None,
            gh.contiguous(),
            gv.contiguous(),
            dh,
            dv,
            df,
            dc,
            h.size(-2),
            width,
            triton.next_power_of_2(width),
            True,
            FORCE_TAU**2,
            num_warps=ctx.warps,
        )
        return dh, dv, df, dc, dpost.sum(0) if dpost is not None else None
