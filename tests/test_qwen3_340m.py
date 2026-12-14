"""Recipe and checkpoint invariants for the full-data Qwen3 comparisons."""
import unittest

import torch

from baselines.qwen3_340m.model import CONFIG, METHODS, BETA, Qwen3, base
from baselines.qwen3_340m.train import BATCH, CONTEXT, MILESTONES, STEPS, TOKENS, learning_rates, recipe


class ResidualRecipe(unittest.TestCase):
    def test_official_size_and_schedule(self):
        with torch.device("meta"):
            m = Qwen3("vanilla")
        self.assertEqual(sum(p.numel() for p in m.parameters()), 602_509_312)
        self.assertEqual(TOKENS // (BATCH * CONTEXT), STEPS)
        self.assertEqual(MILESTONES, (6166, 12331, 18496))
        self.assertEqual(recipe.lr_factor(12330, STEPS), 1.)
        self.assertAlmostEqual(recipe.lr_factor(18495, STEPS), (STEPS - 18495) / (STEPS - 12331))
        self.assertEqual(recipe.lr_factor(STEPS, STEPS), 0.)

    def test_learning_rate_multiplier(self):
        for step in (0, 12330, 18495, STEPS):
            factor = recipe.lr_factor(step, STEPS)
            self.assertEqual(learning_rates(step, 1.0), (.02 * factor, .008 * factor))
            self.assertEqual(learning_rates(step, .5), (.01 * factor, .004 * factor))

    def test_complete_decay_at_thirty_percent(self):
        end = MILESTONES[-1]
        for step in (0, 3699, 3700, 3701, 6165, 12330, end - 1, end):
            factor = min(1., (end - step) / 14796)
            muonh, adam = learning_rates(step, .5, end)
            self.assertAlmostEqual(muonh, .01 * factor)
            self.assertAlmostEqual(adam, .004 * factor)

    def test_optimizer_ownership_and_initialization(self):
        small = dict(CONFIG, hidden=64, layers=3, vocab=128, inter=128, heads=4, kv_heads=2, head_dim=16)
        ref = base.Qwen3(small)
        ref.init_weights(0)
        for method in METHODS:
            with self.subTest(method=method):
                m = Qwen3(method, small)
                m.init_weights(0)
                params = dict(m.named_parameters())
                for name, weight in ref.named_parameters():
                    if m.chord and name.endswith(("post_attn_layernorm", "post_mlp_layernorm")):
                        self.assertNotIn(name, params)
                    else:
                        self.assertTrue(torch.equal(weight, params[name]), name)
                opt = recipe.MuonH(m)
                self.assertIs(opt.head, m.lm_head.weight)
                enrolled = opt.muon + [opt.head] + opt.adam_params
                self.assertEqual(len(enrolled), len(set(enrolled)))
                self.assertEqual(set(params.values()), set(enrolled))
                for key, p in params.items():
                    if key in ref.state_dict():
                        continue
                    if p.ndim == 2:
                        self.assertIn(p, set(opt.muon))
                        self.assertGreater(p.norm().item(), 0)
                    else:
                        self.assertIn(p, set(opt.adam_params))
                    if "quer" in key:
                        self.assertEqual(p.count_nonzero(), 0)
                if m.chord:
                    b = m.layers[0].sites[0].bias.view(m.groups, 6)
                    torch.testing.assert_close(b[:, 3].sigmoid(), b.new_tensor(BETA if m.groups == 4 else [.5]))
                    self.assertEqual(m.layers[-1].sites[1].count, 3)


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA BF16 and the Hopper kernels")
class ResidualKernels(unittest.TestCase):
    def test_tiled_ce_matches_original_head(self):
        from baselines.qwen3_340m.train import tiled_ce

        device = torch.device("cuda", torch.cuda.current_device())
        gen = torch.Generator(device=device).manual_seed(91)
        h = torch.randn(311, 128, generator=gen, device=device, dtype=torch.bfloat16, requires_grad=True)
        head = torch.randn(512, 128, generator=gen, device=device) * .1
        target = torch.randint(512, (311,), generator=gen, device=device)
        weights = torch.ones(311, device=device)
        weights[-1] = 0
        original_dw = torch.empty_like(head)
        original = recipe.ChunkedCE.apply(h, head, target, weights, 64, original_dw)
        original_dh, = torch.autograd.grad(original, h)
        loss, dh, dw = tiled_ce(h, head, target, weights, chunk=64)
        torch.testing.assert_close(loss, original)
        torch.testing.assert_close(dh, original_dh)
        self.assertLess((dw.float() - original_dw).norm() / original_dw.norm(), .005)

    def test_chord_read_write_vjp(self):
        from torch.nn import functional as F
        from baselines.qwen3_340m.model import ChordSite, SoftUpdateWrite

        device = torch.device("cuda", torch.cuda.current_device())
        gen = torch.Generator(device=device).manual_seed(92)

        def sample(shape):
            return torch.randn(shape, device=device, dtype=torch.bfloat16, generator=gen).requires_grad_()

        def project(x, direction):
            den = direction.square().mean(-1, keepdim=True).clamp_min(1e-12)
            return (x * direction).mean(-1, keepdim=True) / den * direction

        for heads in (1, 4):
            site = ChordSite(1024, heads, False).to(device)
            with torch.no_grad():
                site.reset(gen)
                site.bias.view(heads, 6)[:, 4].fill_(.6)
                site.scales.fill_(.1)
            h, v, force = [sample((67, heads, 1024 // heads)) for _ in range(3)]
            with torch.no_grad():
                v[0].zero_()
                force[1].zero_()
            read, control = site(h, v)
            actual = (read, control, *SoftUpdateWrite.apply(h, v, force, control))
            x, u = h.float(), v.float()
            gate = x * (x.square().mean(-1, keepdim=True) + 1e-6).rsqrt()
            z = torch.einsum("nhd,hkd->nhk", gate, torch.stack(list(site.weights)))
            z = site.bias.view(heads, 6) + z * site.scales.view(heads, 3)[:, [0, 1, 1, 2, 2, 2]]
            c = torch.cat((z[..., :1], F.softplus(z[..., 1:3]), z[..., 3:4].sigmoid(), z[..., 4:]), -1)
            mu, perp, par, beta, gp, gt = c.split(1, -1)
            offset = mu * u
            lookahead = ((x + offset) * (1 + offset.square().mean(-1, keepdim=True)).rsqrt()).bfloat16()
            query = F.rms_norm(lookahead.float(), (lookahead.size(-1),), eps=1.1920928955078125e-7)
            delta = force.float() * (force.float().square().mean(-1, keepdim=True) + .05**2).rsqrt()
            pos = x + perp * delta + (par - perp) * project(delta, u)
            pos = pos * pos.square().mean(-1, keepdim=True).clamp_min(1e-12).rsqrt()

            def tangent(y):
                return y - (y * pos).mean(-1, keepdim=True) * pos

            vel, move = tangent(u), tangent(pos - x)
            new_v = beta * vel + gt * move + (gp - gt) * project(move, vel)
            expected = (query.bfloat16(), c, pos.bfloat16(), new_v.bfloat16())
            seeds = [torch.randn_like(y) for y in actual]
            args = [h, v, force, *site.parameters()]
            ga = torch.autograd.grad(actual, args, seeds)
            gb = torch.autograd.grad(expected, args, seeds)
            for a, b in zip((*actual, *ga), (*expected, *gb), strict=True):
                self.assertTrue(torch.isfinite(a).all())
                self.assertLess((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-6), .025)
