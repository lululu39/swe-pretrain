"""Recipe and checkpoint invariants for the full-data Qwen3 comparisons."""
import unittest

import torch

from baselines.qwen3_340m.model import BETA, CONFIG, METHODS, Qwen3, base
from baselines.qwen3_340m.train import BATCH, CONTEXT, MILESTONES, STEPS, TOKENS, initialize_training, learning_rates, recipe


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

    def test_chord_checkpoint_versions(self):
        for method, size in (("chord", 602_801_580), ("chord_multihead", 602_802_864)):
            with torch.device("meta"):
                current = Qwen3(method)
                old = Qwen3(method, chord_norm_version=1)
            self.assertEqual(sum(p.numel() for p in current.parameters()), size)
            self.assertEqual(sum(p.numel() for p in old.parameters()), size - 48 * 1024)
            self.assertEqual(set(current.state_dict()) - set(old.state_dict()),
                             {f"layers.{i}.post_{branch}_layernorm" for i in range(24) for branch in ("attn", "mlp")})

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

    def test_freeze_uses_last_completed_update(self):
        saved = (0.004167342525006759, 0.0016669370100027034)
        self.assertEqual(learning_rates(12330, .5, 18496), saved)
        self.assertNotEqual(learning_rates(12331, .5, 18496), saved)
        for index in (12331, 15000, 18495):
            self.assertEqual(learning_rates(index, .5, 18496, freeze_lr_at_step=12331), saved)

    def test_zero_adam_moves_only_four_head_projections(self):
        small = dict(CONFIG, hidden=64, layers=3, vocab=128, inter=128, heads=4, kv_heads=2, head_dim=16)
        control = Qwen3("chord_multihead", small)
        original = initialize_training(control)
        model = Qwen3("chord_multihead", small)
        opt = initialize_training(model, chord_w_zero_adam=True)
        reference = dict(control.named_parameters())
        weights = {p for block in model.layers for site in block.sites for p in site.weights}
        self.assertEqual(len(weights), 2 * small["layers"] * 4)
        enrolled = opt.muon + [opt.head] + opt.adam_params
        self.assertEqual(len(enrolled), len(set(enrolled)))
        self.assertEqual(set(enrolled), set(model.parameters()))
        self.assertEqual(len(opt.adam_params), len(original.adam_params) + len(weights))
        for name, p in model.named_parameters():
            ref = reference[name]
            if p in weights:
                self.assertIn(ref, set(original.muon))
                self.assertIn(p, set(opt.adam_params))
                self.assertEqual(p.shape, ref.shape)
                self.assertEqual(p.count_nonzero(), 0)
                self.assertGreater(ref.count_nonzero(), 0)
            else:
                self.assertTrue(torch.equal(p, ref), name)
                self.assertEqual(p in set(opt.adam_params), ref in set(original.adam_params))
        attn = initialize_training(Qwen3("attnres", small))
        for field in ("betas", "eps", "weight_decay", "fused"):
            self.assertEqual(opt.adam.param_groups[0][field], attn.adam.param_groups[0][field])

    def test_force_window_adds_only_zero_initialized_queries(self):
        cfg = dict(CONFIG, hidden=64, layers=4, vocab=128, inter=128, heads=4, kv_heads=2, head_dim=16)
        old = Qwen3("chord_multihead", cfg)
        sw = Qwen3("chord_multihead_sw_force", cfg)
        old.init_weights(0)
        sw.init_weights(0)
        for name, p in old.named_parameters():
            self.assertTrue(torch.equal(p, sw.get_parameter(name)), name)
        added = set(sw.state_dict()) - set(old.state_dict())
        self.assertEqual(added, {f"layers.{i // 2}.sites.{i % 2}.query" for i in range(6, 2 * cfg["layers"])})
        self.assertTrue(all(sw.get_parameter(n).count_nonzero() == 0 for n in added))
        full = Qwen3("chord_multihead_full_force", cfg)
        full.init_weights(0)
        self.assertEqual(sw.state_dict().keys(), full.state_dict().keys())
        for key, value in sw.state_dict().items():
            self.assertTrue(torch.equal(value, full.state_dict()[key]), key)
        with torch.device("meta"):
            full = Qwen3("chord_multihead_full_force")
            self.assertEqual(sum(p.numel() for p in full.parameters()), 602_802_864 + 42 * 1024)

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
                    if m.groups == 4 and name == "lm_head.weight":
                        gen = torch.Generator().manual_seed(2)
                        z = torch.nn.init.trunc_normal_(torch.empty_like(weight), 0., 1., -3., 3., generator=gen)
                        self.assertTrue(torch.equal(params[name], z / small["hidden"] ** .5))
                        self.assertFalse(torch.equal(weight, params[name]))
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
                    for block in m.layers:
                        for gain in (block.post_attn_layernorm, block.post_mlp_layernorm):
                            self.assertIn(gain, set(opt.adam_params))
                            self.assertTrue(torch.all(gain == 1))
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

        for heads, terminal, legacy in ((1, False, False), (4, False, False), (4, True, False), (1, False, True)):
            site = ChordSite(1024, heads, terminal).to(device)
            with torch.no_grad():
                site.reset(gen)
                if not terminal:
                    site.bias.view(heads, 6)[:, 4].fill_(.6)
                site.scales.fill_(.1)
            h, v, force = [sample((67, heads, 1024 // heads)) for _ in range(3)]
            with torch.no_grad():
                v[0].zero_()
                force[1].zero_()
                h[0].mul_(.01)  # Make the RMSNorm epsilon visible.
            pre, post = [torch.rand(1024, device=device, generator=gen).add_(.5).requires_grad_() for _ in range(2)]
            read, control = site(h, v, None if legacy else pre, CONFIG["eps"])
            actual = (read, control, *SoftUpdateWrite.apply(h, v, force, control, None if legacy else post))
            x, u = h.float(), v.float()
            gate = x * (x.square().mean(-1, keepdim=True) + 1e-6).rsqrt()
            z = torch.einsum("nhd,hkd->nhk", gate, torch.stack(list(site.weights)))
            groups = [0, 1, 1, 2, 2, 2][:site.count]
            z = site.bias.view(heads, -1) + z * site.scales.view(heads, -1)[:, groups]
            tail = torch.full_like(z, .5) if terminal else torch.cat((z[..., 3:4].sigmoid(), z[..., 4:]), -1)
            c = torch.cat((z[..., :1], F.softplus(z[..., 1:3]), tail), -1)
            mu, perp, par, beta, gp, gt = c.split(1, -1)
            offset = mu * u
            lookahead = (x + offset) * (1 + offset.square().mean(-1, keepdim=True)).rsqrt()
            delta = force.float() * (force.float().square().mean(-1, keepdim=True) + .05**2).rsqrt()
            if legacy:
                query = F.rms_norm(lookahead.bfloat16().float(), (lookahead.size(-1),))
            else:
                query = F.rms_norm(lookahead, (lookahead.size(-1),), eps=1e-5) * pre.view(heads, -1)
                delta = delta * post.view(heads, -1)
                self.assertLess((read != query.bfloat16()).float().mean(), .001)
            pos = x + perp * delta + (par - perp) * project(delta, u)
            pos = pos * pos.square().mean(-1, keepdim=True).clamp_min(1e-12).rsqrt()

            def tangent(y):
                return y - (y * pos).mean(-1, keepdim=True) * pos

            vel, move = tangent(u), tangent(pos - x)
            new_v = beta * vel + gt * move + (gp - gt) * project(move, vel)
            expected = (query.bfloat16(), c, pos.bfloat16(), new_v.bfloat16())
            seeds = [torch.randn_like(y) for y in actual]
            args = [h, v, force, *site.parameters()]
            if not legacy:
                args.extend([pre, post])
            ga = torch.autograd.grad(actual, args, seeds)
            gb = torch.autograd.grad(expected, args, seeds)
            for a, b in zip((*actual, *ga), (*expected, *gb), strict=True):
                self.assertTrue(torch.isfinite(a).all())
                self.assertLess((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-6), .025)

    def test_force_window_write_against_autograd(self):
        from torch.nn import functional as F
        from baselines.qwen3_340m.model import SoftUpdateWrite

        device = torch.device("cuda", torch.cuda.current_device())
        gen = torch.Generator(device=device).manual_seed(807)
        shape = (257, 4, 256)

        def draw(*dims):
            return torch.randn(*dims, device=device, generator=gen)

        def project(x, v):
            return (x * v).mean(-1, keepdim=True) / v.square().mean(-1, keepdim=True).clamp_min(1e-12) * v

        # Exercise every history length, including the last block with no further accumulation.
        for n, collect, first in ((0, True, True), (0, True, False), (1, True, False),
                                  (2, True, True), (2, True, False), (2, False, True),
                                  (3, True, False), (4, True, False), (5, True, True),
                                  (6, True, False), (7, False, True)):
            h, v, raw = [draw(*shape).bfloat16() for _ in range(3)]
            v[0].zero_()
            raw[1].zero_()
            controls = draw(257, 4, 6) * .1 + h.new_tensor([0, .15, .1, .6, .4, .5]).float()
            gain = draw(1024) * .2 + 1
            partial = None if first else draw(*shape).bfloat16()
            query = draw(1024) * .03 if n else None
            history = [(draw(*shape) * (i + 1)).bfloat16() for i in range(n)]
            args = (h, v, raw, controls, gain, collect, partial, query, *history)
            inputs = [x.requires_grad_() for x in args if torch.is_tensor(x)]
            actual = SoftUpdateWrite.apply(*args)

            x, u, f = h.float(), v.float(), raw.float()
            force = f * (f.square().mean(-1, keepdim=True) + .05**2).rsqrt() * gain.view(4, -1)
            delta = force
            if n:
                sources = torch.stack([force, *[m.float() for m in history]], 1).flatten(-2)
                keys = F.rms_norm(sources, (1024,), eps=torch.finfo(torch.float32).eps)
                scores = (keys * query).sum(-1)
                delta = (scores.softmax(1)[..., None] * sources).sum(1).view_as(x)
            _, at, ap, beta, gp, gt = controls.split(1, -1)
            new = x + at * delta + (ap - at) * project(delta, u)
            new = new / new.square().mean(-1, keepdim=True).sqrt()

            def tangent(y):
                return y - (y * new).mean(-1, keepdim=True) * new

            vel, step = tangent(u), tangent(new - x)
            nv = beta * vel + gt * step + (gp - gt) * project(step, vel)
            expected = (new.bfloat16(), nv.bfloat16())
            if collect:
                total = force if first else partial.float() + force
                expected += (total.bfloat16(),)
            grads = [draw(*z.shape).to(z.dtype) for z in actual]
            got = torch.autograd.grad(actual, inputs, grads)
            ref = torch.autograd.grad(expected, inputs, grads)
            for a, b in zip((*actual, *got), (*expected, *ref), strict=True):
                err = (a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-6)
                self.assertLess(err, .01, (n, collect, first, a.shape, err))

    def test_force_window_boundaries(self):
        for full in (False, True):
            with self.subTest(full=full):
                self._check_force_boundaries(full)

    def _check_force_boundaries(self, full):
        from unittest.mock import patch
        from baselines.qwen3_340m.model import SoftUpdateWrite

        device = torch.device("cuda", torch.cuda.current_device())
        cfg = dict(CONFIG, hidden=256, vocab=512, heads=4, kv_heads=2, inter=512)
        model = Qwen3("chord_multihead_full_force" if full else "chord_multihead_sw_force", cfg).to(device)
        model.init_weights(0)
        write = SoftUpdateWrite.apply
        completed, states = [], []

        def observe(h, v, force, controls, post, collect, partial, query, *history):
            k = len(states)
            self.assertEqual(collect, k < 42)
            self.assertEqual(partial is None, k % 6 == 0 or not collect)
            if partial is not None:
                self.assertIs(partial, states[-1][2])
            self.assertIs(query, model.layers[k // 2].sites[k % 2].query)
            self.assertEqual(len(history), k // 6 if full else min(k // 6, 2))
            for snapshot, expected in zip(history, reversed(completed if full else completed[-2:]), strict=True):
                torch.testing.assert_close(snapshot, expected, rtol=0, atol=0)
                self.assertTrue(snapshot.requires_grad)
            result = write(h, v, force, controls, post, collect, partial, query, *history)
            states.append(result)
            if collect and k % 6 == 5:
                raw = result[2].flatten(-2)
                completed.append(base.rms_norm(raw, None, cfg["eps"]).view_as(h))
            return result

        ids = torch.arange(31, device=device)
        cu, length = base.doc_boundaries(ids[None])
        rope = base.rope_tables(length, cfg["head_dim"], cfg["rope_theta"], device)
        with patch.object(SoftUpdateWrite, "apply", side_effect=observe):
            out = model.hidden(ids, *rope, cu, length)
        self.assertEqual(len(states), 48)
        self.assertEqual(len(completed), 7)
        self.assertTrue(torch.equal(out, base.rms_norm(states[-1][0].flatten(-2), model.norm, cfg["eps"])))
        # Isolate the history path. The last force enters the sum before mixing.
        grads = torch.autograd.grad((completed[1].float() * torch.randn_like(completed[1].float())).mean(),
                                    [states[6][2], model.layers[5].sites[1].query], allow_unused=True)
        self.assertGreater(grads[0].norm(), 0)
        self.assertTrue(grads[1] is None or grads[1].count_nonzero() == 0)
