"""Behavior lock for budgeted / successive-halving spatial polish (exp52/exp53).

covers: R1, R2, R3, R4
"""
import math
import unittest

import torch

from experiments.exp32_reviewer_rebuttal_gpu import _optimize_multistart_microbatched, _se3_exp
from experiments.exp33_softspot_fixes_gpu import _optimize_multistart_topk
from experiments.refinement_policies import (
    POLICIES,
    budgeted_polish,
    candidate_steps,
    parse_schedule,
)


def _blob_pair(dT, gain=1.0):
    """Smooth differentiable toy renderer: two Gaussian blobs moved by the pose."""
    size = 24
    ys, xs = torch.meshgrid(torch.linspace(-1, 1, size), torch.linspace(-1, 1, size), indexing="ij")
    centre = gain * (dT[:, :3, 3] / 20.0 + dT[:, :3, :3].sum(dim=-1) * 0.05)
    def blob(cx, cy, width):
        g = torch.exp(-((xs[None] - cx[:, None, None]) ** 2 + (ys[None] - cy[:, None, None]) ** 2) / width)
        return g[:, None]
    return blob(centre[:, 0], centre[:, 1], 0.08), blob(centre[:, 2], centre[:, 0], 0.12)


def _targets():
    truth = torch.tensor([[0.02, -0.03, 0.01, 3.0, -2.0, 1.5]])
    with torch.no_grad():
        return _blob_pair(_se3_exp(truth))


def _pool(n, seed=7):
    g = torch.Generator().manual_seed(seed)
    rot = (torch.rand(n, 3, generator=g) - 0.5) * 0.2
    trans = (torch.rand(n, 3, generator=g) - 0.5) * 12.0
    return torch.cat([rot, trans], dim=1)


class ScheduleValidation(unittest.TestCase):
    def test_r4_rejects_invalid_schedules(self):
        for bad in ([], [(0, 5)], [(4, 0)], [(4, 5), (8, 5)], [(4, 5), (4, 5)], [(2, 5), (-1, 3)]):
            with self.subTest(schedule=bad):
                with self.assertRaises(ValueError):
                    parse_schedule(bad, pool_size=8)
        for first_round_smaller_or_larger in ([(16, 5)], [(4, 5)], [(4, 5), (2, 5)]):
            with self.subTest(schedule=first_round_smaller_or_larger):
                with self.assertRaises(ValueError):
                    parse_schedule(first_round_smaller_or_larger, pool_size=8)

    def test_r3_k4_p20_is_the_frozen_hybrid_polish(self):
        from experiments.journal_protocol import PROTOCOL
        self.assertEqual(POLICIES["K4-P20"]["schedule"], [(4, PROTOCOL["steps"]["polish"])])
        self.assertEqual(POLICIES["K4-P20"]["survivors"], 4)
        for policy in POLICIES.values():
            self.assertEqual(policy["schedule"][0][0], policy["survivors"])

    def test_r3_candidate_step_budget(self):
        self.assertEqual(candidate_steps(POLICIES["K4-P20"]), 80)
        self.assertEqual(candidate_steps(POLICIES["K4-P40"]), 160)
        self.assertEqual(candidate_steps(POLICIES["K8-P20"]), 160)
        self.assertEqual(candidate_steps(POLICIES["K8-SH40"]), 160)
        self.assertEqual(candidate_steps(POLICIES["K8-SH80"]), 320)


class BudgetedPolish(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.xA, self.xB = _targets()
        self.pool = _pool(8)

    def test_r1_single_round_matches_batched_reference(self):
        ref_theta, ref_loss = _optimize_multistart_topk(
            _blob_pair, self.pool, self.xA, self.xB, 12, top_k=8, lr_rot=0.008, lr_trans=0.8)
        out = budgeted_polish(_blob_pair, self.pool, self.xA, self.xB, [(8, 12)], lr_rot=0.008, lr_trans=0.8)
        order = torch.argsort(ref_loss)
        self.assertTrue(torch.allclose(out.theta, ref_theta[order], atol=2e-5), (out.theta, ref_theta[order]))
        self.assertTrue(torch.allclose(out.losses, ref_loss[order], atol=2e-6))

    def test_r1_single_round_matches_microbatched_reference(self):
        ref_theta, ref_loss = _optimize_multistart_microbatched(
            _blob_pair, self.pool[:4], self.xA, self.xB, 9, micro_batch=2, lr_rot=0.008, lr_trans=0.8)
        out = budgeted_polish(_blob_pair, self.pool[:4], self.xA, self.xB, [(4, 9)], lr_rot=0.008,
                              lr_trans=0.8, micro_batch=2)
        self.assertTrue(torch.allclose(out.theta[:1], ref_theta, atol=2e-5))
        self.assertTrue(torch.allclose(out.losses[:1], ref_loss, atol=2e-6))

    def test_r1_matches_reference_when_gradient_clamps_engage(self):
        steep = lambda dT: _blob_pair(dT, gain=3.0)
        with torch.no_grad():
            xA, xB = steep(_se3_exp(torch.tensor([[0.02, -0.03, 0.01, 3.0, -2.0, 1.5]])))
        params = self.pool.clone().requires_grad_(True)
        from experiments.exp32_reviewer_rebuttal_gpu import _biplanar_edge_loss
        _biplanar_edge_loss(*steep(_se3_exp(params)), xA, xB).sum().backward()
        self.assertGreater(float(params.grad[:, :3].abs().max()), 0.25)  # rotation clamp is active
        ref_theta, ref_loss = _optimize_multistart_topk(steep, self.pool, xA, xB, 10, top_k=8, lr_rot=0.008, lr_trans=0.8)
        out = budgeted_polish(steep, self.pool, xA, xB, [(8, 10)], lr_rot=0.008, lr_trans=0.8)
        order = torch.argsort(ref_loss)
        self.assertTrue(torch.allclose(out.theta, ref_theta[order], atol=2e-5))
        self.assertTrue(torch.allclose(out.losses, ref_loss[order], atol=2e-6))

    def test_r2_halving_keeps_lowest_loss_and_carries_state(self):
        out = budgeted_polish(_blob_pair, self.pool, self.xA, self.xB, [(8, 4), (4, 4), (2, 6)],
                              lr_rot=0.008, lr_trans=0.8)
        self.assertEqual([r["kept"] for r in out.rounds], [8, 4, 2])
        self.assertEqual([r["steps"] for r in out.rounds], [4, 4, 6])
        # Each elimination keeps exactly the lowest ranking losses of the previous round.
        for previous, current in zip(out.rounds, out.rounds[1:]):
            ranked = sorted(range(len(previous["end_losses"])), key=previous["end_losses"].__getitem__)
            self.assertEqual(sorted(previous["survivor_ids"][i] for i in ranked[:current["kept"]]),
                             sorted(current["survivor_ids"]))
        self.assertEqual(out.candidate_steps, 8 * 4 + 4 * 4 + 2 * 6)
        # Carrying Adam state through one elimination equals an uninterrupted run of the survivors.
        survivors = out.rounds[1]["survivor_ids"]
        uninterrupted = budgeted_polish(_blob_pair, self.pool, self.xA, self.xB, [(8, 8)], lr_rot=0.008, lr_trans=0.8,
                                        total_schedule_steps=14)
        by_id = {i: t for i, t in zip(uninterrupted.ids, uninterrupted.theta)}
        two_round = budgeted_polish(_blob_pair, self.pool, self.xA, self.xB, [(8, 4), (4, 4)], lr_rot=0.008,
                                    lr_trans=0.8, total_schedule_steps=14)
        for i, theta in zip(two_round.ids, two_round.theta):
            self.assertIn(i, survivors)
            self.assertTrue(torch.allclose(theta, by_id[i], atol=2e-5))

    def test_r3_best_first_and_finite(self):
        out = budgeted_polish(_blob_pair, self.pool, self.xA, self.xB, POLICIES["K8-SH40"]["schedule"],
                              lr_rot=0.008, lr_trans=0.8)
        self.assertEqual(out.theta.shape, (2, 6))
        self.assertTrue(bool(torch.all(out.losses[:-1] <= out.losses[1:])))
        self.assertTrue(all(math.isfinite(float(v)) for v in out.losses))
        self.assertLess(float(out.losses[0]), float(_initial_loss(self.pool, self.xA, self.xB).min()))


def _initial_loss(pool, xA, xB):
    from experiments.exp32_reviewer_rebuttal_gpu import _biplanar_edge_loss
    with torch.no_grad():
        return _biplanar_edge_loss(*_blob_pair(_se3_exp(pool)), xA, xB)


if __name__ == "__main__":
    unittest.main()
