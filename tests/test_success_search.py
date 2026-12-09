"""Behavior lock for the threshold-free success levers (exp54/exp55).

covers: R1, R2, R3
"""
import unittest

import torch

from experiments.exp32_reviewer_rebuttal_gpu import _sample_multistart_theta, _se3_exp
from experiments.exp33_softspot_fixes_gpu import _optimize_multistart_topk
from experiments.success_search import expanded_cloud, recentred_search, screen_chunked


def _blob_pair(dT):
    """Smooth differentiable toy renderer (same as test_refinement_policies; copied because Kaggle's
    site-packages ``tests`` package shadows this namespace package)."""
    ys, xs = torch.meshgrid(torch.linspace(-1, 1, 24), torch.linspace(-1, 1, 24), indexing="ij")
    centre = dT[:, :3, 3] / 20.0 + dT[:, :3, :3].sum(dim=-1) * 0.05

    def blob(cx, cy, width):
        return torch.exp(-((xs[None] - cx[:, None, None]) ** 2 + (ys[None] - cy[:, None, None]) ** 2) / width)[:, None]
    return blob(centre[:, 0], centre[:, 1], 0.08), blob(centre[:, 2], centre[:, 0], 0.12)


def _targets():
    with torch.no_grad():
        return _blob_pair(_se3_exp(torch.tensor([[0.02, -0.03, 0.01, 3.0, -2.0, 1.5]])))


def _pool(n, seed=7):
    g = torch.Generator().manual_seed(seed)
    return torch.cat([(torch.rand(n, 3, generator=g) - 0.5) * 0.2, (torch.rand(n, 3, generator=g) - 0.5) * 12.0], dim=1)


def _scripted_stage(losses):
    """Stage stub: round r returns pose 'r' with the scripted loss and records the centre it was given."""
    calls = []

    def stage(centre, round_index):
        calls.append((centre, round_index))
        return f'pose{round_index}', losses[round_index - 1], dict(note=round_index)
    return stage, calls


class RecentredSearch(unittest.TestCase):
    def test_r1_accepts_improvements_and_stops_at_first_non_improving_round(self):
        stage, calls = _scripted_stage([0.20, 0.1995, 0.05])
        pose, loss, trace = recentred_search(stage, ('pose0', 0.40), max_extra_rounds=3, tol=1e-3)
        self.assertEqual((pose, loss), ('pose1', 0.20))
        self.assertEqual([c[0] for c in calls], ['pose0', 'pose1'])  # each round is centred on the current best
        self.assertEqual([t['accepted'] for t in trace], [True, True, False])
        self.assertEqual(len(calls), 2)  # round 3 never runs after a non-improving round

    def test_r1_never_returns_a_worse_answer_than_the_first_search(self):
        stage, calls = _scripted_stage([0.55])
        pose, loss, trace = recentred_search(stage, ('pose0', 0.40), max_extra_rounds=2, tol=1e-3)
        self.assertEqual((pose, loss), ('pose0', 0.40))
        self.assertEqual(len(calls), 1)
        self.assertFalse(trace[-1]['accepted'])

    def test_r1_zero_extra_rounds_is_the_first_search(self):
        stage, calls = _scripted_stage([0.01])
        self.assertEqual(recentred_search(stage, ('pose0', 0.4), max_extra_rounds=0)[:2], ('pose0', 0.4))
        self.assertEqual(calls, [])

    def test_r1_rejects_negative_round_budget_and_tolerance(self):
        stage, _ = _scripted_stage([0.1])
        for kwargs in (dict(max_extra_rounds=-1), dict(max_extra_rounds=1, tol=-1e-3)):
            with self.subTest(**kwargs), self.assertRaises(ValueError):
                recentred_search(stage, ('pose0', 0.4), **kwargs)


class ExpandedCloud(unittest.TestCase):
    def test_r2_frozen_cloud_is_an_exact_prefix(self):
        frozen = _sample_multistart_theta(64, torch.device('cpu'), 34123, 16.0, 22.0, keep_zero=False)
        wide = expanded_cloud(frozen, 192, seed=34123 + 500000, rot_deg=16.0, trans_mm=22.0)
        self.assertEqual(tuple(wide.shape), (256, 6))
        self.assertTrue(torch.equal(wide[:64], frozen))
        again = expanded_cloud(frozen, 192, seed=34123 + 500000, rot_deg=16.0, trans_mm=22.0)
        self.assertTrue(torch.equal(wide, again))
        self.assertFalse(torch.any(torch.all(wide[64:] == 0, dim=1)))  # extra rows are random, never a second zero
        self.assertLessEqual(float(wide[64:, 3:].abs().max()), 22.0)
        self.assertTrue(expanded_cloud(frozen, 0, seed=1, rot_deg=16.0, trans_mm=22.0) is frozen)


class ChunkedScreen(unittest.TestCase):
    def test_r3_chunked_screen_equals_one_batch(self):
        xA, xB = _targets()
        seeds = _pool(16, seed=11)

        def optimize(chunk, top_k):
            return _optimize_multistart_topk(_blob_pair, chunk, xA, xB, 6, top_k=top_k)
        whole_theta, whole_loss = optimize(seeds, 5)
        theta, loss = screen_chunked(optimize, seeds, top_k=5, chunk=4)
        self.assertTrue(torch.all(loss[1:] >= loss[:-1]))
        torch.testing.assert_close(loss, whole_loss, atol=2e-6, rtol=0)
        torch.testing.assert_close(theta, whole_theta, atol=2e-5, rtol=0)

    def test_r3_chunk_must_be_positive(self):
        with self.assertRaises(ValueError):
            screen_chunked(lambda c, k: (c, torch.zeros(len(c))), _pool(4), top_k=2, chunk=0)


if __name__ == '__main__':
    unittest.main()
