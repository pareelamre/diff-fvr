"""The speed check against NanoDRR: its rule, its stored results and the landmark distance. No GPU and no patient data."""
import json
from pathlib import Path
import unittest

try:
    import torch
except ModuleNotFoundError:
    torch = None

if torch is not None:
    import numpy as np
    from experiments import exp78_search, exp78_speed_check as speed

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / 'docs/evidence/2026-12-31-exp78-speed-check.json'


@unittest.skipUnless(torch, 'needs PyTorch')
class SpeedCheck(unittest.TestCase):
    def setUp(self):
        self.cases = json.loads((ROOT / speed.STARTS).read_text(encoding='utf-8'))['cases']

    def test_the_rule_needs_every_run(self):
        rows = [dict(id=c['id'], dataset=c['dataset'], arm=arm, size=size, search_s=1. if arm == 'fourier' else 1.3, setup_s=1., error_mm=1.)
                for c in self.cases for arm in exp78_search.ARMS for size in speed.SIZES]
        self.assertTrue(speed.judge(rows, self.cases)['keeps_the_claim'])
        for r in rows:
            if r['dataset'] == 'femur' and r['size'] == 'short' and r['arm'] == 'nanodrr':
                r['search_s'] = 1.2
        self.assertFalse(speed.judge(rows, self.cases)['keeps_the_claim'])
        with self.assertRaises(ValueError):
            speed.judge(rows[1:], self.cases)

    def test_the_stored_result_follows_from_the_stored_runs(self):
        stored = json.loads(EVIDENCE.read_text(encoding='utf-8'))
        self.assertEqual(json.loads(json.dumps(speed.judge(stored['rows'], self.cases))), stored['result'])
        self.assertFalse(stored['result']['keeps_the_claim'])
        for r in stored['rows']:  # the time of a search is the median of its three runs
            self.assertEqual(sorted(t['total'] for t in r['times'])[1], r['search_s'], r['id'])

    def test_the_error_is_a_landmark_distance(self):
        points = np.random.default_rng(0).normal(size=(14, 3)) * 80
        reference = np.eye(4)
        reference[:3, 3] = 5, -700, 9
        moved = reference.copy()
        moved[:3, 3] += 3, 0, 4
        self.assertAlmostEqual(exp78_search.mtre(moved, reference, points), 5, places=6)
        self.assertEqual(exp78_search.mtre(reference, reference, points), 0)


if __name__ == '__main__':
    unittest.main()
