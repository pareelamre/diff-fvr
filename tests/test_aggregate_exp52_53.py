"""Behavior lock for the exp52/exp53 aggregator.

covers: R5
"""
from pathlib import Path
import unittest

from experiments.aggregate_exp52_53 import pair_vessel_reference, sign_test_p, summarize_a, training_seconds
from experiments.exp52_refinement_budget import sanitize

ROOT = Path(__file__).resolve().parents[1]


def _row(method, mtre, time_s, init=5.0, case='ljubljana_subject01', tier='bounded', idx=1):
    return dict(case_id=case, dataset='ljubljana', subject='subject01', tier=tier, init_idx=idx, init_mtre_mm=init,
                method=method, final_mtre_mm=mtre, reg_time_s=time_s, spatial_candidate_steps=80)


class Aggregation(unittest.TestCase):
    def test_r5_sign_test_is_exact_and_symmetric(self):
        self.assertAlmostEqual(sign_test_p(0, 0), 1.0)
        self.assertAlmostEqual(sign_test_p(5, 0), 2 / 32)
        self.assertAlmostEqual(sign_test_p(1, 4), sign_test_p(4, 1))

    def test_r5_vessel_pairing_derives_speed_and_rejects_mismatched_starts(self):
        frozen = {('subject01', 'bounded', 1): {
            'DiffDRR-C64-FP32': dict(init_mtre_mm=5.0, final_mtre_mm=0.4, reg_time_s=600.0),
            'PoU-FVR+DiffDRR-K4-FP32': dict(init_mtre_mm=5.0, final_mtre_mm=0.5, reg_time_s=30.0)}}
        rows = [_row('hybrid-K4-P20', 0.5, 40.0), _row('hybrid-K8-SH80', 0.45, 80.0)]
        paired = pair_vessel_reference(rows, frozen, 3200)
        by_method = {r['method']: r for r in paired}
        self.assertEqual(by_method['spatial-C64']['final_mtre_mm'], 0.4)
        self.assertIsNone(by_method['spatial-C64']['reg_time_s'])
        self.assertAlmostEqual(by_method['hybrid-K4-P20']['derived_speedup'], 20.0)
        self.assertAlmostEqual(by_method['hybrid-K8-SH80']['derived_speedup'], 10.0)
        summary = {e['method']: e for e in summarize_a(paired)}
        self.assertEqual(summary['hybrid-K8-SH80']['vs_spatial-C64']['n'], 1)
        with self.assertRaises(ValueError):
            pair_vessel_reference([_row('hybrid-K4-P20', 0.5, 40.0, init=6.0)], frozen, 3200)

    def test_r5_paired_gains_and_losses(self):
        rows = []
        for idx, (c64, arm) in enumerate([(1.0, 3.0), (3.0, 1.0), (3.0, 1.5), (1.0, 1.0)]):
            rows += [_row('spatial-C64', c64, 10.0, case='femur_a', idx=idx), _row('hybrid-K4-P20', arm, 2.0, case='femur_a', idx=idx)]
        entry = {e['method']: e for e in summarize_a(rows)}['hybrid-K4-P20']
        self.assertEqual((entry['vs_spatial-C64']['gained'], entry['vs_spatial-C64']['lost']), (2, 1))
        self.assertEqual(entry['median_speedup_vs_c64'], 5.0)
        self.assertEqual(entry['success'], 3)

    def test_r5_nonfinite_values_are_flagged_not_lost(self):
        row = sanitize(dict(final_mtre_mm=float('nan'), pool=[1.0, float('inf')], ok=2.0, nested=dict(x=float('-inf'))))
        self.assertIsNone(row['final_mtre_mm'])
        self.assertEqual(row['pool'], [1.0, None])
        self.assertEqual(row['ok'], 2.0)
        self.assertEqual(row['nonfinite'], ['final_mtre_mm', 'pool[1]', 'nested.x'])
        self.assertNotIn('nonfinite', sanitize(dict(a=1.0)))

    def test_r5_training_seconds_from_review(self):
        table = training_seconds(ROOT / 'docs/reviews/2026-12-05-fourier-500-results.md')
        self.assertEqual(len(table), 6)
        self.assertAlmostEqual(table[('deepfluoro', 'native')], 511.86)
        self.assertAlmostEqual(table[('deepfluoro', 'fourier-R1')], 292.89)
        self.assertAlmostEqual(table[('deepfluoro', 'fourier-R2')], 292.38)


if __name__ == '__main__':
    unittest.main()
