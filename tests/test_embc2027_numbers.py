"""Macro generation for the EMBC 2027 vessel cohort counts only what the result files say."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from experiments import make_embc2027_numbers as numbers


def _write_case(root, subject, method, finals, search_s, wall_s, status='ok'):
    rows = [dict(tier=t, status='ok', final_mtre_mm=v) for t, v in zip(('bounded', 'bounded', 'wide', 'wide'), finals)]
    folder = root / subject / method
    folder.mkdir(parents=True)
    (folder / 'result.json').write_text(json.dumps(dict(methods={method: dict(rows=rows, median_registration_s=search_s)})))
    (root / subject / f'{method}.resources.json').write_text(json.dumps(
        dict(status=status, returncode=0, worker_wall_s=wall_s, gpu_identity=dict(name='Tesla T4'))))


class EmbcNumbersTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.run_root = self.tmp / 'lj-results'
        self.run_root.mkdir()
        (self.run_root / 'manifest.json').write_text(json.dumps(dict(schema='DFVR-LJ-REPAIRED-COHORT-1')))
        for subject in ('subject01', 'subject02'):
            _write_case(self.run_root, subject, 'DiffDRR-C64-FP32', [0.5, 0.6, 1.5, 9.0], 600., 3000.)
            _write_case(self.run_root, subject, 'PoU-FVR+DiffDRR-K4-FP32', [0.7, 0.8, 12.0, 9.0], 60., 600.)
            _write_case(self.run_root, subject, 'Random-DiffDRR-K4-FP32', [3.0, 8.0, 20.0, 30.0], 20., 300.)
        (self.tmp / 'paper').mkdir()
        (self.tmp / 'docs/evidence').mkdir(parents=True)
        patcher = mock.patch.multiple(numbers, PAPER=self.tmp / 'paper', ROOT=self.tmp)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_incomplete_cohort_is_refused_without_flag(self):
        with self.assertRaises(SystemExit):
            numbers.write_ljubljana([self.run_root], allow_partial=False)
        self.assertFalse((self.tmp / 'paper/ljubljana_numbers.tex').exists())

    def test_partial_cohort_counts_and_labels(self):
        numbers.write_ljubljana([self.run_root], allow_partial=True)
        tex = (self.tmp / 'paper/ljubljana_numbers.tex').read_text()
        self.assertIn('INTERIM', tex)
        # subject02 is the only evaluation subject: full 3/4 (2 bounded, 1 wide), hybrid 2/4, raw 0/4.
        self.assertIn('full search reached 3/4 (2/2 bounded, 1/2 wide)', tex)
        self.assertIn('hybrid 2/4 (2/2, 0/2) and raw random 0/4', tex)
        self.assertIn('complete worker time 5.0--5.0$\\times$', tex)
        self.assertIn('Development subject01 scored 3/4, 2/4 and 0/4.', tex)
        evidence = json.loads((self.tmp / 'docs/evidence/2026-12-02-ljubljana-repaired.json').read_text())
        self.assertFalse(evidence['complete'])
        self.assertEqual(evidence['evaluation_subjects'], ['subject02'])

    def test_failed_worker_is_not_counted(self):
        (self.run_root / 'subject02/PoU-FVR+DiffDRR-K4-FP32.resources.json').write_text(json.dumps(
            dict(status='invalid', returncode=1, worker_wall_s=1.0)))
        _, cases, _, missing = numbers.load_ljubljana([self.run_root])
        self.assertNotIn('subject02', cases['hybrid'])
        self.assertIn(('subject02', 'hybrid'), missing)


if __name__ == '__main__':
    unittest.main()
