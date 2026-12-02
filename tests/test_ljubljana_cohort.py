"""Frozen-roster contract for the repaired Ljubljana vessel adapter (exp37).

covers: R1, R2 (see .aqg/code-construction/embc2027-artifacts.md)
"""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path


def _freeze(**overrides):
    body = dict(
        schema='DFVR-LJ-REPAIRED-COHORT-1',
        subjects=[f'subject{i:02d}' for i in range(1, 11)],
        roles={'subject01': 'adapter_development',
               **{f'subject{i:02d}': 'cohort_evaluation' for i in range(2, 11)}},
        settings=dict(scale=10, micro_batch=4, grid_blocks=[4, 4, 4], block_res=64,
                      methods=['DiffDRR-C64-FP32', 'PoU-FVR+DiffDRR-K4-FP32', 'Random-DiffDRR-K4-FP32']),
    )
    body.update(overrides)
    return body


class LjubljanaCohortFreezeTests(unittest.TestCase):
    def setUp(self):
        from experiments import exp37_ljubljana_vessels as exp37
        self.exp37 = exp37
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def write(self, body):
        path = Path(self.tmp.name) / 'freeze.json'
        path.write_text(json.dumps(body, indent=2))
        return path, hashlib.sha256(path.read_bytes()).hexdigest()

    def settings(self, **overrides):
        s = dict(scale=10, micro_batch=4, grid_blocks=[4, 4, 4], block_res=64,
                 methods=['DiffDRR-C64-FP32', 'PoU-FVR+DiffDRR-K4-FP32', 'Random-DiffDRR-K4-FP32'])
        s.update(overrides)
        return s

    def test_valid_freeze_admits_roster_subjects(self):
        path, digest = self.write(_freeze())
        freeze = self.exp37.load_cohort_freeze(path, digest)
        self.exp37.validate_cohort_request(freeze, ['subject02', 'subject10'], self.settings())

    def test_tampered_freeze_is_rejected(self):  # S1.1
        path, digest = self.write(_freeze())
        with self.assertRaises(ValueError):
            self.exp37.load_cohort_freeze(path, '0' * 64)
        path.write_text(path.read_text().replace('"micro_batch": 4', '"micro_batch": 2'))
        with self.assertRaises(ValueError):
            self.exp37.load_cohort_freeze(path, digest)

    def test_subject_outside_roster_is_rejected(self):  # S1.2
        path, digest = self.write(_freeze())
        freeze = self.exp37.load_cohort_freeze(path, digest)
        with self.assertRaises(ValueError):
            self.exp37.validate_cohort_request(freeze, ['subject11'], self.settings())

    def test_setting_drift_is_rejected(self):
        path, digest = self.write(_freeze())
        freeze = self.exp37.load_cohort_freeze(path, digest)
        for drift in (dict(micro_batch=1), dict(scale=8), dict(block_res=32), dict(grid_blocks=[2, 2, 2]),
                      dict(methods=['DiffDRR-C64-FP32', 'Unfrozen-Arm']), dict(methods=[])):
            with self.assertRaises(ValueError, msg=str(drift)):
                self.exp37.validate_cohort_request(freeze, ['subject02'], self.settings(**drift))

    def test_single_method_worker_is_admitted(self):
        # Regression: the controller launches one isolated worker per frozen method.
        path, digest = self.write(_freeze())
        freeze = self.exp37.load_cohort_freeze(path, digest)
        for method in freeze['settings']['methods']:
            self.exp37.validate_cohort_request(freeze, ['subject03'], self.settings(methods=[method]))

    def test_wrong_schema_is_rejected(self):
        path, digest = self.write(_freeze(schema='DFVR-SOMETHING-ELSE'))
        with self.assertRaises(ValueError):
            self.exp37.load_cohort_freeze(path, digest)

    def test_without_freeze_only_development_subject_is_allowed(self):  # S2.1
        self.exp37.validate_cohort_request(None, ['subject01'], self.settings(micro_batch=1))
        with self.assertRaises(ValueError):
            self.exp37.validate_cohort_request(None, ['subject02'], self.settings(micro_batch=1))


if __name__ == '__main__':
    unittest.main()
