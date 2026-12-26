"""Behavior locks for the exp68 payload builder. Builds from the repository tree; reads no CT or image; starts nothing."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from tests.test_remote_exp64 import payload


class Payload(unittest.TestCase):
    def build(self, tmp, **changes):
        from experiments.remote_exp68 import build
        args = dict(user='someone', slug='dfvr-exp68', attempt=1, session_limit_s=43200, allow_dirty=True)
        args.update(changes)
        return build(Path(tmp) / 'out', **args)

    def test_private_payload_holds_the_nine_patients_the_plan_and_the_reference(self):
        from experiments.exp64_nine_patients import PATIENTS
        from experiments.exp68_pose_only_control import PLAN, REFERENCE, SMOKE
        from experiments.remote_exp68 import CPU_TESTS
        with tempfile.TemporaryDirectory() as tmp:
            receipt = self.build(tmp)
            code = (Path(tmp) / 'out' / 'dfvr-exp68.py').read_text()
            metadata = json.loads((Path(tmp) / 'out' / 'kernel-metadata.json').read_text())
        source, meta = payload(code)
        self.assertEqual(hashlib.sha256(source).hexdigest(), meta['archive_sha256'])
        self.assertEqual(receipt['kernel_sha256'], hashlib.sha256(code.encode()).hexdigest())
        self.assertEqual((meta['steps'], meta['results'], meta['kernel']), (2000, 'exp68', 'all'))
        self.assertEqual([tuple(p) for p in meta['patients']], list(PATIENTS))
        self.assertEqual([tuple(p) for p in meta['smoke']], list(SMOKE))
        self.assertEqual(meta['cpu_tests'], list(CPU_TESTS))
        for name in (PLAN, REFERENCE, 'experiments/exp68_pose_only_control.py', 'experiments/remote_exp64.py', *(f'tests/{t}' for t in CPU_TESTS)):
            self.assertIn(name, meta['files'])
        self.assertFalse([n for n in meta['files'] if n.endswith(('.pt', '.pth', '.nii.gz', '.dcm', '.ckpt', '.zip'))])
        self.assertEqual((metadata['id'], metadata['is_private'], metadata['machine_shape']), ('someone/dfvr-exp68', True, 'NvidiaTeslaT4'))

    def test_body_runs_the_exp68_driver_only(self):
        from experiments import remote_exp64, remote_exp68
        self.assertEqual(remote_exp68.BODY.count("'experiments.exp68_pose_only_control', "), 2)  # train and register
        self.assertNotIn("'experiments.exp64_nine_patients', ", remote_exp68.BODY)
        self.assertEqual(remote_exp64.BODY.count("'experiments.exp64_nine_patients', "), 2)
        self.assertIn('smoke run failed or did not fit; full run not started', remote_exp68.BODY)

    def test_reserve_covers_the_slowest_patient(self):
        from experiments.remote_exp68 import NEW_PATIENT_RESERVE_S
        # exp65: a whole PoU-FVR training job took at most 1152 s; femur subject02 registered one network in 955 s, plus setup
        self.assertGreaterEqual(NEW_PATIENT_RESERVE_S, 1.25 * (1152 + 955 + 120))

    def test_rejects_out_of_plan_settings(self):
        for changes in (dict(slug='Bad Slug'), dict(session_limit_s=50000), dict(session_limit_s=2000)):
            with self.subTest(changes), tempfile.TemporaryDirectory() as tmp, self.assertRaises(ValueError):
                self.build(tmp, **changes)


if __name__ == '__main__':
    unittest.main()
