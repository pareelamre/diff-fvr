"""Behavior lock for the exp77 payload builder. Builds from the repository tree; reads no CT or image; starts nothing."""
import json
from pathlib import Path
import tempfile
import unittest


class Launch(unittest.TestCase):  # R3
    def test_private_job_without_registration(self):
        from experiments import exp64_nine_patients as exp64
        from experiments.exp77_training_time import PLAN, STEPS
        from experiments.remote_exp77 import BODY, CPU_TESTS, build
        from tests.test_remote_exp64 import payload
        with tempfile.TemporaryDirectory() as tmp:
            build(Path(tmp) / 'out', user='someone', slug='dfvr-exp77', allow_dirty=True)
            _, meta = payload((Path(tmp) / 'out' / 'dfvr-exp77.py').read_text())
            self.assertTrue(json.loads((Path(tmp) / 'out' / 'kernel-metadata.json').read_text())['is_private'])
        self.assertEqual((meta['steps'], meta['results']), (STEPS, 'exp77'))
        self.assertEqual([tuple(p) for p in meta['patients']], list(exp64.PATIENTS))
        self.assertEqual(len(meta['smoke']), 1)
        for name in (PLAN, 'experiments/exp77_training_time.py', *(f'tests/{t}' for t in CPU_TESTS)):
            self.assertIn(name, meta['files'])
        self.assertFalse([n for n in meta['files'] if n.endswith(('.pt', '.pth', '.nii.gz', '.dcm', '.ckpt', '.zip'))])
        self.assertEqual(BODY.count("'experiments.exp77_training_time', 'train'"), 1)
        self.assertNotIn("'register',", BODY)


if __name__ == '__main__':
    unittest.main()
