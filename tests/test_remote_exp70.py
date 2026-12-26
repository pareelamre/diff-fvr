"""Behavior lock for the exp70 payload builder. Builds from the repository tree; reads no CT or image; starts nothing."""
import json
from pathlib import Path
import tempfile
import unittest


class Launch(unittest.TestCase):  # R5
    def test_private_payload(self):
        from experiments.exp70_training_images import PATIENTS, PLAN, SMOKE
        from experiments.remote_exp70 import BODY, CPU_TESTS, build
        from tests.test_remote_exp64 import payload
        with tempfile.TemporaryDirectory() as tmp:
            build(Path(tmp) / 'out', user='someone', slug='dfvr-exp70', allow_dirty=True)
            _, meta = payload((Path(tmp) / 'out' / 'dfvr-exp70.py').read_text())
            metadata = json.loads((Path(tmp) / 'out' / 'kernel-metadata.json').read_text())
        self.assertEqual((meta['steps'], meta['results']), (2000, 'exp70'))
        self.assertEqual([tuple(p) for p in meta['patients']], list(PATIENTS))
        self.assertEqual([tuple(p) for p in meta['smoke']], list(SMOKE))
        self.assertIn('nanodrr==0.1.7', meta['pip_nodeps'])
        for name in (PLAN, 'experiments/training_inputs.py', 'experiments/exp70_training_images.py', *(f'tests/{t}' for t in CPU_TESTS)):
            self.assertIn(name, meta['files'])
        self.assertFalse([n for n in meta['files'] if n.endswith(('.pt', '.pth', '.nii.gz', '.dcm', '.ckpt', '.zip'))])
        self.assertTrue(metadata['is_private'])
        self.assertEqual(BODY.count("'experiments.exp70_training_images', "), 2)
        self.assertNotIn("'experiments.exp64_nine_patients', ", BODY)


if __name__ == '__main__':
    unittest.main()
