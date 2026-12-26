"""Behavior locks for the femur subject04 repeat. Builds from the repository tree; reads no CT or image; starts nothing."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from tests.test_remote_exp64 import payload

ROSTER67 = json.loads((Path(__file__).resolve().parents[1] / 'docs/plans/2026-12-19-exp67-roster.json').read_text(encoding='utf-8'))


class Payload(unittest.TestCase):
    def test_each_job_repeats_one_patient_with_the_recorded_driver_and_the_fix(self):
        from experiments import remote_exp71
        expected = {'short': (500, 'exp64', 'exp64_nine_patients', [['femur', 'subject04']]), 'long': (2000, 'exp65', 'exp64_nine_patients', [['femur', 'subject04']]),
                    'pose': (2000, 'exp68', 'exp68_pose_only_control', [['femur', 'subject02']])}
        self.assertEqual(set(remote_exp71.JOBS), set(expected))
        for job, (steps, results, driver, smoke) in expected.items():
            with self.subTest(job), tempfile.TemporaryDirectory() as tmp:
                remote_exp71.build(Path(tmp) / 'out', 'someone', job, allow_dirty=True)
                code = (Path(tmp) / 'out' / f'dfvr-exp71-{job}.py').read_text()
                metadata = json.loads((Path(tmp) / 'out' / 'kernel-metadata.json').read_text())
                _, meta = payload(code)
                self.assertEqual((meta['steps'], meta['results'], meta['patients'], meta['smoke']), (steps, results, [['femur', 'subject04']], smoke))
                self.assertEqual(code.count(f"'experiments.{driver}', "), 2)  # train and register
                self.assertIn(remote_exp71.PLAN, meta['files'])
                self.assertIn('test_exp64_nine_patients.py', meta['cpu_tests'])  # holds the regression tests of the fix
                self.assertFalse([n for n in meta['files'] if n.endswith(('.pt', '.pth', '.nii.gz', '.dcm', '.ckpt', '.zip'))])
                self.assertTrue(metadata['is_private'])

    def test_the_two_view_job_hands_its_roster_to_the_workers(self):
        from experiments import exp67_capture_studies as exp67, remote_exp71
        with tempfile.TemporaryDirectory() as tmp, patch.object(remote_exp71, 'ROSTER', other := 'docs/plans/2026-12-07-exp64-roster.json'), \
                patch.object(exp67, 'roster', lambda: dict(cases=[c for c in ROSTER67['cases'] if (c['dataset'], c['subject']) == remote_exp71.PATIENT])):
            receipt = remote_exp71.build(Path(tmp) / 'out', 'someone', 'views', allow_dirty=True)
            code = (Path(tmp) / 'out' / 'dfvr-exp71-views.py').read_text()
        _, meta = payload(code)
        self.assertEqual((len(receipt['tasks']), receipt['roster'], len(receipt['smoke'])), (9, other, 1))
        self.assertTrue(all(study == 'views' and case.startswith('femur_subject04') for study, case in receipt['tasks']))
        self.assertTrue(other in meta['files'] and exp67.ROSTER in meta['files'])  # the CPU tests read the usual one
        self.assertIn("DFVR_EXP67_ROSTER=META['roster']", code)


if __name__ == '__main__':
    unittest.main()
