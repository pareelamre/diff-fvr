"""Behavior locks for the femur subject04 repeat's analysis. The archived runs stand in for the repeat; no CT, image or GPU."""
import argparse
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from experiments import exp64_nine_patients as exp64, exp67_capture_studies as exp67, exp68_pose_only_control as exp68, exp71_femur04_repeat as m

COLAB_B = m.RUNS / 'nine-patients-2000/colab-b/exp65-results.zip'


def one_patient(source, out, keep):
    """A results archive like the repeat's: only the entries of `source` that belong to this patient."""
    with zipfile.ZipFile(source) as z, zipfile.ZipFile(out, 'w') as new:
        for name in z.namelist():
            if keep(name):
                new.writestr(name, z.read(name))
    return out


class Summaries(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        keep = lambda name: 'full/femur-subject04/' in name
        cls.args = argparse.Namespace(short=one_patient(m.EXP64[2], root / 'short.zip', keep), long=one_patient(COLAB_B, root / 'long.zip', keep),
                                      pose=one_patient(m.EXP68[0], root / 'pose.zip', keep),
                                      views=one_patient(m.ROOT / 'outputs/exp67-20261219/views/exp67-results.zip', root / 'views.zip',
                                                        lambda name: name == 'launch-status.json' or name.startswith('full/views/femur_subject04')))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def run_aggregate(self, name, **changes):
        out = Path(self.tmp.name) / name
        m.aggregate(argparse.Namespace(**{**vars(self.args), **changes}, out=out))
        return out

    def test_the_archived_runs_give_back_every_published_summary(self):
        from experiments.validation_protocol import registration_recipe
        with patch('experiments.validation_protocol.registration_recipe', lambda dataset, mode, subject: registration_recipe(dataset, mode, 'subject01')), \
                patch.object(m, 'ROSTER', exp67.ROSTER):  # the archived runs linearized every patient's X-rays
            out = self.run_aggregate('same')
        for name, folder, extra in (('exp64', 'nine-patients', {'with_subject01'}), ('exp65', 'nine-patients-2000', set()),
                                    ('exp68', 'nine-patients-2000-pose-only', {'results_sha256', 'repeated_and_not_counted'})):
            published = exp68.read_json(m.RUNS / folder / 'final/summary.json')
            self.assertEqual(exp68.read_json(out / name / 'summary.json'), {k: v for k, v in published.items() if k not in extra}, name)
        views, published = exp68.read_json(out / 'exp67-summary.json'), exp68.read_json(m.VIEWS)
        self.assertEqual({k: v for k, v in views.items() if k != 'repeat_roster_sha256'}, published)
        patient = exp68.read_json(out / 'patient.json')['networks']
        self.assertEqual({k: set(v) for k, v in patient.items()}, {'500': {'native', 'fourier'}, '2000': {'native', 'fourier', 'pose'}})
        self.assertEqual({v['new']['views'] for budget in patient.values() for v in budget.values()}, {9})

    def test_a_run_with_the_wrong_conversion_is_refused(self):
        with self.assertRaisesRegex(ValueError, 'another recipe'):
            self.run_aggregate('wrong')

    def test_training_on_other_samples_is_refused(self):
        with self.assertRaisesRegex(ValueError, 'differs from the archived training'):
            m.side_by_side(exp68.patient_folders(m.EXP64), {m.PATIENT: Changed(exp68.patient_folders([self.args.short])[m.PATIENT])}, 500, exp64.INITIALIZERS)

    def test_the_archive_must_hold_this_patient_only(self):
        with self.assertRaises(ValueError):
            m.merge(exp68.ARCHIVES, COLAB_B)

    def test_another_patients_change_is_refused(self):
        table = exp68.read_json(m.RUNS / 'nine-patients/final/summary.json')['per_patient']
        own, other = copy.deepcopy(table), copy.deepcopy(table)
        next(p for p in own if m.is_patient(p))['native/xvr-pyramid'] = 9
        m.same_but_patient(table, own)
        next(p for p in other if not m.is_patient(p))['native/xvr-pyramid'] += 1
        for wrong in (other, table[:-1]):
            with self.assertRaises(ValueError):
                m.same_but_patient(table, wrong)


class Changed:
    """A patient folder whose training summary names other samples."""
    def __init__(self, folder):
        self.folder = folder

    def __truediv__(self, name):
        return Changed(self.folder / name)

    def read_text(self, encoding):
        text = self.folder.read_text(encoding=encoding)
        value = json.loads(text)
        return json.dumps(dict(value, pose_contrast_sha256='other')) if 'pose_contrast_sha256' in value else text


class TwoView(unittest.TestCase):
    def setUp(self):
        self.published = exp68.read_json(m.VIEWS)
        self.rows = [copy.deepcopy(r) for r in self.published['rows'] if r['study'] == 'views' and m.is_patient(r)]

    def replace(self, rows):
        with patch.object(m, 'ROSTER', exp67.ROSTER):
            return m.replace_starts(self.published, rows)

    def test_only_this_patients_counts_move(self):
        for r in self.rows:
            r['arms'][exp67.HYBRID].update(mtre_mm=1.0, success=True)
        out = self.replace(self.rows[::-1])
        count = lambda s, dataset, arm: s['summary']['views'][dataset]['all']['arms'][arm]['success']
        self.assertEqual(count(out, 'femur', exp67.HYBRID) - count(self.published, 'femur', exp67.HYBRID), 18)
        self.assertEqual(count(out, 'femur', exp67.SPATIAL), count(self.published, 'femur', exp67.SPATIAL))
        self.assertEqual(out['summary']['views']['deepfluoro'], self.published['summary']['views']['deepfluoro'])
        self.assertEqual({k: v for k, v in out['summary'].items() if k != 'views'}, {k: v for k, v in self.published['summary'].items() if k != 'views'})
        self.assertEqual([r for r in out['rows'] if not m.is_patient(r)], [r for r in self.published['rows'] if not m.is_patient(r)])

    def test_missing_repeated_or_foreign_starts_are_refused(self):
        foreign = next(r for r in self.published['rows'] if r['study'] == 'views' and not m.is_patient(r))
        for rows in (self.rows[:-1], self.rows + self.rows[:1], self.rows + [foreign]):
            with self.assertRaises(ValueError):
                self.replace(rows)

    def test_the_roster_keeps_the_pairs_and_needs_new_networks(self):
        old = json.loads((m.ROOT / exp67.ROSTER).read_text(encoding='utf-8'))
        new = dict(old, cases=copy.deepcopy([c for c in old['cases'] if m.is_patient(c)]))
        self.assertEqual(len(new['cases']), 9)
        with self.assertRaisesRegex(ValueError, 'newly trained'):
            m.check_roster(new, old)
        for c in new['cases']:
            for name, start in c['starts'].items():
                start['checkpoint_sha256'] = 'new ' + name
        self.assertIs(m.check_roster(new, old), new)
        new['cases'][0]['seed'] += 1
        with self.assertRaisesRegex(ValueError, 'pairs differ'):
            m.check_roster(new, old)

    def test_the_frozen_roster(self):
        old, new = (json.loads((m.ROOT / name).read_text(encoding='utf-8')) for name in (exp67.ROSTER, m.ROSTER))
        m.check_roster(new, old)
        self.assertEqual([sorted(c['starts']) for c in new['cases']], [['fourier', 'native']] * 9)

    def test_another_roster_changes_the_cases_and_the_protocol(self):
        usual = exp67.study_protocol('views')[1]
        old = json.loads((m.ROOT / exp67.ROSTER).read_text(encoding='utf-8'))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'roster.json'
            path.write_text(json.dumps(dict(old, cases=old['cases'][:2])), encoding='utf-8')
            with exp67.use_roster(str(path)):
                self.assertEqual(len(exp67.study_cases('views')), 2)
                self.assertNotEqual(exp67.study_protocol('views')[1], usual)
        self.assertEqual((len(exp67.study_cases('views')), exp67.study_protocol('views')[1]), (91, usual))


if __name__ == '__main__':
    unittest.main()
