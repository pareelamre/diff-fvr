"""EMBC 2027 pipeline numbers come only from complete, paired result files.

covers: R1 (paired multi-start tallies), R2 (setup-inclusive time ratios), R3 (vessel cohort checks),
R4 (learned-initialization summary), R5 (outputs pin every input digest; macros written last).
"""
import json
import math
import tempfile
import unittest
import zipfile
from pathlib import Path

from experiments import make_embc2027_pipeline_numbers as pn

TRIALS = (('bounded', 1), ('bounded', 2), ('wide', 1), ('wide', 2))


def exp54_case(cid, dataset, finals, times, gpu='NVIDIA L4', setup=(5.0, 1.0, 0.1)):
    """finals/times: {arm: four values in TRIALS order}."""
    rows = [dict(method=arm, tier=t, init_idx=i, final_mtre_mm=f, reg_time_s=s)
            for arm in finals for (t, i), f, s in zip(TRIALS, finals[arm], times[arm])]
    return dict(schema=pn.SCHEMA54, status='complete', case=dict(id=cid, dataset=dataset, subject=cid.split('_')[1], split='x'),
                spatial_setup_s=setup[0], fourier_setup_s=setup[1], sds_setup_s=setup[2],
                gpu=dict(name=gpu), rows=rows)


GOOD = {'spatial-C64': [1.0, 1.0, 1.0, 9.0], 'hybrid-SDS-SH80': [1.0, 1.0, 1.0, 1.0]}
TIMES = {'spatial-C64': [10.0] * 4, 'hybrid-SDS-SH80': [5.0] * 4}


def write_zip(path, cases):
    with zipfile.ZipFile(path, 'w') as z:
        for c in cases:
            z.writestr(f"{c['case']['dataset']}/{c['case']['id']}/result.json", json.dumps(c))
        z.writestr('deepfluoro/ignored_other_pair/result.json',
                   json.dumps(exp54_case('deepfluoro_subject09_001-002', 'deepfluoro', GOOD, TIMES)))
    return path


def vessel_record(subjects, n=4, device='Tesla T4', eligible=True, speed=7.0):
    pairs = [dict(subject=s, n=n, success={'spatial-C64': 3, 'hybrid-SDS-SH80': 4},
                  failed={'spatial-C64': 0, 'hybrid-SDS-SH80': 0}, timing_eligible=eligible, device=device,
                  pipeline_speedup=speed) for s in subjects]
    return dict(vessel=dict(pairs=pairs, archives={'collected/a/evidence.zip': '0' * 64}))


def exp64_block(patients, n, a, b, ref_n, ref_a, ref_b):
    return dict(patients=patients, views=n,
                pipeline=dict(n=n, success_a=a, success_b=b, bootstrap_95=[0.0, 0.1],
                              time_ratio=dict(median=1.5, min=1.4, max=1.6)),
                training_ratio=dict(median=1.77, min=1.76, max=1.78),
                refinement=dict(n=ref_n, success_a=ref_a, success_b=ref_b))


def exp64_record():
    return dict(deepfluoro=exp64_block(1, 5, 3, 3, 10, 4, 4), femur=exp64_block(1, 5, 3, 4, 10, 4, 5),
                pooled=exp64_block(2, 10, 6, 7, 20, 8, 9),
                decision=dict(matched_success=True, femur_refinement_gain=False),
                per_patient=[dict(dataset='deepfluoro', subject='s0'), dict(dataset='femur', subject='s0')])


def dfviews_record(ids):
    return dict(deepfluoro_extra_views=dict(cases=[dict(id=i) for i in ids]))


class MultiStart(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.pelvis = exp54_case('deepfluoro_subject01_009-069', 'deepfluoro', GOOD, TIMES)
        self.femur = exp54_case('femur_subject01_04-19', 'femur', GOOD, TIMES)

    def load(self, cases):
        return pn.load_exp54(write_zip(self.tmp / 'r.zip', cases), ['deepfluoro_subject01_009-069'], ['subject01'])

    def test_counts_pairs_and_ratios(self):
        cohorts = pn.bone_cohorts(self.load([self.pelvis, self.femur]))
        femur = cohorts['femur']
        self.assertEqual((femur['success']['spatial-C64'], femur['success']['hybrid-SDS-SH80'], femur['n']), (3, 4, 4))
        self.assertEqual((femur['gained'], femur['lost']), (1, 0))
        self.assertEqual(femur['wide']['spatial-C64'], 1)
        self.assertAlmostEqual(femur['search_ratio']['median'], 2.0)
        # (5 + 40) / (5 + 1 + 0.1 + 20)
        self.assertAlmostEqual(femur['setup_ratio']['median'], 45 / 26.1)
        self.assertEqual(femur['gpu'], 'NVIDIA L4')

    def test_other_pelvis_pairs_are_ignored(self):
        self.assertEqual(set(self.load([self.pelvis, self.femur])), {'deepfluoro_subject01_009-069', 'femur_subject01_04-19'})

    def test_refuses_missing_case(self):
        with self.assertRaisesRegex(ValueError, 'missing'):
            self.load([self.pelvis])

    def test_refuses_incomplete_or_duplicate_trials(self):
        self.femur['rows'] = self.femur['rows'][:-1]
        with self.assertRaisesRegex(ValueError, 'trials'):
            pn.bone_cohorts(self.load([self.pelvis, self.femur]))
        self.femur['rows'].append(dict(self.femur['rows'][0]))
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            pn.bone_cohorts(self.load([self.pelvis, self.femur]))

    def test_refuses_nonfinite_values_and_incomplete_runs(self):
        bad = exp54_case('femur_subject01_04-19', 'femur', GOOD, {**TIMES, 'hybrid-SDS-SH80': [5.0, 5.0, 5.0, 0.0]})
        with self.assertRaisesRegex(ValueError, 'reg_time_s'):
            pn.bone_cohorts(self.load([self.pelvis, bad]))
        bad = exp54_case('femur_subject01_04-19', 'femur', {**GOOD, 'spatial-C64': [1.0, 1.0, None, 1.0]}, TIMES)
        with self.assertRaisesRegex(ValueError, 'final_mtre_mm'):
            pn.bone_cohorts(self.load([self.pelvis, bad]))
        bad = exp54_case('femur_subject01_04-19', 'femur', {**GOOD, 'spatial-C64': [1.0, 1.0, math.nan, 1.0]}, TIMES)
        with self.assertRaisesRegex(ValueError, 'non-finite'):
            self.load([self.pelvis, bad])
        self.femur['status'] = 'partial'
        with self.assertRaisesRegex(ValueError, 'complete'):
            self.load([self.pelvis, self.femur])

    def test_refuses_duplicate_femur_subject_and_unknown_dataset(self):
        twin = exp54_case('femur_subject01_05-20', 'femur', GOOD, TIMES)
        with self.assertRaisesRegex(ValueError, 'duplicated'):
            self.load([self.pelvis, self.femur, twin])
        self.femur['case']['dataset'] = 'spine'
        with self.assertRaisesRegex(ValueError, 'unexpected dataset'):
            self.load([self.pelvis, self.femur])

    def test_refuses_mixed_gpus_within_a_cohort(self):
        other = exp54_case('femur_subject02_06-17', 'femur', GOOD, TIMES, gpu='Tesla T4')
        cases = pn.load_exp54(write_zip(self.tmp / 'r.zip', [self.pelvis, self.femur, other]),
                              ['deepfluoro_subject01_009-069'], ['subject01', 'subject02'])
        with self.assertRaisesRegex(ValueError, 'GPU'):
            pn.bone_cohorts(cases)


class Vessels(unittest.TestCase):
    def check(self, record, subjects=('subject02', 'subject03')):
        path = Path(tempfile.mkdtemp()) / 'v.json'
        path.write_text(json.dumps(record))
        return pn.load_vessels(path, list(subjects))

    def test_counts_only_evaluation_subjects(self):
        v = self.check(vessel_record(['subject01', 'subject02', 'subject03']))
        self.assertEqual((v['success']['spatial-C64'], v['success']['hybrid-SDS-SH80'], v['n']), (6, 8, 8))
        self.assertEqual(v['device'], 'Tesla T4')
        self.assertAlmostEqual(v['pipeline_ratio']['median'], 7.0)

    def test_refuses_incomplete_or_ineligible_subjects(self):
        with self.assertRaisesRegex(ValueError, 'missing'):
            self.check(vessel_record(['subject02']))
        with self.assertRaisesRegex(ValueError, 'four'):
            self.check(vessel_record(['subject02', 'subject03'], n=3))
        with self.assertRaisesRegex(ValueError, 'timing'):
            self.check(vessel_record(['subject02', 'subject03'], eligible=False))
        mixed = vessel_record(['subject02', 'subject03'])
        mixed['vessel']['pairs'][1]['device'] = 'NVIDIA L4'
        with self.assertRaisesRegex(ValueError, 'device'):
            self.check(mixed)

    def test_refuses_duplicate_subjects_and_noninteger_or_failed_starts(self):
        twice = vessel_record(['subject02', 'subject03', 'subject03'])
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            self.check(twice)
        half = vessel_record(['subject02', 'subject03'])
        half['vessel']['pairs'][0]['success']['spatial-C64'] = 3.5
        with self.assertRaisesRegex(ValueError, 'integer'):
            self.check(half)
        crashed = vessel_record(['subject02', 'subject03'])
        crashed['vessel']['pairs'][1]['failed']['hybrid-SDS-SH80'] = 1
        with self.assertRaisesRegex(ValueError, 'did not complete'):
            self.check(crashed)

    def test_refuses_archive_entries_that_are_not_relative_paths(self):
        for key in ('/home/x/evidence.zip', 'C:/runs/evidence.zip', '../evidence.zip'):
            record = vessel_record(['subject02', 'subject03'])
            record['vessel']['archives'] = {key: '0' * 64}
            with self.assertRaisesRegex(ValueError, 'archive'):
                self.check(record)


class LearnedInit(unittest.TestCase):
    def write(self, record):
        path = Path(tempfile.mkdtemp()) / 's.json'
        path.write_text(json.dumps(record))
        return path

    def test_reads_native_and_fourier_counts(self):
        x = pn.load_exp64(self.write(exp64_record()))
        self.assertEqual((x['pooled']['native'], x['pooled']['fourier'], x['pooled']['n']), (6, 7, 10))
        self.assertTrue(x['matched_success'])

    def test_refuses_patient_count_mismatch_and_missing_decision(self):
        record = exp64_record()
        record['per_patient'].pop()
        with self.assertRaisesRegex(ValueError, 'patients'):
            pn.load_exp64(self.write(record))
        record = exp64_record()
        record['per_patient'][1]['dataset'] = 'deepfluoro'
        with self.assertRaisesRegex(ValueError, 'repeat'):
            pn.load_exp64(self.write(record))
        record = exp64_record()
        del record['decision']
        with self.assertRaisesRegex(ValueError, 'decision'):
            pn.load_exp64(self.write(record))

    def test_refuses_nonfinite_out_of_range_or_inconsistent_values(self):
        path = self.write(exp64_record())
        path.write_text(path.read_text().replace('"bootstrap_95": [0.0, 0.1]', '"bootstrap_95": [NaN, 0.1]', 1))
        with self.assertRaisesRegex(ValueError, 'non-finite'):
            pn.load_exp64(path)
        record = exp64_record()
        record['femur']['pipeline']['success_b'] = 6
        with self.assertRaisesRegex(ValueError, 'success_b'):
            pn.load_exp64(self.write(record))
        record = exp64_record()
        record['pooled']['pipeline']['success_b'] = 8
        with self.assertRaisesRegex(ValueError, 'pooled'):
            pn.load_exp64(self.write(record))
        record = exp64_record()
        record['pooled']['training_ratio']['median'] = 2.0
        with self.assertRaisesRegex(ValueError, 'training_ratio'):
            pn.load_exp64(self.write(record))


class Outputs(unittest.TestCase):
    def setUp(self):
        self.tmp = tmp = Path(tempfile.mkdtemp())
        cases = [exp54_case('deepfluoro_subject01_009-069', 'deepfluoro', GOOD, TIMES),
                 exp54_case('femur_subject01_04-19', 'femur', GOOD, TIMES)]
        self.inputs = dict(exp54=write_zip(tmp / 'r.zip', cases), vessels=tmp / 'v.json', exp64=tmp / 's.json',
                           dfviews=tmp / 'dfviews.json')
        self.inputs['vessels'].write_text(json.dumps(vessel_record(['subject02'])))
        self.inputs['exp64'].write_text(json.dumps(exp64_record()))
        self.inputs['dfviews'].write_text(json.dumps(dfviews_record(['deepfluoro_subject01_009-069'])))
        self.out = tmp / 'paper'

    def run_all(self, figure=False):
        return pn.write_all(self.inputs, self.out, self.tmp / 'evidence.json', femur_subjects=['subject01'],
                            vessel_subjects=['subject02'], figure=figure)

    def test_macros_and_evidence_pin_every_input(self):
        self.run_all()
        tex = (self.out / 'pipeline_numbers.tex').read_text()
        self.assertIn(r'\newcommand{\FemurC}{3/4}', tex)
        self.assertIn(r'\newcommand{\FemurH}{4/4}', tex)
        self.assertIn(r'\newcommand{\VesselH}{4/4}', tex)
        self.assertIn(r'\newcommand{\XvrPooled}{6/10 versus 7/10}', tex)
        self.assertNotIn('\r', tex)
        evidence = json.loads((self.tmp / 'evidence.json').read_text())
        self.assertEqual(evidence['pelvis_cases'], ['deepfluoro_subject01_009-069'])
        self.assertEqual(set(evidence['inputs']), set(self.inputs))
        for key, path in self.inputs.items():
            self.assertEqual(evidence['inputs'][key], dict(file=path.name, sha256=pn.sha256(path)))

    def test_figure_is_written_before_the_macros(self):
        self.run_all(figure=True)
        pdf = self.out / 'figures' / 'fig2_pipeline.pdf'
        self.assertTrue(pdf.read_bytes().startswith(b'%PDF'))
        (self.out / 'pipeline_numbers.tex').unlink()
        original = pn.make_figure
        pn.make_figure = lambda *a: (_ for _ in ()).throw(RuntimeError('no figure'))
        try:
            with self.assertRaises(RuntimeError):
                self.run_all(figure=True)
        finally:
            pn.make_figure = original
        self.assertFalse((self.out / 'pipeline_numbers.tex').exists())


if __name__ == '__main__':
    unittest.main()
