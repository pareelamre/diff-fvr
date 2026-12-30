"""EMBC 2027 pipeline numbers come only from complete, paired result files.

covers: R1 (bone numbers from exp66 rows, checked against its summary), R2 (one GPU for bone times),
R3 (start-level agreement with exp54), R4 (500- and 2000-update learned initialization on one cohort),
R5 (outputs pin every input digest; macros written last). Also: exp54 loader and vessel cohort checks.
"""
import json
import math
import re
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


ARMS66 = ('spatial-C64', 'hybrid-SDS-SH80', 'spatial-SDS-SH80')
GOOD66 = {**GOOD, 'spatial-SDS-SH80': [1.0, 1.0, 9.0, 1.0]}
SOURCE = 'a' * 64
CASES66 = (('deepfluoro_subject01_009-069', 'deepfluoro'), ('femur_subject01_04-19', 'femur'))


EXTRA66 = ('deepfluoro_subject02_089-097', 'deepfluoro')  # a full run outside the cohort


def exp66_arm(cid, dataset, arm, finals, source=SOURCE, uuid='GPU-1'):
    rows = [dict(arm=arm, case_id=cid, tier=t, init_idx=i, final_mtre_mm=f, status='complete')
            for (t, i), f in zip(TRIALS, finals)]
    return dict(schema=pn.SCHEMA66, case=dict(id=cid, dataset=dataset, subject=cid.split('_')[1]), arm=arm, smoke=False,
                status='complete', source_archive_sha256=source, gpu_name='Tesla T4', gpu_uuid=uuid, rows=rows)


def write_zip66(path, finals=None, skip=(), source=SOURCE, uuid='GPU-1', extra=False):
    """One pelvis and one femur case, every arm unless (case, arm) is in skip; plus files the loader must ignore."""
    with zipfile.ZipFile(path, 'w') as z:
        for cid, dataset in CASES66 + ((EXTRA66,) if extra else ()):
            for arm in ARMS66:
                if (cid, arm) not in skip:
                    f = (finals or {}).get(cid, GOOD66)[arm]
                    z.writestr(f'full/{cid}/{arm}/result.json', json.dumps(exp66_arm(cid, dataset, arm, f, source, uuid)))
            z.writestr(f'full/{cid}/complete.json', '{}')
        z.writestr('smoke/femur_subject01_04-19/spatial-C64/result.json', '{"smoke": true}')
        z.writestr('launch-status.json', '{}')
    return path


def exp66_cohort(cases, uuid='GPU-1', timed=None):
    """Counts of GOOD66 over `cases` cases."""
    def sp(m):
        return dict(median=m, min=m - 0.1, max=m + 0.1, values=[m] * cases)
    return dict(n_cases=cases, n_starts=4 * cases, n_timed_cases=cases if timed is None else timed, gpu='Tesla T4',
                gpu_uuid=uuid, success={'spatial-C64': 3 * cases, 'hybrid-SDS-SH80': 4 * cases, 'spatial-SDS-SH80': 3 * cases},
                wide_success={'spatial-C64': cases, 'hybrid-SDS-SH80': 2 * cases, 'spatial-SDS-SH80': cases},
                paired=dict(hybrid_vs_spatial=dict(gained=cases, lost=0), control_vs_spatial=dict(gained=cases, lost=cases),
                            hybrid_vs_control=dict(gained=cases, lost=0)),
                speedup=dict(hybrid_vs_spatial=sp(3.0), control_vs_spatial=sp(1.1), renderer=sp(2.7),
                             renderer_search_warm=sp(6.0)))


def exp66_summary():
    per_case = [dict(id=c, speedup=dict(hybrid_vs_spatial=3.0, control_vs_spatial=1.1, renderer=2.7, renderer_search_warm=6.0))
                for c, _ in CASES66]
    return dict(schema=pn.SCHEMA66 + '-SUMMARY', source_archive_sha256=SOURCE, cases=[c for c, _ in CASES66], excluded={},
                per_case=per_case, deepfluoro=exp66_cohort(1), femur=exp66_cohort(1), pooled=exp66_cohort(2))


def vessel_record(subjects, n=4, device='Tesla T4', eligible=True, speed=7.0):
    # both clocks are recorded; the paper uses the process wall clock (direct_worker_speedup), as exp66 does
    pairs = [dict(subject=s, n=n, success={'spatial-C64': 3, 'hybrid-SDS-SH80': 4},
                  failed={'spatial-C64': 0, 'hybrid-SDS-SH80': 0}, timing_eligible=eligible, device=device,
                  pipeline_speedup=speed + 2, direct_worker_speedup=speed) for s in subjects]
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
                per_patient=[dict(dataset='deepfluoro', subject='s0', views=5), dict(dataset='femur', subject='s0', views=5)])


def exp68_record():
    """The control without the image loss, next to the exp65 counts of `Outputs`: 3 pelvic and 4 femoral successes of 5 each, 5 femoral without it."""
    def compared(low, high, difference):
        return dict(n=10, success_pose=8, success_image=7, interval_95=[low, high], difference=difference)
    patients = [dict(dataset=d, subject='s0', views=5, success=dict(native=a, fourier=a, pose=p)) for d, a, p in (('deepfluoro', 3, 3), ('femur', 4, 5))]
    held = dict(native=dict(geometric_mean_ratio=0.806, patients_better=2, patients_worse=0),
                fourier=dict(geometric_mean_ratio=1.016, patients_better=1, patients_worse=1))
    return dict(schema='DFVR-EXP68-POSE-ONLY-1', steps=2000, reading='image term not shown to be needed', per_patient=patients,
                primary=dict(native=compared(-0.2, 0.063, -0.1), fourier=compared(-0.2, 0.03, -0.1)),
                secondary=dict(held_out=held, median_step_s=dict(native=1.0056, fourier=0.5401, pose=0.438)))


def exp77_record():
    """Times without the reproducibility mode, computed from the runs of `exp64_record`: their own ratios are repeated under `old`."""
    def ratios(training, total):
        return {k: dict(training_ratio=dict(median=training, min=training - .01, max=training + .01),
                        time_ratio=dict(median=total, min=total - .1, max=total + .1)) for k in ('deepfluoro', 'femur', 'pooled')}
    return dict(schema='DFVR-EXP77-TRAINING-TIME-1', formula_within_limit=True, keep_claim=True, cost=dict(pose=dict(update=0.1192)),
                budgets={'500': dict(old=ratios(1.77, 1.5), new=ratios(1.52, 1.2)), '2000': dict(old=ratios(1.77, 1.5), new=ratios(1.62, 1.4))})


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


class BoneT4(unittest.TestCase):
    """R1-R3: exp66's per-start rows, its summary's wall-clock ratios, one GPU, agreement with exp54."""
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.summary = exp66_summary()

    def cohorts(self, zip_path=None):
        path = self.tmp / 's66.json'
        path.write_text(json.dumps(self.summary))
        cases = pn.load_exp66(zip_path or write_zip66(self.tmp / 'r66.zip'), ['deepfluoro_subject01_009-069'], ['subject01'])
        return pn.exp66_cohorts(cases, pn.read_json(path.read_text()))

    def test_counts_pairs_and_summary_ratios(self):
        bone = self.cohorts()
        femur = bone['femur']
        self.assertEqual([femur['success'][a] for a in ARMS66] + [femur['n']], [3, 4, 3, 4])
        self.assertEqual([femur['wide'][a] for a in ARMS66], [1, 2, 1])
        self.assertEqual((femur['gained'], femur['lost'], femur['control_gained'], femur['control_lost']), (1, 0, 1, 0))
        self.assertEqual(femur['median_mtre']['spatial-C64'], 1.0)
        self.assertEqual({k: femur[k]['median'] for k in ('speed', 'design', 'renderer', 'renderer_search')},
                         dict(speed=3.0, design=1.1, renderer=2.7, renderer_search=6.0))
        self.assertEqual(bone['pooled']['renderer']['median'], 2.7)
        self.assertEqual(bone['gpu'], 'Tesla T4')

    def test_refuses_rows_that_disagree_with_the_summary(self):
        self.summary['femur']['success']['hybrid-SDS-SH80'] = 3
        with self.assertRaisesRegex(ValueError, 'disagree'):
            self.cohorts()
        self.summary = exp66_summary()
        self.summary['pooled']['paired']['hybrid_vs_control']['gained'] = 1
        with self.assertRaisesRegex(ValueError, 'disagree'):
            self.cohorts()

    def test_refuses_missing_arms_other_sources_and_bad_rows(self):
        with self.assertRaisesRegex(ValueError, 'arms'):
            self.cohorts(write_zip66(self.tmp / 'r.zip', skip={('femur_subject01_04-19', 'spatial-SDS-SH80')}))
        with self.assertRaisesRegex(ValueError, 'source'):
            self.cohorts(write_zip66(self.tmp / 'r.zip', source='b' * 64))
        bad = {'femur_subject01_04-19': {**GOOD66, 'spatial-SDS-SH80': [1.0, 1.0, None, 1.0]}}
        with self.assertRaisesRegex(ValueError, 'final_mtre_mm'):
            self.cohorts(write_zip66(self.tmp / 'r.zip', finals=bad))
        with self.assertRaisesRegex(ValueError, 'missing'):
            pn.load_exp66(write_zip66(self.tmp / 'r.zip'), ['deepfluoro_subject01_009-069'], ['subject01', 'subject02'])

    def test_refuses_excluded_untimed_or_partial_cohorts(self):
        self.summary['excluded'] = {'femur_subject02_06-17': dict(status='not_run')}
        with self.assertRaisesRegex(ValueError, 'excluded'):
            self.cohorts()
        self.summary = exp66_summary()
        self.summary['femur'] = exp66_cohort(1, timed=0)
        with self.assertRaisesRegex(ValueError, 'timed'):
            self.cohorts()

    def test_refuses_times_from_more_than_one_gpu(self):
        self.summary['femur'] = exp66_cohort(1, uuid='GPU-2')
        with self.assertRaisesRegex(ValueError, 'GPU'):
            self.cohorts()
        self.summary = exp66_summary()  # every result file must name the summary's GPU too
        with self.assertRaisesRegex(ValueError, 'GPU'):
            self.cohorts(write_zip66(self.tmp / 'r.zip', uuid='GPU-9'))

    def test_refuses_extra_cases_and_summaries_of_other_cases_or_times(self):
        with self.assertRaisesRegex(ValueError, 'outside'):
            self.cohorts(write_zip66(self.tmp / 'r.zip', extra=True))
        self.summary['cases'] = ['femur_subject01_04-19']
        with self.assertRaisesRegex(ValueError, 'cases'):
            self.cohorts()
        self.summary = exp66_summary()
        self.summary['per_case'][1]['speedup']['renderer'] = 2.0  # the femur case's ratio no longer matches the cohort's
        with self.assertRaisesRegex(ValueError, 'per-case'):
            self.cohorts()

    def test_counts_starts_whose_success_matches_exp54(self):
        exp54 = {cid: exp54_case(cid, dataset, GOOD, TIMES) for cid, dataset in CASES66}
        cases = pn.load_exp66(write_zip66(self.tmp / 'r.zip'), ['deepfluoro_subject01_009-069'], ['subject01'])
        self.assertEqual(pn.agreement(exp54, cases), dict(agree=16, n=16, femur=dict(agree=8, n=8)))
        flipped = {'femur_subject01_04-19': {**GOOD66, 'hybrid-SDS-SH80': [1.0, 1.0, 1.0, 3.0]}}
        cases = pn.load_exp66(write_zip66(self.tmp / 'r.zip', finals=flipped), ['deepfluoro_subject01_009-069'], ['subject01'])
        self.assertEqual(pn.agreement(exp54, cases), dict(agree=15, n=16, femur=dict(agree=7, n=8)))
        del exp54['femur_subject01_04-19']
        with self.assertRaisesRegex(ValueError, 'exp54'):
            pn.agreement(exp54, cases)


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

    def test_reads_each_budget_only_from_its_own_summary(self):
        """R4: exp64's summary has no training_steps (500 updates); exp65's records 2000."""
        self.assertEqual(pn.load_exp64(self.write(exp64_record()), 500)['steps'], 500)
        self.assertEqual(pn.load_exp64(self.write(dict(exp64_record(), training_steps=2000)), 2000)['steps'], 2000)
        with self.assertRaisesRegex(ValueError, 'training_steps'):
            pn.load_exp64(self.write(exp64_record()), 2000)
        with self.assertRaisesRegex(ValueError, 'training_steps'):
            pn.load_exp64(self.write(dict(exp64_record(), training_steps=2000)), 500)

    def test_refuses_budgets_on_different_cohorts(self):
        short = pn.load_exp64(self.write(exp64_record()), 500)
        other = exp64_record()
        other['per_patient'][1]['subject'] = 's9'
        with self.assertRaisesRegex(ValueError, 'patients'):
            pn.same_cohort(short, pn.load_exp64(self.write(dict(other, training_steps=2000)), 2000))
        fewer = exp64_record()
        fewer['femur']['views'] = fewer['femur']['pipeline']['n'] = 4
        fewer['pooled']['views'] = fewer['pooled']['pipeline']['n'] = 9
        with self.assertRaisesRegex(ValueError, 'views'):
            pn.same_cohort(short, pn.load_exp64(self.write(dict(fewer, training_steps=2000)), 2000))
        moved = exp64_record()  # same patients and totals, views moved between patients of one dataset
        moved['per_patient'] = [dict(dataset='deepfluoro', subject='s0', views=2), dict(dataset='deepfluoro', subject='s1', views=3),
                                dict(dataset='femur', subject='s0', views=5)]
        base = exp64_record()
        base['per_patient'] = [dict(dataset='deepfluoro', subject='s0', views=3), dict(dataset='deepfluoro', subject='s1', views=2),
                               dict(dataset='femur', subject='s0', views=5)]
        for r in (moved, base):
            r['deepfluoro']['patients'], r['pooled']['patients'] = 2, 3
        with self.assertRaisesRegex(ValueError, 'views'):
            pn.same_cohort(pn.load_exp64(self.write(base), 500), pn.load_exp64(self.write(dict(moved, training_steps=2000)), 2000))

    def test_refuses_per_patient_views_that_do_not_sum_to_the_cohort(self):
        record = exp64_record()
        record['per_patient'][0]['views'] = 4
        with self.assertRaisesRegex(ValueError, 'views'):
            pn.load_exp64(self.write(record))


class PoseOnly(unittest.TestCase):
    """The control without the image loss is reported only next to the runs it was compared with. covers: R1, R2"""
    def load(self, change=lambda r: None):
        folder = Path(tempfile.mkdtemp())
        long = exp64_record()
        for block, a in (('pooled', 7), ('femur', 4)):
            long[block]['pipeline'].update(success_a=a, success_b=a)
        (folder / 'long.json').write_text(json.dumps(dict(long, training_steps=2000)))
        record = exp68_record()
        change(record)
        (folder / 's.json').write_text(json.dumps(record))
        return pn.load_exp68(folder / 's.json', pn.load_exp64(folder / 'long.json', 2000))

    def test_reads_successes_per_cohort(self):
        x = self.load()
        self.assertEqual(x['success'], dict(deepfluoro=3, femur=5, pooled=8))
        self.assertEqual(x['native'], dict(difference=-0.1, interval=[-0.2, 0.063], held_out_ratio=0.806, held_out_better=2))

    def test_refuses_another_study_budget_cohort_or_comparator(self):
        cases = [(lambda r: r.update(schema='x'), 'schema'), (lambda r: r.update(steps=500), 'updates'),
                 (lambda r: r['per_patient'][0].update(views=4), 'views'), (lambda r: r['per_patient'].pop(), 'views'),
                 (lambda r: r['per_patient'][1]['success'].update(native=3), 'native'),
                 (lambda r: r['primary']['fourier'].update(success_image=6), 'fourier'),
                 (lambda r: r['primary']['native'].update(success_pose=7), 'native'),
                 (lambda r: r['primary']['native'].update(interval_95=[0.2, 0.3]), 'interval'),
                 (lambda r: r['primary']['native'].update(difference=0.05), 'difference')]
        for change, message in cases:
            with self.subTest(message), self.assertRaisesRegex(ValueError, message):
                self.load(change)

    def test_refuses_a_reading_that_the_text_does_not_describe_or_the_intervals_contradict(self):
        def helped(r):
            r['per_patient'][1]['success']['pose'] = 0
            for c in r['primary'].values():
                c.update(success_pose=3, difference=0.4, interval_95=[0.3, 0.5])
        for change in (lambda r: r.update(reading='image term helps'), lambda r: r['primary']['native'].update(interval_95=[-0.2, 0.15]), helped):
            with self.assertRaisesRegex(ValueError, 'reading'):
                self.load(change)

    def test_refuses_a_summary_without_the_control_s_time(self):
        with self.assertRaisesRegex(ValueError, 'pose step'):
            self.load(lambda r: r['secondary']['median_step_s'].pop('pose'))


class Outputs(unittest.TestCase):
    def setUp(self):
        self.tmp = tmp = Path(tempfile.mkdtemp())
        cases = [exp54_case('deepfluoro_subject01_009-069', 'deepfluoro', GOOD, TIMES),
                 exp54_case('femur_subject01_04-19', 'femur', GOOD, TIMES)]
        self.inputs = dict(exp54=write_zip(tmp / 'r.zip', cases), exp66=write_zip66(tmp / 'r66.zip'),
                           exp66_summary=tmp / 's66.json', vessels=tmp / 'v.json', exp64=tmp / 's.json',
                           exp65=tmp / 's65.json', exp68=tmp / 's68.json', exp77=tmp / 's77.json', dfviews=tmp / 'dfviews.json')
        self.inputs['exp66_summary'].write_text(json.dumps(exp66_summary()))
        self.inputs['vessels'].write_text(json.dumps(vessel_record(['subject02'])))
        self.inputs['exp64'].write_text(json.dumps(exp64_record()))
        long = exp64_record()
        long['pooled']['pipeline'].update(success_a=7, success_b=7)
        long['femur']['pipeline'].update(success_a=4, success_b=4)
        long['pooled']['pipeline']['bootstrap_95'] = [-0.035, 0.0]
        self.inputs['exp65'].write_text(json.dumps(dict(long, training_steps=2000)))
        self.inputs['exp68'].write_text(json.dumps(exp68_record()))
        self.inputs['exp77'].write_text(json.dumps(exp77_record()))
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
        self.assertIn(r'\newcommand{\FemurCtl}{3/4}', tex)
        self.assertIn(r'\newcommand{\FemurSpeed}{3.0}', tex)
        self.assertIn(r'\newcommand{\BoneRenderer}{2.7}', tex)
        self.assertIn(r'\newcommand{\BoneAgree}{16/16}', tex)
        self.assertIn(r'\newcommand{\FemurAgree}{8/8}', tex)
        self.assertIn(r'\newcommand{\XvrRefineVerdict}{did not meet the preset refinement-gain criterion at either budget}', tex)
        self.assertIn(r'\newcommand{\BoneGPU}{Tesla T4}', tex)
        self.assertIn(r'\newcommand{\XvrLongPooled}{7/10 versus 7/10}', tex)
        self.assertIn(r'\newcommand{\XvrLongMatched}{met}', tex)
        self.assertIn(r'\newcommand{\XvrLongInterval}{$-$3.5 to 0.0}', tex)  # a minus sign, not a hyphen, and no sign on zero
        self.assertIn('2000 updates', tex)
        rows = [line for line in tex.splitlines() if line.startswith('Pooled')]  # the control exists at 2000 updates only
        self.assertEqual([r.split(' & ')[2:5] for r in rows], [['6/10', '7/10', '--'], ['7/10', '7/10', '8/10']])
        self.assertIn(r'\newcommand{\PosePooled}{8/10}', tex)
        self.assertIn(r'\newcommand{\PoseNativeDiff}{$-$10.0}', tex)
        self.assertIn(r'\newcommand{\PoseNativeInterval}{$-$20.0 to +6.3}', tex)
        self.assertIn(r'\newcommand{\PoseHeldNative}{0.81}', tex)
        self.assertIn(r'\newcommand{\PoseHeldNativeBetter}{2 of 2}', tex)
        self.assertIn(r'\newcommand{\PoseStep}{119}', tex)
        self.assertIn(r'\newcommand{\XvrTrainSpeed}{1.52}', tex)
        self.assertIn(r'\newcommand{\XvrLongPipeRange}{1.30--1.50}', tex)
        self.assertEqual([r.rstrip('}').split(' & ')[5:] for r in rows], [['1.52', '1.20\\\\'], ['1.62', '1.40\\\\']])
        for gone in (r'\PelvisSearch}', r'\FemurSearch}'):  # exp54's L4 search-only ratios are no longer reported
            self.assertNotIn(gone, tex)
        self.assertNotIn('\r', tex)
        evidence = json.loads((self.tmp / 'evidence.json').read_text())
        self.assertEqual(evidence['pelvis_cases'], ['deepfluoro_subject01_009-069'])
        self.assertEqual(set(evidence['inputs']), set(self.inputs))
        for key, path in self.inputs.items():
            self.assertEqual(evidence['inputs'][key], dict(file=path.name, sha256=pn.sha256(path)))

    def test_refuses_training_times_of_other_runs_or_without_a_passed_check(self):
        def other(r):
            r['budgets']['2000']['old']['femur']['time_ratio']['min'] += 0.001
        for change, message in ((other, 'other runs'), (lambda r: r.update(formula_within_limit=False), 'check'),
                                (lambda r: r.update(keep_claim=False), 'check'), (lambda r: r.update(schema='x'), 'schema')):
            record = exp77_record()
            change(record)
            self.inputs['exp77'].write_text(json.dumps(record))
            with self.assertRaisesRegex(ValueError, message):
                self.run_all()

    def test_refuses_bone_and_vessel_times_from_different_gpu_models(self):
        self.inputs['vessels'].write_text(json.dumps(vessel_record(['subject02'], device='NVIDIA L4')))
        with self.assertRaisesRegex(ValueError, 'GPU'):
            self.run_all()  # the text names one GPU model for every arm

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


class Save(unittest.TestCase):
    def test_images_are_embedded_at_print_resolution(self):
        """IEEE asks for 300 dpi. An image keeps its own pixels up to that, whatever the figure's screen resolution."""
        plt = pn.style()
        fig = plt.figure(figsize=(2, 2))
        ax = fig.add_axes((0.1, 0.1, 0.36, 0.36))  # 0.72 inch wide
        ax.imshow([[(i * j) % 7 for i in range(256)] for j in range(256)], cmap='gray', aspect='auto')
        ax.axis('off')
        with tempfile.TemporaryDirectory() as d:
            pn.save(fig, Path(d) / 'f.pdf')
            widths = [int(w) for w in re.findall(rb'/Width (\d+)', (Path(d) / 'f.pdf').read_bytes())]
        plt.close(fig)
        self.assertEqual(len(widths), 1)
        self.assertGreaterEqual(widths[0] / 0.72, 300)


if __name__ == '__main__':
    unittest.main()
