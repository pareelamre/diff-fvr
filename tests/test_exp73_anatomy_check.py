"""exp73's check across anatomies: vessel inputs, trained and fixed starts, the two searches, the chain and the rule, on made-up data."""
import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest import mock
import zipfile

import numpy as np
import torch

from experiments import (exp66_bone_pipeline as exp66, exp67_capture_studies as exp67, exp72_learning_ideas as exp72, exp73_anatomy_check as check,
                         exp73_short_training as exp73, remote_exp73, vessel_pipeline_run as vessel)
from experiments.exp36_xvr_learning import PROFILES

CASES = check.cases()
VESSELS = [c['id'] for c in CASES if c['dataset'] == 'ljubljana']
FEMUR = [c['id'] for c in CASES if c['dataset'] == 'femur']


def row(tier, final=1.0, loss=0.2, status='complete', start=30.0, seconds=9.0):
    return dict(tier=tier, status=status, start_mm=start, final_mm=final if status == 'complete' else None, loss=loss if status == 'complete' else None, search_s=seconds)


def results(final=50.0):
    return {c['id']: {n: row(n, final) for n in check.start_names(c['dataset'])} for c in CASES}


class Cases(unittest.TestCase):
    def test_femur_subject01_and_one_pair_per_vessel_patient(self):
        self.assertEqual((len(FEMUR), len(VESSELS), len(CASES)), (10, 10, 20))
        self.assertEqual(FEMUR, [c['id'] for c in exp73.pairs(('femur', 'subject01'))])
        for c in CASES[10:]:
            self.assertEqual(c['views'], ['frontal', 'lateral'])
        self.assertEqual(check.start_names('femur'), ['short'])
        self.assertEqual(check.start_names('ljubljana')[0], 'short')  # the trial run takes the first start

    def test_the_fixed_vessel_starts_follow_the_femur_s_rule(self):
        for dataset, angles in (('femur', exp73.STANDARD['femur']), ('ljubljana', check.FIXED)):
            p = PROFILES[dataset]
            middle = (p['alphamin'] + p['alphamax']) / 2
            self.assertEqual(sorted(angles.values()), [middle - 67.5, middle, middle + 67.5])

    def test_every_input_is_in_the_pinned_catalog(self):
        catalog = {f['path'] for f in json.loads((exp73.ROOT / 'outputs/coverage-20261130/acquisition-v4/catalog.json').read_text(encoding='utf-8'))['files']}
        names = remote_exp73.JOBS['across'].inputs()
        self.assertLessEqual(set(names), catalog)
        self.assertEqual((sum(n.endswith('warp.txt') for n in names), sum('_max' in n for n in names)), (11, 0))
        self.assertEqual({n.split('/')[-1] for n in names if n.startswith('ljubljana/subject07')},
                         {'volume.nii.gz', 'fiducials.pt', 'warp.txt', 'frontal.pt', 'frontal.dcm', 'lateral.pt', 'lateral.dcm'})


class VesselInputs(unittest.TestCase):
    def patient(self, folder):
        p = object.__new__(check.VesselPatient)
        p.dataset, p.subject, p.folder = 'ljubljana', 'subject01', folder
        return p

    def read(self, flipped=False, blank=False, **stored):
        """The X-ray reading with XVR's reader replaced; `stored` changes the camera file."""
        values, seen = dict(sdd=1200.0, delx=0.154, dely=0.154, x0=-24.9, y0=-0.9), {}

        def read_xray(path, **options):
            seen.update(options, name=path.name)
            return torch.zeros(1, 1, 4, 6) if blank else torch.arange(24.0).reshape(1, 1, 4, 6), values, flipped
        module = ModuleType('xvr.io')
        module.read_xray = read_xray
        with tempfile.TemporaryDirectory() as t, mock.patch.dict(sys.modules, {'xvr': ModuleType('xvr'), 'xvr.io': module}):
            (Path(t) / 'xrays').mkdir()
            torch.save(dict(pose=torch.eye(4), intrinsics={**values, 'height': 4, 'width': 6, **stored}), Path(t) / 'xrays/frontal.pt')
            image, intrinsics = self.patient(Path(t)).xray('frontal')
        return image, intrinsics, seen

    def test_vessel_x_rays_use_xvr_s_vessel_settings(self):
        image, intrinsics, seen = self.read()
        self.assertEqual(seen, dict(crop=0, subtract_background=True, linearize=True, name='frontal.dcm'))
        self.assertEqual((tuple(image.shape), intrinsics['x0']), ((1, 1, 4, 6), -24.9))

    def test_a_mirrored_blank_or_foreign_x_ray_is_refused(self):
        for kw in (dict(flipped=True), dict(blank=True), dict(x0=24.9), dict(sdd=1199.0)):
            with self.subTest(kw), self.assertRaises(ValueError):
                self.read(**kw)

    def test_the_alignment_file_must_be_the_pinned_one(self):
        with tempfile.TemporaryDirectory() as t, mock.patch('experiments.learning_protocol.verify_development_inputs') as verified:
            folder = Path(t) / 'ljubljana/subject01'
            folder.mkdir(parents=True)
            (folder / 'warp.txt').write_bytes(b'x' * 199)  # right size, wrong content
            with self.assertRaises(ValueError):
                self.patient(folder).checked_views(Path(t))
            self.assertEqual(verified.call_args.args[1:], ('ljubljana', 'subject01', ['frontal', 'lateral']))


class Images(unittest.TestCase):
    def compare(self, ours, visible=(True,) * 16):
        theirs = torch.rand(16, 1, 8, 8, generator=torch.Generator().manual_seed(0))

        class Trainer:
            pose_distribution = {}

            def load(self, *a):
                return 'volume', None, 'grid', 'center'

            def render_samples(self, *a):
                return theirs, None, torch.tensor(visible)
        trainer = Trainer()
        trainer.render_samples = lambda *a: self.fail('the comparison must use XVR\'s own renderer')
        pose = SimpleNamespace(cuda=lambda: pose, compose=lambda c: pose, matrix='matrix')
        patient = SimpleNamespace(module=SimpleNamespace(get_random_pose=lambda **k: pose), inputs=lambda d, m, c: (ours(theirs), None, torch.ones(16, dtype=torch.bool)))
        with mock.patch('diffdrr.data.transform_hu_to_density', lambda v, c: v):
            return check.image_check(patient, trainer)

    def test_the_fourier_images_must_match_xvr_s(self):
        same = self.compare(lambda x: x * 2 + 1)
        self.assertGreater(same['median_ncc'], 0.999)
        self.assertEqual((same['poses'], same['visible']), (16, 16))
        with self.assertRaises(ValueError):
            self.compare(lambda x: x.flip(-1))

    def test_the_record_covers_the_poses_that_are_judged(self):
        some = self.compare(lambda x: torch.cat([x[:6], -x[6:]]), [True] * 6 + [False] * 10)
        self.assertGreater(min(some['median_ncc'], some['median_gradient_ncc']), 0.999)
        self.assertEqual(some['visible'], 6)


class Training(unittest.TestCase):
    def train(self, patient, loss=5.0):
        """`train` with XVR, the network and the GPU replaced. A trained network predicts a pose 10 mm off, the public one 200 mm."""
        log, center = [], (7.0, -3.0, 2.0)

        def make_translation(xyz):
            from diffdrr.pose import RigidTransform
            m = torch.eye(4)[None]
            m[0, :3, 3] = xyz[0]
            return RigidTransform(m)

        class Fake:
            def __init__(self, args):
                self.dataset, self.subject = args.case_id.split('-')
                self.profile, self.folder, self.density = PROFILES[self.dataset], args.data_root, None
                self.module = SimpleNamespace(make_translation=make_translation)
                self.volume = SimpleNamespace(volume=SimpleNamespace(get_center=lambda: center))

            def trainer(self, updates):
                log.append(('trainer', updates))
                return SimpleNamespace(updates=updates, step=lambda i, s: (log.append(('step', updates)), (dict(dgeo=loss, kept=0.75), None, None))[1])

            def predict(self, trainer, views):
                log.append(('predict', trainer.updates, tuple(views)))
                x = 10.0 if trainer.updates else 200.0
                m = np.eye(4)
                m[0, 3] = x
                return {v: dict(pose=m.tolist(), mtre_mm=x) for v in views}

            def error(self, matrix, view):
                return float(matrix.reshape(4, 4)[0, 3])
        from diffdrr.pose import RigidTransform
        with tempfile.TemporaryDirectory() as t, mock.patch.object(exp72, 'Patient', Fake), mock.patch.object(check, 'VesselPatient', Fake), \
                mock.patch.object(exp72, 'seed_all', lambda *a: log.append(('seed', *a))), mock.patch.object(check, 'image_check', lambda p, t: dict(median_ncc=0.99)), \
                mock.patch('experiments.native_density_cache.density_patch', lambda *a: nullcontext()), mock.patch.object(torch.cuda, 'synchronize'), \
                mock.patch.object(torch.cuda, 'get_device_name', lambda *a: 'Tesla T4'), \
                mock.patch.object(RigidTransform, 'cuda', lambda self: self, create=True):
            (Path(t) / 'xrays').mkdir()
            for view in {v for c in check.cases(patient) for v in c['views']}:  # real camera files; vessel X-rays are not square
                torch.save(dict(pose=torch.eye(4)[None], intrinsics=dict(sdd=1200.0, delx=0.154, dely=0.154, x0=0.0, y0=0.0, height=1920, width=2480)), Path(t) / f'xrays/{view}.pt')
            check.train(argparse.Namespace(case_id='-'.join(patient), output=Path(t) / 'training', data_root=Path(t)))
            return [json.loads((Path(t) / f'training/{n}.json').read_text()) for n in ('training', 'roster')], log

    def test_a_vessel_patient_gets_one_trained_and_three_fixed_starts(self):
        (done, roster), log = self.train(('ljubljana', 'subject03'))
        self.assertEqual([c['id'] for c in roster['cases']], ['ljubljana_subject03'])
        starts = roster['cases'][0]['starts']
        self.assertEqual(list(starts), check.start_names('ljubljana'))
        self.assertTrue(all(s['view'] == 'frontal' for s in starts.values()))
        self.assertEqual((starts['short']['init_mtre_mm'], starts['short']['initial_pose'][0][3]), (10.0, 10.0))
        self.assertAlmostEqual(exp73.turn(starts['standard-middle']), 30.0, delta=0.1)
        self.assertEqual({k: v['mtre_mm'] for k, v in done['predictions']['public'].items()}, dict(frontal=200.0, lateral=200.0))
        self.assertEqual((done['updates'], done['kept'], done['image_check']['median_ncc']), (100, 0.75, 0.99))

    def test_the_training_is_seeded_anew_after_the_untimed_steps(self):
        (_, roster), log = self.train(('femur', 'subject01'))
        self.assertEqual([len(c['starts']) for c in roster['cases']], [1] * 10)
        self.assertEqual([x for x in log if x[0] != 'step' and x[0] != 'predict'], [('seed',), ('trainer', 0), ('seed', check.SEED), ('trainer', 100)])
        self.assertEqual((log.count(('step', 100)), log.count(('step', 0))), (100, 2))
        self.assertLess(max(i for i, x in enumerate(log) if x == ('step', 0)), log.index(('seed', check.SEED)))
        self.assertGreater(log.index(('predict', 100, tuple(c['views'][0] for c in roster['cases']))), max(i for i, x in enumerate(log) if x == ('step', 100)))

    def test_nonfinite_training_stops(self):
        with self.assertRaisesRegex(ValueError, 'Nonfinite training'):
            self.train(('femur', 'subject01'), loss=float('nan'))


class Search(unittest.TestCase):
    def searched(self, case_id, module, protocol):
        seen, case = {}, next(c for c in CASES if c['id'] == case_id)
        names = check.start_names(case['dataset'])
        found = {n: {case['views'][0]: dict(pose=np.eye(4).tolist(), mtre_mm=1.0, update=[0.0] * 6)} for n in names}

        def worker(a):
            seen.update(P=getattr(module, protocol)(), starts=exp67.view_case(case_id)[1], a=a)
        with tempfile.TemporaryDirectory() as t, mock.patch.dict('os.environ'), mock.patch.object(module, 'worker', worker), mock.patch.object(module, protocol, getattr(module, protocol)):
            path = Path(t) / 'roster.json'
            path.write_text(json.dumps(exp73.roster([case], found, names)))
            check.search(argparse.Namespace(case_id=case_id, roster=path, data_root=Path('d'), output=Path('o'), smoke=True))
        return seen, names

    def test_both_searches_change_only_the_grid_and_the_starts(self):
        for case_id, module, protocol in ((FEMUR[0], exp66, 'exp54_protocol'), (VESSELS[3], vessel, 'registration_protocol')):
            seen, names = self.searched(case_id, module, protocol)
            with exp67.use_study('views'):
                P = getattr(module, protocol)()
            self.assertEqual((seen['P']['sds'], [t[0] for t in seen['P']['tiers']], list(seen['starts'])), (dict(P['sds'], rotation_deg=35.0), names, names))
            same = {k: v for k, v in P.items() if k not in ('sds', 'tiers', 'sha256', 'exp67')}
            self.assertEqual(same, {k: v for k, v in seen['P'].items() if k in same})
            self.assertEqual((seen['a'].arm, seen['a'].smoke), (exp67.HYBRID, True))
        self.assertEqual(seen['a'].subject, 'subject04')

    def test_the_vessel_worker_uses_a_given_start_only_if_it_fits(self):
        from diffdrr.pose import RigidTransform
        reference, points = RigidTransform(torch.eye(4)[None]), torch.tensor([[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]])
        pose = np.eye(4)
        pose[0, 3] = 12.0
        start = dict(view='frontal', initial_pose=pose.tolist(), init_mtre_mm=12.0)
        self.assertEqual(float(vessel.given_start(start, reference, points)[0, 0, 3]), 12.0)
        for wrong in (dict(view='lateral'), dict(init_mtre_mm=12.1)):
            with self.assertRaises(ValueError):
                vessel.given_start({**start, **wrong}, reference, points)


    def test_only_the_views_study_reads_given_starts(self):
        from experiments.exp54_success_levers import load_case
        self.assertEqual(load_case('ljubljana', 'subject04')['id'], VESSELS[3])  # the worker asks the roster by this name
        with mock.patch.object(exp67, 'view_case', lambda case_id: ({}, dict(short=case_id))):
            for study, expected in (('views', dict(short=VESSELS[3])), ('vessel-range', {}), (None, {})):
                with mock.patch.object(exp67, 'active_study', lambda study=study: study):
                    self.assertEqual(vessel.roster_starts(VESSELS[3]), expected)


class Chain(unittest.TestCase):
    def chain(self, patient, smoke, fail=None, fetched=False):
        calls = []

        def child(args, command, output, *extra, module):
            calls.append((command, output.name, args.smoke, module))
            return int(command == fail)
        with tempfile.TemporaryDirectory() as t, mock.patch.object(exp72, 'child', child), mock.patch.object(exp72, 'fetch_shared') as fetch:
            if fetched:
                (Path(t) / 'exp73-shared').mkdir()
                (Path(t) / 'exp73-shared/foundation.pth').touch()
            try:
                check.run(argparse.Namespace(study='across', case_id=patient, smoke=smoke, output=Path(t) / 'out', data_root=Path(t) / 'data', gpu_index=0, cache_root=Path(t)))
                stopped = False
            except SystemExit:
                stopped = True
            return calls, stopped, fetch.called

    def test_the_trial_searches_once_and_the_run_every_pair(self):
        calls, stopped, fetch = self.chain('femur-subject01', True)
        self.assertEqual(([c[:3] for c in calls], stopped, fetch), ([('train', 'training', True), ('search', FEMUR[0], True)], False, True))
        self.assertEqual({c[3] for c in calls}, {check.MODULE})
        self.assertFalse(self.chain('ljubljana-subject02', True, fetched=True)[2])  # the second trial finds the files
        self.assertEqual([c[1] for c in self.chain('femur-subject01', False)[0]], ['training', *FEMUR])
        self.assertEqual([c[1] for c in self.chain('ljubljana-subject02', False)[0]], ['training', 'ljubljana_subject02'])

    def test_a_failed_step_is_an_error(self):
        self.assertEqual(([c[0] for c in self.chain('femur-subject01', False, 'train')[0]], self.chain('femur-subject01', False, 'train')[1]), (['train'], True))
        self.assertTrue(self.chain('ljubljana-subject02', False, 'search')[1])


class Rule(unittest.TestCase):
    def test_limits(self):
        for n, passed in ((7, True), (6, False)):
            r = results()
            for i in FEMUR[:n]:
                r[i]['short'] = row('short', 1.99)
            self.assertEqual((check.judge(r)['femur_open'], check.judge(r)['femur']), (passed, dict(n=10, short=n)))
        for short, fixed, serves, needed in ((9, 6, True, True), (9, 7, True, False), (8, 0, False, True), (10, 10, True, False)):
            r = results()
            for i in VESSELS[:short]:
                r[i]['short'] = row('short')
            for i in VESSELS[:fixed]:
                r[i]['standard-low'] = row('standard-low', 1.0, 0.1)
            out = check.judge(r)
            self.assertEqual((out['vessels_served'], out['vessels_need_training'], out['vessels']['short'], out['vessels']['standard']), (serves, needed, short, fixed))

    def test_the_image_decides_among_the_fixed_starts(self):
        r = results()
        r[VESSELS[0]].update({'standard-low': row('standard-low', 1.0, 0.3), 'standard-middle': row('standard-middle', 40.0, 0.25), 'standard-high': row('standard-high', status='failed')})
        r[VESSELS[0]]['short'] = row('short', 1.0, 0.01)
        self.assertEqual({k: check.judge(r)['vessels'][k] for k in ('short', 'standard', 'any_standard')}, dict(short=1, standard=0, any_standard=1))

    def test_exactly_two_mm_and_failures_do_not_count(self):
        self.assertEqual(check.judge(results(2.0))['femur']['short'], 0)
        r = results(1.0)
        r[FEMUR[0]]['short'] = row('short', status='failed')
        self.assertEqual(check.judge(r)['femur']['short'], 9)

    def test_missing_results_are_refused(self):
        for change in (lambda r: r.pop(VESSELS[0]), lambda r: r[VESSELS[0]].pop('standard-low'), lambda r: r[FEMUR[0]].update(other=row('other'))):
            r = results()
            change(r)
            with self.assertRaises(ValueError):
                check.judge(r)


class Aggregate(unittest.TestCase):
    def archive(self, path, begun=0.0, grid=35.0, drop=None, drawn=False, failed=None):
        pose = np.eye(4)
        pose[0, 3] = begun
        with zipfile.ZipFile(path, 'w') as z:
            for p in check.PATIENTS:
                base, names = f"full/across/{'-'.join(p)}/", check.start_names(p[0])
                P = check.expected_protocol(p[0])
                P = dict(P, exp67=dict(P['exp67'], roster_sha256=str(p)), sha256='x', sds=dict(P['sds'], rotation_deg=grid))
                start = dict(initial_pose=np.eye(4).tolist(), init_mtre_mm=30.0, reference_update=[1.0, -20.0, 0.0, 0.0, 0.0, 0.0])
                z.writestr(base + 'training/roster.json', json.dumps(dict(cases=[dict(id=c['id'], starts=dict.fromkeys(names, start)) for c in check.cases(p)])))
                z.writestr(base + 'training/training.json', json.dumps(dict(patient='-'.join(p), updates=100, seed=check.SEED, training_s=12.0, kept=1.0, image_check=dict(median_ncc=0.99),
                                                                            predictions={k: dict(frontal=dict(mtre_mm=mm), lateral=dict(mtre_mm=900.0)) if p[0] == 'ljubljana' else {'00': dict(mtre_mm=mm)}
                                                                                         for k, mm in (('public', 200.0), ('short', 30.0))})))
                for c in check.cases(p):
                    if c['id'] == drop:
                        continue
                    bone = p[0] == 'femur'
                    rows = [dict(tier=n, status='complete', initial_delta=[[0.0] * 6] if drawn else [pose.tolist()], final_mtre_mm=1.0, stage_times=dict(a=1.0, b=2.0),
                                 **(dict(init_mtre_mm=30.0, final_edge_loss=0.2) if bone else dict(initial_mtre_mm=30.0, final_loss=0.2))) for n in names]
                    if c['id'] == failed:  # as the workers record a search that raised
                        rows[0] = {k: v for k, v in rows[0].items() if k not in ('final_loss', 'final_edge_loss', 'stage_times')} | dict(status='failed', final_mtre_mm=None, error='x')
                    z.writestr(f"{base}search/{c['id']}/result.json", json.dumps(dict(arm=exp67.HYBRID, protocol=P, rows=rows, **(dict(case=c) if bone else dict(subject=p[1])))))
            z.writestr('smoke/across/femur-subject01/search/x/result.json', '{}')

    def test_from_the_archive_to_the_verdict(self):
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            self.archive(t / 'r.zip')
            out = check.aggregate(argparse.Namespace(results=t / 'r.zip', out=t / 'o.json'))
            self.assertEqual((out['femur_open'], out['vessels_served'], out['vessels_need_training'], out['failed_starts'], len(out['rows'])), (True, True, False, 0, 20))
            self.assertEqual((out['search_s'], out['training']['ljubljana-subject10']['public_mm'], out['rows'][VESSELS[0]]['standard-low']['turn_deg']),
                             (dict(femur=3.0, ljubljana=3.0), 200.0, 20.0))
            for i, (case, kind) in enumerate(((FEMUR[0], 'femur'), (VESSELS[0], 'vessels'))):  # a failed search counts, it does not vanish
                self.archive(t / f'failed{i}.zip', failed=case)
                out = check.aggregate(argparse.Namespace(results=t / f'failed{i}.zip', out=t / f'failed{i}.json'))
                self.assertEqual((out['failed_starts'], out[kind]['short'], out[kind]['n']), (1, 9, 10))
            for name, kw in (('start', dict(begun=0.5)), ('grid', dict(grid=15.0)), ('lost', dict(drop=VESSELS[4])), ('drawn', dict(drawn=True))):  # `drawn`: the worker ignored the given start
                self.archive(t / f'{name}.zip', **kw)
                with self.subTest(name), self.assertRaises(ValueError):
                    check.aggregate(argparse.Namespace(results=t / f'{name}.zip', out=t / f'{name}.json'))


class Launch(unittest.TestCase):
    def test_the_payload_runs_the_check_privately(self):
        job = remote_exp73.JOBS['across']
        self.assertEqual(job.tasks()[0], ('across', 'femur-subject01'))  # rule A's patient first
        self.assertEqual({t[1] for t in job.tasks()}, {'-'.join(p) for p in check.PATIENTS})
        self.assertIn(f"'{check.MODULE}', 'run'", remote_exp73.body(job.module))
        self.assertNotIn('experiments.exp67_capture_studies', remote_exp73.body(job.module))
        for name in job.extras:
            self.assertTrue((exp73.ROOT / name).is_file(), name)
            self.assertFalse(name.endswith(('.pt', '.pth', '.dcm', '.gz', '.png')), name)


if __name__ == '__main__':
    unittest.main()
