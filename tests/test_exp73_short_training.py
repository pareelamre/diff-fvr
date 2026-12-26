"""exp73 step 1: pairs, starts without patient training, the unchanged wide search, the chain and the stop rule, on made-up data."""
import argparse
import json
import math
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest import mock
import zipfile

import numpy as np
import torch

from experiments import exp66_bone_pipeline as exp66, exp67_capture_studies as exp67, exp72_learning_ideas as exp72, exp73_short_training as exp73, remote_exp73
from experiments.exp36_xvr_learning import PROFILES

PAIRS = exp73.pairs()


def row(tier, final=1.0, loss=0.2, start=100.0, status='complete'):
    return dict(tier=tier, init_mtre_mm=start, status=status, final_mtre_mm=final if status == 'complete' else None, stage_times=dict(a=1.0, b=2.0),
                **(dict(final_edge_loss=loss) if status == 'complete' else {}))


def results(final=50.0):
    return {c['id']: {n: row(n, final) for n in exp73.start_names(c['dataset'])} for c in PAIRS}


def main_femur():
    return [c['id'] for c in PAIRS if c['dataset'] == 'femur' and c['subject'] != 'subject04']


class Pairs(unittest.TestCase):
    def test_the_plan_s_pairs(self):
        self.assertEqual(len({c['id'] for c in PAIRS}), 126)
        self.assertEqual(len(main_femur()), exp73.N_FEMUR)
        self.assertEqual(sum(c['dataset'] == 'deepfluoro' for c in PAIRS), exp73.N_PELVIS)
        self.assertEqual({(c['dataset'], c['subject']) for c in PAIRS}, set(exp73.PATIENTS))
        self.assertFalse(any('starts' in c for c in PAIRS))
        for c in PAIRS:
            self.assertFalse(set(c['views']) & exp72.excluded_views(c['dataset'], c['subject']), c['id'])
            self.assertNotEqual(*c['views'])

    def test_a_pair_is_outside_only_if_every_standard_start_is_too_far(self):
        def begin(*turns):
            return {n: dict(reference_update=[0.0, d, 1.0, 99.0, 0.0, 0.0]) for n, d in zip(('public', 'standard-105', 'standard-172', 'standard-240'), turns, strict=True)}
        rosters = dict(near=begin(1, -70, 34, 50), far=begin(1, -70, 36, 50), other=begin(1, 90, 90, 90))
        self.assertEqual(exp73.outside_grid(rosters, lambda c: c != 'other'), 1)

    def test_flagged_x_rays_never_enter_a_pair(self):
        frozen = json.loads((exp73.ROOT / exp73.EXP55).read_text(encoding='utf-8'))
        self.assertIn('003', frozen['deepfluoro']['views'])
        with tempfile.TemporaryDirectory() as t:
            for dataset, subject in exp73.ADDED:
                folder = Path(t) / dataset / subject / 'xrays'
                folder.mkdir(parents=True)
                for v in {*frozen[dataset]['views'], '050', '051'}:
                    (folder / f'{v}.pt').touch()

            def camera(path):  # directions spread by the number of the X-ray
                angle = math.radians(int(path.stem) * 0.8)
                return dict(axis=[math.cos(angle), math.sin(angle), 0.0])
            with mock.patch('experiments.coverage.load_camera', camera):
                cases = exp73.freeze_pairs(Path(t))['cases']
        self.assertEqual([c['id'].split('-')[0] for c in cases], [c['id'].split('-')[0] for p in exp73.ADDED for c in exp73.pairs(p)])
        self.assertFalse({v for c in cases if c['dataset'] == 'deepfluoro' for v in c['views']} & {'003', '050'})

    def test_every_used_file_is_in_the_pinned_catalog(self):
        catalog = {f['path'] for f in json.loads((exp73.ROOT / 'outputs/coverage-20261130/acquisition-v4/catalog.json').read_text(encoding='utf-8'))['files']}
        names = remote_exp73.inputs()
        self.assertLessEqual(set(names), catalog)
        self.assertEqual(sum(n.endswith('warp.txt') for n in names), 11)


class Starts(unittest.TestCase):
    def test_the_standard_start_is_the_middle_of_the_training_range(self):
        for dataset, angles in exp73.STANDARD.items():
            p = PROFILES[dataset]
            for alpha in angles.values():
                rotation, translation = exp73.standard_pose(p, alpha).convert('euler_angles', 'ZXY')
                turned = (np.degrees(rotation[0].numpy()) - [alpha, (p['betamin'] + p['betamax']) / 2, (p['gammamin'] + p['gammamax']) / 2] + 180) % 360 - 180
                np.testing.assert_allclose(turned, 0, atol=1e-3)
                np.testing.assert_allclose(translation[0], [(p[f't{k}min'] + p[f't{k}max']) / 2 for k in 'xyz'], atol=1e-3)

    def test_the_standard_starts_cover_the_training_range(self):
        for dataset, angles in exp73.STANDARD.items():
            p, a = PROFILES[dataset], sorted(angles.values())
            self.assertLessEqual(a[0] - exp72.WIDE_DEG, p['alphamin'] if dataset == 'femur' else 145)
            self.assertGreaterEqual(a[-1] + exp72.WIDE_DEG, p['alphamax'] if dataset == 'femur' else 215)
            self.assertTrue(all(y - x <= 2 * exp72.WIDE_DEG for x, y in zip(a, a[1:], strict=False)))

    def run_starts(self, patient):
        """`starts` with XVR, the network and the GPU replaced; the CT alignment is a known shift."""
        from diffdrr.pose import RigidTransform

        def make_translation(xyz):
            matrix = torch.eye(4)[None]
            matrix[0, :3, 3] = xyz[0]
            return RigidTransform(matrix)
        center, made = (7.0, -3.0, 2.0), []

        class Fake:
            def __init__(self, args):
                self.dataset, self.subject = args.case_id.split('-')
                self.profile, self.folder, self.module, self.density = PROFILES[self.dataset], args.data_root, SimpleNamespace(make_translation=make_translation), None
                self.volume = SimpleNamespace(volume=SimpleNamespace(get_center=lambda: center))

            def trainer(self, updates):
                made.append(updates)
                return 'network'

            def predict(self, trainer, views):
                return {v: dict(pose=np.eye(4).tolist(), mtre_mm=5.0) for v in views}

            def error(self, matrix, view):
                return float(matrix.reshape(4, 4)[0, 3])
        inference = ModuleType('xvr.model.inference')
        inference._correct_pose = mock.Mock(side_effect=AssertionError('the CT alignment belongs to the output of the network'))
        from contextlib import nullcontext
        with tempfile.TemporaryDirectory() as t, mock.patch.object(exp72, 'Patient', Fake), mock.patch.object(exp72, 'seed_all'), \
                mock.patch.dict(sys.modules, {'xvr': ModuleType('xvr'), 'xvr.model': ModuleType('xvr.model'), 'xvr.model.inference': inference}), \
                mock.patch('experiments.learning_protocol.verify_development_inputs') as verified, mock.patch('experiments.native_density_cache.density_patch', lambda *a: nullcontext()), \
                mock.patch.object(RigidTransform, 'cuda', lambda self: self, create=True):
            (Path(t) / 'xrays').mkdir()
            for view in {c['views'][0] for c in exp73.pairs(patient)}:
                torch.save(dict(pose=torch.eye(4)[None]), Path(t) / f'xrays/{view}.pt')
            exp73.starts(argparse.Namespace(case_id='-'.join(patient), output=Path(t) / 'starts', data_root=Path(t)))
            return json.loads((Path(t) / 'starts/roster.json').read_text()), made, verified, make_translation(torch.tensor([center]))

    def test_the_femur_gets_the_public_network_and_three_standard_starts(self):
        roster, made, verified, to_center = self.run_starts(('femur', 'subject01'))
        self.assertEqual(made, [0])
        self.assertEqual([c['id'] for c in roster['cases']], [c['id'] for c in exp73.pairs(('femur', 'subject01'))])
        self.assertEqual(set(verified.call_args.args[3]), {c['views'][0] for c in roster['cases']})
        for c in roster['cases']:
            self.assertEqual(list(c['starts']), ['public', 'standard-105', 'standard-172', 'standard-240'])
            self.assertTrue(all(s['view'] == c['views'][0] for s in c['starts'].values()))
            want = exp73.standard_pose(PROFILES['femur'], 240.0).compose(to_center).matrix[0]  # Trainer.step of XVR
            np.testing.assert_allclose(c['starts']['standard-240']['initial_pose'], want, atol=1e-4)
            self.assertAlmostEqual(c['starts']['standard-240']['init_mtre_mm'], float(want[0, 3]), places=3)
            self.assertAlmostEqual(exp73.turn(c['starts']['standard-172']), 172.5, delta=0.1)  # the made-up reference is not turned
            self.assertEqual(exp73.turn(c['starts']['public']), 0.0)

    def test_the_pelvis_uses_no_network(self):
        roster, made, _, _ = self.run_starts(('deepfluoro', 'subject03'))
        self.assertEqual(made, [])
        self.assertEqual({tuple(c['starts']) for c in roster['cases']}, {('standard',)})


class Search(unittest.TestCase):
    def test_only_the_grid_and_the_names_of_the_starts_change(self):
        with exp67.use_study('views'):
            P = exp66.exp54_protocol()
        names = exp73.start_names('femur')
        mine = exp73.widened(P, names)
        self.assertEqual(mine['sds'], dict(P['sds'], rotation_deg=35.0))
        self.assertEqual(P['sds']['rotation_deg'], 15.0)
        self.assertEqual({k: v for k, v in P.items() if k not in ('tiers', 'sha256', 'sds')}, {k: v for k, v in mine.items() if k not in ('tiers', 'sha256', 'sds')})
        self.assertEqual(exp67.arm_starts(mine, exp67.HYBRID), [(n, 1) for n in names])
        self.assertNotEqual(mine['sha256'], P['sha256'])

    def test_the_worker_reads_the_starts_and_the_wide_grid(self):
        found = {n: {c['views'][0]: dict(pose=np.eye(4).tolist(), mtre_mm=1.0, update=[0.0] * 6) for c in PAIRS} for n in exp73.start_names('femur')}
        case = exp73.pairs(('femur', 'subject01'))[0]
        seen = {}

        def worker(a):
            seen.update(P=exp66.exp54_protocol(), case=exp67.view_case(a.case_id), a=a)
        with tempfile.TemporaryDirectory() as t, mock.patch.dict('os.environ'), mock.patch.object(exp66, 'worker', worker), mock.patch.object(exp66, 'exp54_protocol', exp66.exp54_protocol):
            path = Path(t) / 'roster.json'
            path.write_text(json.dumps(exp73.roster([case], found)))
            exp73.search(argparse.Namespace(case_id=case['id'], roster=path, data_root=Path('d'), output=Path('o')))
        self.assertEqual((seen['P']['sds']['rotation_deg'], [x[0] for x in seen['P']['tiers']]), (35.0, exp73.start_names('femur')))
        self.assertEqual((seen['case'][0]['views'], list(seen['case'][1])), (case['views'], exp73.start_names('femur')))
        self.assertEqual((seen['a'].arm, seen['a'].smoke), (exp67.HYBRID, False))


class Chain(unittest.TestCase):
    def run_chain(self, smoke, fail=None):
        calls = []

        def child(args, command, output, *extra, module):
            calls.append((command, output.name, args.smoke, module))
            return int(command == fail)
        with tempfile.TemporaryDirectory() as t, mock.patch.object(exp72, 'child', child), mock.patch.object(exp72, 'fetch_shared') as fetched:
            args = argparse.Namespace(study='untrained', case_id='femur-subject02', smoke=smoke, output=Path(t) / 'out', data_root=Path(t) / 'data', gpu_index=0, cache_root=Path(t))
            try:
                exp73.run(args)
                stopped = False
            except SystemExit:
                stopped = True
            return calls, stopped, fetched.called, json.loads((Path(t) / 'out/untrained/femur-subject02/complete.json').read_text())

    def test_smoke_runs_one_whole_pair_and_full_all(self):
        calls, stopped, fetched, done = self.run_chain(True)
        self.assertEqual(([c[0] for c in calls], stopped, fetched, done['smoke']), (['starts', 'search'], False, True, True))
        self.assertFalse(any(c[2] for c in calls))  # the smoke run is not a shortened search
        self.assertEqual({c[3] for c in calls}, {exp73.MODULE})
        calls, stopped, fetched, done = self.run_chain(False)
        self.assertEqual((len(calls), stopped, fetched), (12, False, False))

    def test_a_failed_step_is_an_error(self):
        self.assertEqual(self.run_chain(False, 'starts')[1:3], (True, False))
        self.assertEqual(len(self.run_chain(False, 'starts')[0]), 1)
        self.assertTrue(self.run_chain(False, 'search')[1])


class Rule(unittest.TestCase):
    def test_limits(self):
        for name in ('public', 'standard-172'):
            for n, stop in ((36, True), (35, False)):
                r = results()
                for i in main_femur()[:n]:
                    r[i][name] = row(name, 1.99, 0.1)
                out = exp73.judge(r)
                self.assertEqual((out['stop'], out['femur']['public' if name == 'public' else 'standard']), (stop, n))
        for n, enough in ((74, True), (73, False)):
            r = results()
            for i in [c['id'] for c in PAIRS if c['dataset'] == 'deepfluoro'][:n]:
                r[i]['standard'] = row('standard', 1.0)
            self.assertEqual(exp73.judge(r)['pelvis_needs_no_network'], enough)

    def test_subject04_is_apart(self):
        r = results()
        for c in exp73.pairs(exp72.BORDERLINE):
            r[c['id']]['public'] = row('public', 1.0)
        out = exp73.judge(r)
        self.assertEqual((out['femur']['public'], out['borderline']['public'], out['borderline']['n']), (0, 9, 9))

    def test_the_image_decides_among_the_standard_starts(self):
        r = results()
        i = main_femur()[0]
        r[i].update({'standard-105': row('standard-105', 1.0, 0.30), 'standard-172': row('standard-172', 60.0, 0.25), 'standard-240': row('standard-240', status='failed')})
        out = exp73.judge(r)
        self.assertEqual((out['femur']['standard'], out['femur']['any_standard']), (0, 1))
        r[i]['public'] = row('public', 1.0, 0.01)  # the network's result is never a standard one
        self.assertEqual(exp73.judge(r)['femur']['standard'], 0)
        r[i] = {n: row(n, status='failed') for n in r[i]}
        self.assertEqual(exp73.judge(r)['femur']['public'], 0)

    def test_success_is_strictly_below_two_mm(self):
        r = results(2.0)
        self.assertEqual(exp73.judge(r)['femur']['public'], 0)

    def test_missing_results_are_refused(self):
        for change in (lambda r: r.pop(main_femur()[0]), lambda r: r[main_femur()[0]].pop('public'), lambda r: r.update(other=r[main_femur()[0]])):
            r = results()
            change(r)
            with self.assertRaises(ValueError):
                exp73.judge(r)


class Aggregate(unittest.TestCase):
    def archive(self, path, begun=0.0, turned=20.0, failed=False, **changed):
        pose = np.eye(4)
        pose[0, 3] = begun

        def begin(r):
            return dict(r, initial_delta=[pose.tolist()])
        with exp67.use_study('views'):
            archived = exp66.exp54_protocol()
        with zipfile.ZipFile(path, 'w') as z:
            for p in exp73.PATIENTS:
                base = f"full/untrained/{'-'.join(p)}/"
                names = exp73.start_names(p[0])
                P = dict(exp73.widened(archived, names), **changed)
                P['exp67'] = dict(P['exp67'], roster_sha256=str(p))
                start = dict(initial_pose=np.eye(4).tolist(), reference_update=[1.0, -turned, 0.0, 0.0, 0.0, 0.0])
                z.writestr(base + 'starts/roster.json', json.dumps(dict(cases=[dict(id=c['id'], starts=dict.fromkeys(names, start)) for c in exp73.pairs(p)])))
                for c in exp73.pairs(p):
                    z.writestr(f"{base}search/{c['id']}/result.json", json.dumps(dict(
                        case=c, arm=exp67.HYBRID, protocol=P, rows=[begin(row(n, status='failed' if failed and n == 'public' else 'complete')) for n in names])))
            z.writestr('smoke/untrained/femur-subject02/search/x/result.json', '{}')

    def test_from_the_archive_to_the_verdict(self):
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            self.archive(t / 'r.zip')
            out = exp73.aggregate(argparse.Namespace(results=t / 'r.zip', out=t / 'o.json'))
            self.assertEqual((out['stop'], out['pelvis_needs_no_network'], out['search_s'], out['failed_starts'], len(out['rows'])), (True, True, 3.0, 0, 126))
            self.assertEqual(sum(p['n'] for p in out['patients'].values()), 126)
            self.assertEqual((out['outside_grid'], out['rows'][main_femur()[0]]['public']['turn_deg']), (dict(femur=0, pelvis=0), 20.0))
            self.archive(t / 'f.zip', failed=True, turned=36.0)
            out = exp73.aggregate(argparse.Namespace(results=t / 'f.zip', out=t / 'f.json'))
            self.assertEqual((out['femur']['public'], out['femur']['standard'], out['failed_starts'], out['outside_grid']), (0, 40, 49, dict(femur=40, pelvis=77)))
            for name, kw in (('start', dict(begun=0.5)), ('grid', dict(sds=exp66.exp54_protocol()['sds'])), ('candidates', dict(candidates=32))):
                self.archive(t / f'{name}.zip', **kw)
                with self.assertRaises(ValueError):
                    exp73.aggregate(argparse.Namespace(results=t / f'{name}.zip', out=t / f'{name}.json'))


class Launch(unittest.TestCase):
    def test_the_payload_runs_exp73_privately(self):
        self.assertNotIn('experiments.exp67_capture_studies', remote_exp73.BODY)
        self.assertIn(f"'{exp73.MODULE}', 'run'", remote_exp73.BODY)
        for name in remote_exp73.EXTRAS:
            self.assertTrue((exp73.ROOT / name).is_file(), name)
            self.assertFalse(name.endswith(('.pt', '.pth', '.dcm', '.gz', '.png')), name)
        self.assertTrue(math.isfinite(remote_exp73.SESSION_S))


if __name__ == '__main__':
    unittest.main()
