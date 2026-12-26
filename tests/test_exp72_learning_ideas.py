"""exp72: starts, search settings, frequency weights, network batches and the plan's rules, on made-up data."""
import argparse
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock
import zipfile

import numpy as np
import torch

from experiments import exp66_bone_pipeline as exp66, exp67_capture_studies as exp67, exp72_learning_ideas as exp72, remote_exp72, spectral_search

BASE = json.loads((exp72.ROOT / exp67.ROSTER).read_text(encoding='utf-8'))
IDENTITY = np.eye(4).tolist()


def shifted(x):
    pose = np.eye(4)
    pose[0, 3] = x
    return pose.tolist()


def predictions(patient, budgets, mm=30.0):
    views = [c['views'][0] for c in BASE['cases'] if (c['dataset'], c['subject']) == patient]
    return {b: {v: dict(pose=shifted(mm), mtre_mm=mm) for v in views} for b in budgets}


class Starts(unittest.TestCase):
    def test_first_views_look_from_different_directions(self):
        def axes(**degrees):
            return {v: [np.cos(np.radians(d)), np.sin(np.radians(d)), 0.] for v, d in degrees.items()}
        self.assertEqual(exp72.first_views(axes(a=0, b=0.1, c=40, d=0.2, e=20, f=60, g=60.1, h=21)), ['a', 'c', 'g', 'h'])
        self.assertEqual(exp72.first_views(axes(a=0, b=0.1, c=3, d=1, e=0)), ['a', 'c'])

    def test_rosters_cover_the_archived_pairs_and_pair_the_first_views_among_themselves(self):
        seen = []
        for patient in exp72.PATIENTS:
            excluded = exp72.excluded_views(*patient)
            lengths, taught = exp72.rosters(patient, predictions(patient, exp72.BUDGETS), BASE, excluded)
            seen += [c['id'] for c in lengths['cases']]
            first = {c['views'][0] for c in taught['cases']}
            self.assertIn(len(first), (2, 4))
            for case in taught['cases']:
                self.assertLessEqual(set(case['views']), first)
                self.assertFalse(set(case['views']) & excluded)
                self.assertEqual(list(case['starts']), ['b500'])
            for case in lengths['cases']:
                self.assertEqual(list(case['starts']), [f'b{b}' for b in exp72.BUDGETS])
                self.assertTrue(all(s['view'] == case['views'][0] for s in case['starts'].values()))
        self.assertEqual(sorted(seen), sorted(c['id'] for c in BASE['cases']))


class SearchSettings(unittest.TestCase):
    def protocol(self, study, **kw):
        with exp67.use_study(study):
            P = exp66.exp54_protocol()
        return P, exp72.customise(P, **kw)

    def test_a_roster_only_renames_the_starts(self):
        P, mine = self.protocol('views', tiers=['b0', 'b50'])
        self.assertEqual([t[0] for t in mine['tiers']], ['b0', 'b50'])
        self.assertEqual(exp67.arm_starts(mine, exp67.HYBRID), [('b0', 1), ('b50', 1)])
        self.assertEqual({k: v for k, v in P.items() if k not in ('tiers', 'sha256')}, {k: v for k, v in mine.items() if k not in ('tiers', 'sha256')})
        self.assertNotEqual(P['sha256'], mine['sha256'])

    def test_the_wide_search_keeps_the_archived_starts(self):
        P, mine = self.protocol('range', wide=True, label='plain')
        self.assertEqual(P['sds']['rotation_deg'], 15.0)
        self.assertEqual(dict(P['sds'], rotation_deg=35.0), mine['sds'])
        self.assertEqual(P['tiers'], mine['tiers'])  # same tier index, so exp67's seeds
        self.assertEqual(exp67.arm_starts(mine, exp67.HYBRID), [(t, i) for t in ('far-45', 'far-60') for i in range(1, 5)])
        self.assertEqual(len(spectral_search.rotation_grid(mine['sds']['rotation_deg'], mine['sds']['step_deg'])), 3375)
        self.assertNotEqual(mine['sha256'], self.protocol('range', wide=True, label='learned')[1]['sha256'])

    def test_the_worker_sees_the_customised_protocol(self):
        with tempfile.TemporaryDirectory() as t, mock.patch.dict('os.environ'), mock.patch.object(exp66, 'worker') as worker, \
                mock.patch.object(exp66, 'exp54_protocol', exp66.exp54_protocol):
            roster = Path(t) / 'lengths.json'
            patient = exp72.PATIENTS[0]
            exp72.write(roster, exp72.rosters(patient, predictions(patient, (0, 50)), BASE)[0])
            case = json.loads(roster.read_text())['cases'][0]
            exp72.search(argparse.Namespace(roster=roster, case_id=case['id'], variant=None, weights=None, data_root=None, output=None, smoke=False))
            self.assertEqual(worker.call_args[0][0].arm, exp67.HYBRID)
            self.assertEqual([x[0] for x in exp66.exp54_protocol()['tiers']], ['b0', 'b50'])
            self.assertEqual(exp67.view_case(case['id']), ({k: v for k, v in case.items() if k != 'starts'}, case['starts']))


class FrequencyWeights(unittest.TestCase):
    def images(self, n, seed=0):
        x = torch.randn(n, 1, 32, 32, generator=torch.Generator().manual_seed(seed))
        return torch.nn.functional.avg_pool2d(x, 3, 1, 1)

    def test_equal_weights_change_nothing(self):
        x = self.images(3)
        self.assertTrue(torch.equal(exp72.gain(torch.zeros(12), (32, 32)), torch.ones(32, 32)))
        torch.testing.assert_close(exp72.weighted_field(spectral_search.edge_field, torch.zeros(12))(x), spectral_search.edge_field(x))

    def test_gain_follows_the_knots_from_zero_to_nyquist(self):
        g = exp72.gain(torch.linspace(0, -11, 12), (32, 32))
        self.assertAlmostEqual(float(g[0, 0]), 1.0)
        self.assertAlmostEqual(float(g[0, 16]), float(np.exp(-11)), places=6)
        self.assertAlmostEqual(float(g[8, 0]), float(np.exp(-5.5)), places=6)

    def test_scores_match_the_search_correlation(self):
        target, moving = spectral_search.edge_field(self.images(2)), spectral_search.edge_field(self.images(6, 1)).reshape(3, 2, 32, 32)
        expected = torch.stack([spectral_search._surface(target, m).flatten(1).amax(1).mean() for m in moving])
        torch.testing.assert_close(exp72.hypothesis_scores(torch.ones(32, 32), torch.fft.fft2(target), torch.fft.fft2(moving)), expected)

    def test_edge_score_is_lowest_for_the_observed_image(self):
        views = (self.images(1), self.images(1, 1))
        score = exp72.edge_score(spectral_search.edge_field, views)
        candidates = tuple(torch.cat([v, v.roll(2, -1), self.images(1, 5)]) for v in views)
        got = score(candidates)
        self.assertAlmostEqual(float(got[0]), 0.0, places=5)
        self.assertTrue(bool((got[1:] > 0.1).all()))

    def test_install_replaces_edge_images_and_score(self):
        seen = {}
        module = SimpleNamespace(edge_field=spectral_search.edge_field, spectral_pool=lambda render, targets, score, *a, **k: seen.update(score=score, a=a, k=k))
        exp72.install_weights(module, torch.linspace(0, -3, 12))
        x = self.images(1)
        self.assertFalse(torch.allclose(module.edge_field(x), spectral_search.edge_field(x)))
        module.spectral_pool(None, (x, x), 'plain', 'grid', keep=4)
        self.assertEqual((seen['a'], seen['k']), (('grid',), dict(keep=4)))
        self.assertAlmostEqual(float(seen['score']((x, x))), 0.0, places=5)

    def test_fit_learns_to_ignore_misleading_frequencies(self):
        rng, h = torch.Generator().manual_seed(3), 32
        radius = (torch.fft.fftfreq(h)[:, None] ** 2 + torch.fft.fftfreq(h)[None] ** 2).sqrt()
        low, samples = radius < 0.15, []

        def spectrum(n):
            return torch.fft.fft2(torch.randn(n, 1, h, h, generator=rng))
        for _ in range(12):
            target = spectrum(1)[0]
            moving = spectrum(8)
            moving[0] = torch.where(low, target, moving[0])  # right rotation: agrees at low frequencies only
            moving[1:] = torch.where(low, moving[1:], 0.6 * target + 0.4 * moving[1:])  # wrong ones agree at high frequencies
            right = torch.zeros(8, dtype=torch.bool)
            right[0] = True
            samples.append((target, moving, right))
        weights = exp72.fit(samples, steps=150)
        self.assertGreater(float(weights[:3].mean()), float(weights[6:].mean()) + 1)
        self.assertLess(exp72.top_right(samples, torch.zeros(12)), 0.3)
        self.assertGreater(exp72.top_right(samples, weights), 0.9)


class WeightedSearch(unittest.TestCase):
    def test_the_real_search_still_finds_the_pose_with_weights(self):
        from test_spectral_search import _toy_render
        render = _toy_render([0, 1])
        truth = torch.tensor([[np.radians(5), -np.radians(5), 0, 9., -7, 14]], dtype=torch.float32)
        targets = render(truth)
        with mock.patch.multiple(spectral_search, edge_field=spectral_search.edge_field, spectral_pool=spectral_search.spectral_pool):
            exp72.install_weights(spectral_search, torch.linspace(1, -2, 12))
            pool = spectral_search.spectral_pool(render, targets, None, spectral_search.rotation_grid(10.0, 5.0), (0.0,), peaks=3, keep=40, chunk=32,
                                                 delta_mm=10.0, rot_tol=np.radians(4.0), trans_tol_mm=4.0, translation_iters=1)
        torch.testing.assert_close(pool.theta[0, :3], truth[0, :3])
        self.assertLess(float((pool.theta[0, 3:] - truth[0, 3:]).norm()), 2.0)


class NetworkBatch(unittest.TestCase):
    def test_prepared_xrays_must_reproduce_their_predictions(self):
        eye = SimpleNamespace(matrix=torch.eye(4)[None])
        model = mock.Mock(side_effect=lambda x: SimpleNamespace(compose=lambda other: SimpleNamespace(matrix=other.matrix + x[:, 0, :1, :1])))
        trainer = SimpleNamespace(model=model, reframe=eye, transforms=SimpleNamespace(transforms=[None, lambda x: x - 1]))
        labels = dict(a=dict(start=IDENTITY), b=dict(start=IDENTITY))
        self.assertEqual(exp72.check_starts(trainer, torch.ones(2, 1, 4, 4), labels), 0.0)
        self.assertRaises(ValueError, exp72.check_starts, trainer, torch.full((2, 1, 4, 4), 1.2), labels)

    def step(self, real, augment=lambda x: x):
        seen = {}

        class Pose:
            def __init__(self, matrix):
                self.matrix = matrix

            def cuda(self):
                return self

            def compose(self, other):
                return Pose(self.matrix @ other.matrix)
        weight = torch.zeros(1, requires_grad=True)

        def model(x):
            seen['x'] = x
            return Pose(torch.eye(4).repeat(len(x), 1, 1) + weight)

        def geodesic(pose, predicted):
            seen['poses'] = pose.matrix
            return None, None, (pose.matrix - predicted.matrix).square().sum((1, 2))
        model.parameters = lambda: [weight]
        eye = Pose(torch.eye(4)[None])
        optimizer = torch.optim.SGD([weight], lr=0.1)
        trainer = SimpleNamespace(
            load=lambda *a: (torch.ones(2), None, None, eye), pose_distribution={}, contrast_distribution=torch.distributions.Uniform(1., 10.),
            render_samples=lambda *a: (torch.ones(exp72.BATCH, 1, 4, 4), None, torch.ones(exp72.BATCH, dtype=torch.bool)), reframe=eye, model=model,
            transforms=lambda x: x, augmentations=augment, lossfn=SimpleNamespace(geodesic=geodesic, weight_geo=.01), optimizer=optimizer,
            scheduler=SimpleNamespace(step=lambda: None))
        patient = SimpleNamespace(density=lambda v, c: v, module=SimpleNamespace(get_random_pose=lambda: Pose(torch.eye(4).repeat(exp72.BATCH, 1, 1)),
                                                                                 adaptive_clip_grad_=lambda p: None))
        loss = exp72.adapt_step(trainer, patient, real)
        return seen, loss, weight

    def test_labelled_xrays_replace_the_last_images(self):
        poses = torch.eye(4).repeat(3, 1, 1)
        poses[:, 0, 3] = 5
        seen, loss, weight = self.step((torch.full((3, 1, 4, 4), 7.), poses))
        self.assertEqual(seen['x'].flatten(1).mean(1).tolist(), [1.] * 13 + [7.] * 3)
        self.assertEqual(seen['poses'][:, 0, 3].tolist(), [0.] * 13 + [5.] * 3)
        self.assertAlmostEqual(loss, .01 * 25 * 3 / 16, places=6)
        self.assertNotEqual(float(weight), 0.)

    def test_the_control_step_uses_synthetic_images_only(self):
        seen, loss, _ = self.step(None)
        self.assertEqual((len(seen['x']), len(seen['poses']), loss), (16, 16, 0.))

    def test_both_arms_draw_the_same_random_numbers(self):
        after = []
        for real in (None, (torch.full((3, 1, 4, 4), 7.), torch.eye(4).repeat(3, 1, 1))):
            torch.manual_seed(1)
            self.step(real, augment=lambda x: x + torch.rand(len(x))[:, None, None, None])
            after.append(torch.rand(3).tolist())
        self.assertEqual(*after)


def fake_child(failed=(), adapted_mm=10.0, final_mm=0.5):
    """`child` without a GPU: writes what the real steps write."""
    def child(args, command, output, *extra):
        output.mkdir(parents=True)
        options = dict(zip(extra[::2], extra[1::2]))
        patient = tuple(args.case_id.split('-')) if args.study == 'patient' else None
        if command == 'networks':
            budgets = exp72.SMOKE_BUDGETS if args.smoke else exp72.BUDGETS
            exp72.write(output / 'networks.json', dict(budgets={str(b): dict(views=v) for b, v in predictions(patient, budgets).items()}))
        elif command == 'adapt':
            views = predictions(patient, (0,))[0]
            exp72.write(output / 'adapt.json', dict(labels=exp72.read_json(options['--labels']), arms={
                arm: dict(views={v: dict(mtre_mm=mm, pose=shifted(mm)) for v in views}) for arm, mm in (('control', 28.0), ('adapted', adapted_mm))}))
        elif command == 'learn':
            exp72.write(output / 'weights.json', dict(patients={}))
        elif command == 'search':
            case_id, rows = options['--case-id'], []
            starts = ([(t, 1) for t in next(c for c in exp72.read_json(options['--roster'])['cases'] if c['id'] == case_id)['starts']] if '--roster' in options
                      else [(t, i) for t in exp72.TIERS for i in range(1, 5)])
            for tier, i in starts:
                bad = case_id in failed and 'taught' in str(output)
                rows.append(dict(case_id=case_id, tier=tier, init_idx=i, init_mtre_mm=30.0, status='failed' if bad else 'complete', final_mtre_mm=None if bad else final_mm,
                                 final_pose=IDENTITY))
            exp72.write(output / 'result.json', dict(rows=rows))
        return 0
    return child


class WholeRun(unittest.TestCase):
    """From a kernel's tasks to the verdicts, with the GPU steps replaced."""

    def archive(self, folder, job, child):
        results, (tasks, smoke) = folder / 'exp72', remote_exp72.tasks(job)
        with mock.patch.object(exp72, 'child', child), mock.patch.object(exp72, 'fetch_shared'):
            for stage, items in (('smoke', smoke), ('full', tasks)):
                for study, case_id in items:
                    exp72.run(argparse.Namespace(study=study, case_id=case_id, output=results / stage, data_root=folder / 'data', smoke=stage == 'smoke', gpu_index=0,
                                                 cache_root=folder))
        path = folder / f'{job}.zip'
        with zipfile.ZipFile(path, 'w') as z:
            for p in results.rglob('*.json'):
                z.write(p, p.relative_to(results).as_posix())
        return path

    def cameras(self, folder):
        for d, s in exp72.PATIENTS:
            (folder / d / s / 'xrays').mkdir(parents=True)
            torch.save(torch.tensor([[[0., 0, 0], [10, 0, 0]]]), folder / d / s / 'fiducials.pt')
            for v in predictions((d, s), (0,))[0]:
                torch.save(dict(pose=torch.eye(4)[None]), folder / d / s / 'xrays' / f'{v}.pt')
        return folder

    def verdict(self, folder, **archives):
        return exp72.aggregate(argparse.Namespace(**{'starts': None, 'weights': None, **archives}, archived=exp72.ROOT / 'docs/evidence/2026-12-20-exp67-summary.json',
                                                  camera_root=self.cameras(folder / 'cameras') if 'starts' in archives else None, out=folder / 'summary.json'))

    def test_ideas_one_and_two(self):
        taught = exp72.rosters(exp72.PATIENTS[0], predictions(exp72.PATIENTS[0], (500,)), BASE, exp72.excluded_views(*exp72.PATIENTS[0]))[1]['cases']
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            out = self.verdict(t, starts=self.archive(t, 'starts', fake_child(failed={taught[0]['id']})))
        self.assertTrue(out['idea1']['passed'])
        self.assertEqual((out['idea1']['shortest'], out['idea1']['lengths']['50']['success'], out['idea1']['lengths']['50']['n']), (0, 82, 82))
        self.assertEqual(out['idea1']['reference'], dict(native=82, fourier=82))
        self.assertAlmostEqual(out['idea2']['median_mm']['control_fixed'], 0.0)
        self.assertAlmostEqual(out['idea2']['median_mm']['fixed'], 0.0)  # every made-up prediction has the same offset
        self.assertFalse(out['idea2']['passed'])  # better than the control, not better than the fixed correction
        self.assertEqual(out['idea2']['patients_better'], 9)
        self.assertEqual(out['idea2']['n'], 91 - sum(len(exp72.rosters(p, predictions(p, (500,)), BASE, exp72.excluded_views(*p))[1]['cases']) for p in exp72.PATIENTS))

    def test_idea_three(self):
        with tempfile.TemporaryDirectory() as t:
            out = self.verdict(Path(t), weights=self.archive(Path(t), 'weights', fake_child()))['idea3']
        self.assertEqual(out['success'], dict(plain=88, flat=88, learned=88, archived=61))
        self.assertEqual((out['passed'], out['net_gain']), (False, dict(plain=0, flat=0)))


class Rules(unittest.TestCase):
    def test_fixed_correction_recovers_a_common_offset(self):
        from scipy.spatial.transform import Rotation
        offset, starts = np.eye(4), []
        offset[:3, :3], offset[:3, 3] = Rotation.from_euler('xyz', [4, -7, 2], degrees=True).as_matrix(), [5, -12, 30]
        for i in range(4):
            start = np.eye(4)
            start[:3, :3], start[:3, 3] = Rotation.from_euler('xyz', [10 * i, 5, 3 * i], degrees=True).as_matrix(), [i, 700, 2 * i]
            starts.append(start)
        labels = {i: dict(start=s.tolist(), pose=(offset @ s).tolist()) for i, s in enumerate(starts)}
        np.testing.assert_allclose(exp72.fixed_correction(labels), offset, atol=1e-9)
        self.assertAlmostEqual(exp72.mtre(offset @ starts[0], offset @ starts[0], np.zeros((2, 3))), 0.0)
        self.assertAlmostEqual(exp72.mtre(shifted(3), IDENTITY, np.zeros((2, 3))), 3.0)

    def lengths(self, lost):
        keys = [((c['dataset'], c['subject']), c['views'][0]) for c in BASE['cases']]
        clear = [k for k in keys if k[0] != exp72.BORDERLINE]
        rows = {k: {b: dict(status='complete', final_mtre_mm=0.5, init_mtre_mm=40.0) for b in exp72.BUDGETS} for k in keys}
        for b in exp72.BUDGETS:
            for k in clear[:lost if b <= 200 else 0]:
                rows[k][b] = None if b == 100 else dict(rows[k][b], final_mtre_mm=2.0)
        return exp72.judge_lengths(rows, dict(native=dict.fromkeys(keys, True)))

    def test_idea_one_may_lose_three_pairs(self):
        self.assertTrue(self.lengths(3)['passed'])
        self.assertFalse(self.lengths(4)['passed'])  # 500 updates alone do not count as brief
        self.assertEqual(self.lengths(4)['lengths']['500']['success'], 82)

    def test_idea_two_needs_all_three_conditions(self):
        def errors(adapted, fixed=25.0, worse=0, control_fixed=26.0):
            return {p: dict(before=[30.0], fixed=[fixed], control=[28.0], control_fixed=[control_fixed], adapted=[29.0 if i < worse else adapted]) for i, p in enumerate(exp72.PATIENTS)}
        self.assertTrue(exp72.judge_taught(errors(21.0))['passed'])
        self.assertFalse(exp72.judge_taught(errors(21.1))['passed'])
        self.assertFalse(exp72.judge_taught(errors(21.0, fixed=20.0))['passed'])
        self.assertFalse(exp72.judge_taught(errors(21.0, control_fixed=20.0))['passed'])
        self.assertTrue(exp72.judge_taught(errors(20.0, worse=3))['passed'])
        self.assertFalse(exp72.judge_taught(errors(20.0, worse=4))['passed'])

    def test_idea_three_must_beat_both_controls_by_five(self):
        def success(n):
            return {(f'femur_subject02_{i // 8}', exp72.TIERS[i // 4 % 2], i % 4): i < n for i in range(88)}
        self.assertTrue(exp72.judge_weights(dict(plain=success(60), flat=success(65), learned=success(70)))['passed'])
        self.assertFalse(exp72.judge_weights(dict(plain=success(60), flat=success(66), learned=success(70)))['passed'])
        self.assertRaises(ValueError, exp72.judge_weights, dict(plain=dict(list(success(60).items())[:-1]), flat=success(60), learned=success(70)))


class Kernels(unittest.TestCase):
    def test_payload_runs_exp72_on_known_inputs(self):
        self.assertIn("'experiments.exp72_learning_ideas', 'run'", remote_exp72.BODY)
        self.assertNotIn("'experiments.exp67_capture_studies', 'run'", remote_exp72.BODY)
        catalog = {e['path'] for e in json.loads((exp72.ROOT / 'outputs/coverage-20261130/acquisition-v4/catalog.json').read_text())['files']}
        for job, count in (('starts', 9), ('weights', 33)):
            full, smoke = remote_exp72.tasks(job)
            self.assertEqual((len(set(full)), len(smoke)), (count, 1))
            self.assertLessEqual(set(remote_exp72.inputs(job)), catalog)
            self.assertLessEqual({s for s, _ in full + smoke}, set(remote_exp72.RESERVE_S))

    def test_the_kernels_are_private_and_built_for_two_t4s(self):
        with tempfile.TemporaryDirectory() as t:
            receipt = remote_exp72.build(Path(t) / 'k', 'someone', 'weights', allow_dirty=True)
            meta = json.loads((Path(t) / 'k' / 'kernel-metadata.json').read_text())
        self.assertEqual(str(meta['is_private']).lower(), 'true')
        self.assertEqual((receipt['slug'], receipt['results']), ('dfvr-exp72-weights', 'exp72'))


if __name__ == '__main__':
    unittest.main()
