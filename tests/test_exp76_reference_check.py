"""exp76: shifts on the CT side and on the camera side, the simulated X-rays, the measures and the plan's rules, on made-up results."""
import json
import math
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock
import zipfile

import numpy as np
import torch
from diffdrr.data import transform_hu_to_density

from experiments import exp67_capture_studies as exp67, exp76_reference_check as exp76, remote_exp76

RNG = np.random.default_rng(5)
LANDMARKS = RNG.uniform(-60, 60, (12, 3))


def rotation(axis, degrees):
    x, y, z = np.asarray(axis, float) / np.linalg.norm(axis)
    K, a = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]]), math.radians(degrees)
    return np.eye(3) + math.sin(a) * K + (1 - math.cos(a)) * K @ K


def pose(axis=(0, 0, 1), degrees=0.0, shift=(0, 0, 0)):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = rotation(axis, degrees), shift
    return T


def specimen(ct=np.eye(4), camera=np.eye(4), noise=0.0, pairs=(('a', 'y'), ('b', 'y'), ('c', 'y'), ('d', 'z'), ('e', 'z'), ('f', 'z'))):
    """Registrations of pairs seen from very different directions, with an error on either side."""
    out = []
    for i, views in enumerate(pairs):
        R = pose((0.2, 1, 0.1), 40.0 * i, (10 * i, 700, 5))
        jitter = pose(shift=noise * RNG.normal(size=3))
        out.append(exp76.Pair('femur', 'subject04', '-'.join(views), views, R, [jitter @ ct @ R @ camera] * 2))
    return out


CT = pose((1, 2, 3), 0.8, (1.8, 0.5, 0.9))


class Side(unittest.TestCase):
    def test_an_error_on_the_ct_side_is_recovered_and_named(self):
        found = exp76.side(specimen(ct=CT), LANDMARKS)
        self.assertLess(found['ct_mm'], 1e-6)
        self.assertGreater(found['camera_mm'], 1.0)
        self.assertEqual(found['side'], 'CT side')
        np.testing.assert_allclose(exp76.common_ct(specimen(ct=CT), LANDMARKS), CT, atol=1e-9)

    def test_an_error_on_the_camera_side_is_recovered_and_named(self):
        C = pose((3, 1, 0), 0.5, (2.0, 0.3, -0.4))
        found = exp76.side(specimen(camera=C), LANDMARKS)
        self.assertLess(found['camera_mm'], 1e-6)
        self.assertEqual(found['side'], 'camera side')
        np.testing.assert_allclose(exp76.common_camera(specimen(camera=C), LANDMARKS), C, atol=1e-9)

    def test_neither_side_is_undecided(self):
        self.assertEqual([exp76.named_side(*v) for v in ((0.5, 1.0), (0.51, 1.0), (1.0, 0.51), (1.0, 0.5))], ['CT side', 'undecided', 'undecided', 'camera side'])

    def test_a_pair_is_judged_only_by_pairs_without_its_x_rays(self):
        pairs = specimen(ct=CT)
        self.assertEqual([p.id for p in exp76.apart(pairs, ('a', 'y'))], ['d-z', 'e-z', 'f-z'])
        odd = pose(shift=(50, 0, 0))
        spoiled = [p._replace(estimates=[odd @ e for e in p.estimates]) if 'y' in p.views and 'a' not in p.views else p for p in pairs]
        self.assertAlmostEqual(exp76.residuals(spoiled, LANDMARKS, exp76.common_ct)['a-y'], 0, places=6)

    def test_specimens_whose_pairs_all_share_an_x_ray_have_no_answer(self):
        self.assertIsNone(exp76.side(specimen(ct=CT, pairs=(('a', 'z'), ('b', 'z'))), LANDMARKS))

    def test_the_shift_is_the_mean_displacement_of_the_landmarks(self):
        found = exp76.shift(specimen(ct=pose(shift=(3, 0, 4))), LANDMARKS)
        self.assertAlmostEqual(found['mm'], 5)
        np.testing.assert_allclose(found['direction'], (3, 0, 4), atol=1e-9)
        self.assertAlmostEqual(found['scatter_mm'], 0)

    def test_two_starts_of_a_pair_count_once(self):
        a, *rest = specimen(ct=CT)
        doubled = [a._replace(estimates=a.estimates * 5), *rest]
        np.testing.assert_allclose(exp76.shift(doubled, LANDMARKS)['direction'], exp76.shift([a, *rest], LANDMARKS)['direction'])


class Simulated(unittest.TestCase):
    def setUp(self):
        calls = self.calls = []

        class Camera:
            density = None

            def __call__(self, pose):
                calls.append(self.density.clone())
                y, x = torch.meshgrid(torch.arange(64.), torch.arange(64.), indexing='ij')
                return torch.exp(-((x - 20) ** 2 + (y - 40) ** 2) / 90)[None, None]
        self.camera = Camera()
        volume = torch.tensor([-1000., -100., 0., 200., 400., 800., 1200., 300.]).reshape(1, 2, 2, 2)
        self.subject = SimpleNamespace(volume=SimpleNamespace(data=volume))
        self.camera.density = transform_hu_to_density(volume, 1.0).squeeze()
        self.seen = []
        self.load = mock.Mock(return_value=('pose', torch.rand(1, 1, 64, 64), self.camera, {'H': 64}))

    def view(self, kind, name='08'):
        return exp76.simulated(self.load, kind, self.seen)(self.subject, 'folder', name, H=64, device='cpu', already_linearized=True)

    def test_only_the_image_is_replaced(self):
        pose_, image, camera, intrinsics = self.view('clean')
        self.assertEqual((pose_, camera, intrinsics), ('pose', self.camera, {'H': 64}))
        torch.testing.assert_close(image, self.camera(None))
        self.load.assert_called_once_with(self.subject, 'folder', '08', H=64, device='cpu', already_linearized=True)

    def test_the_altered_image_keeps_its_place_and_the_camera_its_density(self):
        before = self.camera.density.clone()
        image, clean = self.view('altered')[1], self.camera(None)
        self.assertTrue(torch.equal(self.camera.density, before))
        self.assertFalse(torch.equal(self.calls[0], before))
        self.assertGreater(float((image - clean).abs().max()), 0.05)
        weights = (image - 0.3).clamp(min=0)[0, 0]
        y, x = torch.meshgrid(torch.arange(64.), torch.arange(64.), indexing='ij')
        self.assertAlmostEqual(float((weights * x).sum() / weights.sum()), 20, delta=0.3)
        self.assertAlmostEqual(float((weights * y).sum() / weights.sum()), 40, delta=0.3)

    def test_the_noise_is_the_same_in_every_run_and_differs_between_x_rays(self):
        torch.testing.assert_close(self.view('altered')[1], self.view('altered')[1])
        self.assertGreater(float((self.view('altered')[1] - self.view('altered', '09')[1]).abs().max()), 0.01)

    def test_unknown_kinds_are_refused(self):
        with self.assertRaises(ValueError):
            exp76.simulated(self.load, 'sharp', [])

    def test_every_replaced_image_is_recorded(self):
        self.view('clean')
        self.view('altered', '09')
        self.assertEqual([(r['kind'], r['view'], r['size']) for r in self.seen], [('clean', '08', 64), ('altered', '09', 64)])
        for r in self.seen:
            self.assertLess(abs(r['correlation_with_acquired']), 0.2)  # the acquired image here is noise

    def test_a_camera_with_another_density_is_refused(self):
        self.camera.density = self.camera.density.flip(0)
        with self.assertRaises(ValueError):
            self.view('altered')


class Measures(unittest.TestCase):
    def test_every_measure_prefers_the_same_image(self):
        y, x = torch.meshgrid(torch.arange(64.), torch.arange(64.), indexing='ij')
        image = (torch.sin(x / 5) * torch.cos(y / 7) + x / 40)[None, None]
        same, moved = exp76.measures(image, image * 3 + 1), exp76.measures(image.roll(3, -1), image * 3 + 1)
        self.assertEqual(set(same), {'nmi', 'ncc', 'edges'})
        for name in same:
            self.assertGreater(same[name], moved[name] + 0.01, name)
        self.assertAlmostEqual(same['ncc'], 1, places=5)
        self.assertAlmostEqual(same['nmi'], 2, places=5)

    def test_mutual_information_ignores_the_intensity_curve(self):
        image = torch.linspace(0, 1, 64 * 64)[torch.randperm(64 * 64, generator=torch.Generator().manual_seed(1))].reshape(1, 1, 64, 64)
        noise = torch.rand(1, 1, 64, 64, generator=torch.Generator().manual_seed(2))
        self.assertGreater(exp76.measures(image ** 0.5, image)['nmi'], 1.5)
        self.assertLess(exp76.measures(noise, image)['nmi'], 1.2)

    def test_images_without_a_score_are_refused(self):
        with self.assertRaises(ValueError):
            exp76.measures(torch.full((1, 1, 64, 64), float('nan')), torch.rand(1, 1, 64, 64))


class Rules(unittest.TestCase):
    found = dict(pairs=9, mm=2.15, direction=[1.76, 0.48, 0.87], scatter_mm=0.3)

    def registration(self, clean=0.1, altered=0.2, errors=(0.3,) * 9, direction=(1.76, 0.48, 0.87)):
        d = np.asarray(direction) / np.linalg.norm(direction)
        return exp76.judge_registration(self.found, {k: dict(shift=dict(mm=v, direction=(v * d).tolist()), errors_mm=list(errors)) for k, v in (('clean', clean), ('altered', altered))})

    def test_registration(self):
        self.assertEqual(self.registration(), 'cleared')
        self.assertEqual(self.registration(altered=0.5), 'cleared')
        self.assertEqual(self.registration(altered=0.51), 'undecided')
        self.assertEqual(self.registration(errors=(0.3,) * 8 + (5,)), 'cleared')
        self.assertEqual(self.registration(errors=(0.3,) * 7 + (1.0, 5)), 'undecided')
        self.assertEqual(self.registration(altered=1.1), 'responsible')
        self.assertEqual(self.registration(altered=1.1, direction=(-1.76, 0.48, 0.87)), 'undecided')

    def test_registration_needs_both_kinds_and_every_pair(self):
        kind = dict(shift=dict(mm=0.1, direction=[0.1, 0, 0]), errors_mm=[0.3] * 9)
        for incomplete in ({}, dict(clean=kind), dict(clean=kind, altered=dict(kind, errors_mm=[0.3] * 8))):
            with self.assertRaises(ValueError):
                exp76.judge_registration(self.found, incomplete)

    def test_images_need_every_x_ray(self):
        one = dict(archived=dict(nmi=1, ncc=1, edges=1), corrected=dict(nmi=2, ncc=2, edges=2), random=[dict(nmi=0, ncc=0, edges=0)] * 40)
        with self.assertRaises(ValueError):
            exp76.judge_images({str(i): one for i in range(8)}, 9)

    def images(self, better=9, ncc=9, rank=40, tied=0):
        def one(i):
            random = [dict(nmi=1.0 if k < rank else 3.0, ncc=0.1, edges=0.1) for k in range(40)]
            return dict(archived=dict(nmi=1.2, ncc=0.5, edges=0.5), corrected=dict(nmi=1.3 if i < better else 1.1, ncc=0.6 if i < ncc else 0.5 if i < ncc + tied else 0.4, edges=0.6), random=random)
        return exp76.judge_images({f'{i:02}': one(i) for i in range(9)}, 9)

    def test_images(self):
        self.assertEqual(self.images()['answer'], 'passed')
        self.assertEqual(self.images(better=8, rank=38)['answer'], 'passed')
        self.assertEqual(self.images(better=7)['answer'], 'not passed')
        self.assertEqual(self.images(rank=37)['answer'], 'not passed')
        self.assertEqual(self.images(ncc=2)['answer'], 'passed')
        self.assertEqual(self.images(ncc=1)['answer'], 'undecided')
        self.assertEqual(self.images(ncc=1, tied=1)['answer'], 'passed')

    def test_verdict(self):
        self.assertEqual(exp76.verdict('CT side', 'cleared', 'passed'), 'reference')
        for side in ('CT side', 'camera side', 'undecided'):
            self.assertEqual(exp76.verdict(side, 'responsible', 'passed'), 'registration')
        for answers in (('undecided', 'cleared', 'passed'), ('CT side', 'undecided', 'passed'), ('CT side', 'cleared', 'not passed'), ('CT side', 'cleared', 'undecided')):
            self.assertEqual(exp76.verdict(*answers), 'open')


class Frozen(unittest.TestCase):
    def test_every_pair_is_exp67_s_with_the_repeat_for_femur_subject04(self):
        cases = exp76.planned()
        self.assertEqual((len(cases), sum(c['dataset'] == 'femur' for c in cases.values())), (91, 39))
        repeat = {c['id']: c for c in json.loads((exp76.ROOT / 'docs/plans/2026-12-25-exp71-roster.json').read_text(encoding='utf-8'))['cases']}
        self.assertEqual(len(repeat), 9)
        for i, c in repeat.items():
            self.assertEqual(cases[i], c)
            self.assertEqual(exp76.roster_of(c), 'docs/plans/2026-12-25-exp71-roster.json')
        self.assertEqual(exp76.kinds('femur_subject04_08-21'), ('clean', 'altered'))
        self.assertEqual(exp76.kinds('deepfluoro_subject02_000-098'), ('clean',))

    def test_the_search_is_exp67_s_with_one_start(self):
        P, original = exp76.expected_protocol('clean'), exp67.study_protocol('views')[0]
        self.assertEqual([t[0] for t in P['tiers']], ['native'])
        self.assertEqual({k: v for k, v in P.items() if k not in ('tiers', 'exp67', 'sha256')}, {k: v for k, v in json.loads(json.dumps(original)).items() if k not in ('tiers', 'exp67', 'sha256')})

    def test_the_corrections_come_from_pairs_without_the_x_ray(self):
        pairs = specimen(ct=CT)
        found = exp76.corrections(pairs, LANDMARKS)
        self.assertEqual(set(found), {v for p in pairs for v in p.views})
        self.assertEqual((found['y']['pairs'], found['a']['pairs']), (3, 5))
        for c in found.values():
            np.testing.assert_allclose(c['corrected'], CT, atol=1e-9)
            self.assertAlmostEqual(c['mm'], exp76.length(CT, LANDMARKS))

    def test_the_random_shifts_differ_only_in_size_between_x_rays(self):
        one, other = exp76.random_shifts(2.0), exp76.random_shifts(0.5)
        self.assertEqual(one.shape, (40, 3))
        np.testing.assert_allclose(np.linalg.norm(one, axis=1), 2)
        np.testing.assert_allclose(one, 4 * other)
        self.assertLess(np.abs(one.mean(0)).max(), 0.6)


class Whole(unittest.TestCase):
    """The evaluation of an invented archive in which every simulated search ends 0.1 mm from the archived pose."""
    @classmethod
    def setUpClass(cls):
        cls.poses = {(c['dataset'], c['subject'], c['views'][0]): pose((0.1, 1, 0), 9 * k, (k, 600, 3)) for k, c in enumerate(exp76.planned().values())}
        cls.landmarks = {s: LANDMARKS for s in exp76.specimens()}
        cls.protocols = {k: dict(exp76.expected_protocol(k), sha256='x') for k in exp76.KINDS}
        for P in cls.protocols.values():
            P['exp67'] = dict(P['exp67'], roster_sha256='x')
        pairs = [exp76.Pair(c['dataset'], c['subject'], i, tuple(c['views']), R, [CT @ R] * 2) for i, c in exp76.planned().items() for R in [cls.poses[c['dataset'], c['subject'], c['views'][0]]]]
        cls.first = dict(specimens={s: dict(shift=exp76.shift(own, LANDMARKS), test1=exp76.side(own, LANDMARKS))
                                    for s in exp76.specimens() for own in [[p for p in pairs if f'{p.dataset}-{p.subject}' == s]]})

    def files(self):
        out, near = {}, pose(shift=(0.1, 0, 0))
        for i, c in exp76.planned().items():
            final = near @ self.poses[c['dataset'], c['subject'], c['views'][0]]
            for k in exp76.kinds(i):
                row = dict(tier='native', status='complete', final_pose=final.tolist(), final_mtre_mm=0.1)
                out[f'full/pair/{i}/{k}/result.json'] = dict(case={a: b for a, b in c.items() if a != 'starts'}, protocol=self.protocols[k], smoke=False, source_archive_sha256='s', rows=[row])
                out[f'full/pair/{i}/{k}/simulated.json'] = [dict(kind=k, view=v, size=h, correlation_with_acquired=0.8) for v in c['views'] for h in (256, 128)]
        for s, fixed in json.loads((exp76.ROOT / exp76.CORRECTIONS).read_text(encoding='utf-8')).items():
            low, high = ({m: x for m in ('nmi', 'ncc', 'edges')} for x in (0.4, 0.5))
            out[f'full/images/{s}/images/measures.json'] = dict(source_archive_sha256='s', views={v: dict(archived=low, corrected=high, random=[low] * 40) for v in fixed})
        return out

    def judged(self, files):
        with tempfile.TemporaryDirectory() as d, mock.patch.object(exp76, 'archived', return_value=self.first), mock.patch.object(exp76, 'cameras', return_value=(self.poses, self.landmarks)):
            with zipfile.ZipFile(Path(d) / 'r.zip', 'w') as z:
                for name, content in files.items():
                    z.writestr(name, json.dumps(content))
            return exp76.aggregate(SimpleNamespace(camera_root=None, results=Path(d) / 'r.zip', out=Path(d) / 'out.json', source_sha256='s'))

    def test_the_answers_lead_to_the_verdict(self):
        out = self.judged(self.files())
        self.assertEqual([out[k] for k in ('test1', 'test2', 'test3', 'verdict')], ['CT side', 'cleared', 'passed', 'reference'])
        self.assertAlmostEqual(out['specimens']['femur-subject04']['test2']['altered']['shift']['mm'], 0.1)

    def test_a_search_on_other_images_is_refused(self):
        for change in (dict(correlation_with_acquired=1.0), dict(kind='altered'), dict(view='99')):
            files = self.files()
            files['full/pair/femur_subject04_08-21/clean/simulated.json'][0].update(change)
            with self.assertRaises(ValueError):
                self.judged(files)

    def test_another_source_or_protocol_is_refused(self):
        for change in (dict(source_archive_sha256='t'), dict(protocol=dict(self.protocols['altered'], tiers=[])), dict(smoke=True)):
            files = self.files()
            files['full/pair/femur_subject04_08-21/altered/result.json'].update(change)
            with self.assertRaises(ValueError):
                self.judged(files)


class Launch(unittest.TestCase):
    def test_the_payload_runs_every_pair_and_every_specimen_s_images(self):
        self.assertNotIn('experiments.exp67_capture_studies', remote_exp76.BODY)
        self.assertIn(f"'{exp76.MODULE}', 'run'", remote_exp76.BODY)
        tasks = remote_exp76.tasks()
        self.assertEqual(sorted(i for s, i in tasks if s == 'pair'), sorted(exp76.planned()))
        self.assertEqual({s for s, _ in tasks}, set(remote_exp76.RESERVE_S))
        self.assertEqual(tasks[0][1].split('_')[1][:9], 'subject04')
        self.assertFalse(any('subject04' in i for _, i in remote_exp76.SMOKE))

    def test_the_payload_holds_no_images_networks_or_credentials(self):
        for name in remote_exp76.EXTRAS:
            self.assertTrue((exp76.ROOT / name).is_file(), name)
            self.assertFalse(name.endswith(('.pt', '.pth', '.dcm', '.gz', '.png', '.zip')), name)

    def test_the_inputs_are_what_the_steps_read(self):
        catalog = {f['path'] for f in json.loads((exp76.ROOT / 'outputs/coverage-20261130/acquisition-v4/catalog.json').read_text(encoding='utf-8'))['files']}
        names = set(remote_exp76.inputs())
        self.assertLessEqual(names, catalog)
        for c in exp76.planned().values():
            self.assertLessEqual({f"{c['dataset']}/{c['subject']}/xrays/{v}.{e}" for v in c['views'] for e in ('pt', 'dcm')}, names)


if __name__ == '__main__':
    unittest.main()
