"""exp81, step 3: metal found in an X-ray and ignored by every comparison of the search, and instruments in the training images, on made-up data."""
import math
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np
import torch

from experiments import exp32_reviewer_rebuttal_gpu as exp32, exp33_softspot_fixes_gpu as exp33, exp81_instruments as exp81, exp81_remedies as remedies
from experiments import refinement_policies, spectral_search
from src.fvr.cone_beam_fvr import edge_dominant_ncc
from tests.test_exp81_instruments import camera, solid


def noise(seed, size=128, n=1):
    """Smooth random images, a stand-in for bone."""
    x = torch.randn(n, 1, size, size, generator=torch.Generator().manual_seed(seed))
    for _ in range(4):
        x = torch.nn.functional.avg_pool2d(x, 5, 1, 2, count_include_pad=False)
    return x / x.std()


class FindMetal(unittest.TestCase):
    def setUp(self):
        self.camera = camera(0.3, size=128)  # 3 mm pixels: a detector of 384 mm
        rows = torch.linspace(-1, 1, 148)
        self.bone = (20000 * torch.exp(-1.2 * torch.exp(-(rows / 0.4) ** 2))[None].expand(148, 148)).numpy()  # a bone that takes 70% of the light

    def found(self, pixels):
        mask = remedies.metal(pixels, self.camera)
        self.assertEqual(tuple(mask.shape), (1, 1, remedies.GRID, remedies.GRID))
        self.assertEqual(set(mask.unique().tolist()) - {0.0, 1.0}, set())
        return mask[0, 0].numpy() > 0

    def test_nothing_is_found_in_bone(self):
        self.assertFalse(self.found(self.bone).any())
        self.assertFalse(self.found(np.zeros((148, 148))).any())

    def test_instruments_are_found_where_they_are(self):
        solids = [solid('wire', (30, 0, 40), (1, 0, 0), (0, 0, 1)), solid('drill', (-20, 0, -40), (0.6, 0, 0.8), (0, 1, 0))]
        factor, _ = exp81.light(solids, self.camera, 148)
        mask = self.found(self.bone * factor)
        truth = torch.from_numpy(factor[10:138, 10:138])[None, None]
        truth = torch.nn.functional.interpolate(truth, size=(remedies.GRID,) * 2, mode='nearest')[0, 0].numpy()
        self.assertTrue(mask[truth < 0.35].all())
        near = -torch.nn.functional.max_pool2d(-torch.from_numpy(truth)[None, None], 25, 1, 12)[0, 0].numpy() < 0.9
        self.assertFalse(mask[~near].any())


class Similarity(unittest.TestCase):
    def test_without_metal_it_is_the_search_s_own_measure(self):
        for size in (64, 128):  # the coarse part is used from 96 pixels on
            a, b = noise(1, size, 3), noise(2, size)
            torch.testing.assert_close(remedies.similarity(a, b, torch.ones(1, 1, size, size)), edge_dominant_ncc(a, b, reduction='none'), rtol=0, atol=1e-5)

    def test_pixels_under_metal_do_not_count_in_either_image(self):
        b, metal = noise(1), torch.zeros(1, 1, 128, 128)
        a = b.repeat(2, 1, 1, 1)
        metal[..., 40:60, 30:90] = 1
        valid = remedies.usable(metal)
        self.assertEqual(float(valid[0, 0, 38:62, 28:92].sum()), 0.0)
        self.assertEqual(float((1 - valid).sum()), 24 * 64)
        changed = torch.where(metal > 0, 50.0, b), torch.where(metal > 0, -7.0, a)
        for x, y in ((a, changed[0]), (changed[1], b)):
            torch.testing.assert_close(remedies.similarity(x, y, valid), torch.ones(2), rtol=0, atol=1e-5)
        self.assertLess(float(edge_dominant_ncc(a, changed[0], reduction='none')[0]), 0.5)


class LeaveOut(unittest.TestCase):
    """The search's own functions, with X-rays that differ only under the metal."""
    SEARCH = dict(peaks=2, keep=4, chunk=3, delta_mm=2.0, rot_tol=0.01, trans_tol_mm=0.5)

    def setUp(self):
        self.metal = torch.zeros(1, 1, remedies.GRID, remedies.GRID)
        self.metal[..., 200:280, 150:400] = 1
        self.scene = {n: (noise(5, n), noise(6, n)) for n in (64, 128)}

    def render(self, size):
        def views(theta):
            shift = theta[:, 3:5] * size / 128
            return tuple(spectral_search.shift_images((s + 0.1 * theta[:, :1, None, None]).expand(len(theta), 1, size, size), shift * k)
                         for s, k in zip(self.scene[size], (1.0, 0.8), strict=True))
        return views

    def steps(self, value, masked=True):
        """Shifts, screening and refinement as exp66's worker calls them."""
        def load(subject, folder, view, H, device, already_linearized=False):
            x = self.scene[H]['AB'.index(view)]
            mine = torch.nn.functional.max_pool2d(self.metal, remedies.GRID // H).flip(-1)
            return 'pose', torch.where(mine > 0, value, spectral_search.shift_images(x, torch.tensor([[2.0, -3.0]]) * H / 128)), 'drr', 'intrinsics'

        def search():
            images = {n: [exp32._load_deepfluoro_view('s', 'f', v, H=n, device='cpu')[1] for v in 'AB'] for n in (128, 64)}
            pool = spectral_search.spectral_pool(self.render(64), tuple(images[64]), lambda ims: exp32._biplanar_edge_loss(*ims, *images[64]), torch.zeros(2, 3), (0.0,), **self.SEARCH)
            pair = lambda dT: self.render(128)(torch.cat([torch.zeros(len(dT), 3), dT[:, :3, 3]], 1))  # noqa: E731
            screened = exp33._optimize_multistart_topk(pair, pool.theta, *images[128], 2, top_k=2)
            polished = refinement_policies.budgeted_polish(pair, screened[0], *images[128], [(2, 2), (1, 2)], 0.01, 0.5)
            return pool.theta, pool.score, *screened, polished.theta, polished.losses
        with mock.patch.object(exp32, '_load_deepfluoro_view', load), mock.patch.object(remedies, 'metal_of', lambda folder, view: self.metal):
            if not masked:
                return search(), None
            with remedies.metal_left_out() as used:
                return search(), used()

    def test_no_step_sees_what_lies_under_the_metal(self):
        (first, used), (second, _) = self.steps(60.0), self.steps(-900.0)
        for a, b in zip(first, second, strict=True):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
        plain = [self.steps(v, masked=False)[0] for v in (60.0, -900.0)]
        self.assertGreater(float((plain[0][1] - plain[1][1]).abs().max()), 1e-3)
        self.assertEqual([(u['view'], u['size']) for u in used], [('A', 128), ('B', 128), ('A', 64), ('B', 64)])
        self.assertEqual([u['shifts'] for u in used], [0, 0, 1, 1])
        self.assertTrue(all(u['losses'] > 0 for u in used))
        self.assertTrue(all(0.07 < u['left_out'] < 0.15 for u in used))

    def test_everything_is_put_back(self):
        before = exp32._load_deepfluoro_view, exp32._biplanar_edge_loss, exp33._biplanar_edge_loss, refinement_policies._biplanar_edge_loss, spectral_search.edge_field
        with self.assertRaises(KeyError), remedies.metal_left_out():
            exp32._biplanar_edge_loss(*[noise(1)] * 4)  # an X-ray whose metal was never looked for
        self.assertEqual(before, (exp32._load_deepfluoro_view, exp32._biplanar_edge_loss, exp33._biplanar_edge_loss, refinement_policies._biplanar_edge_loss, spectral_search.edge_field))

    def test_a_search_that_used_an_unmasked_comparison_is_refused(self):
        good = [dict(view=v, size=s, left_out=0.1, losses=5, shifts=int(s == 128)) for s in (256, 128) for v in 'AB']
        remedies.check_use(good, spectral=True)
        remedies.check_use([dict(u, shifts=0) for u in good[:2]], spectral=False)
        for bad, spectral in ((good[:2], True), ([dict(good[0], losses=0), *good[1:]], True), ([*good[:3], dict(good[3], shifts=0)], True), ([], False), (good[:1], False)):
            with self.assertRaises(ValueError):
                remedies.check_use(bad, spectral)


class Teach(unittest.TestCase):
    def detector(self, size=32, delx=9.0):
        from diffdrr.detector import Detector
        reorient = torch.tensor([[1., 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1]])
        return Detector(1000.0, size, size, delx, delx, 0.0, 0.0, reorient)

    def test_lengths_are_those_of_the_drawn_instruments(self):
        rng, view = np.random.default_rng(4), camera(size=32)
        for name, part in exp81.PARTS.items():
            q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
            centre = np.array([5.0, -8.0, 640.0])
            directions = exp81.rays(dict(view, pose=np.eye(4)), np.arange(32) - 15.5)[1].reshape(-1, 3) @ np.array([[1, 0, 0], [0, 0, -1.0], [0, 1, 0]])
            truth = exp81.lengths(solid(name, centre, q[0], q[1]), np.zeros(3), directions)
            half = [part['length'] / 2, *([part['radius']] * 2 if 'radius' in part else [part['width'] / 2, part['thickness'] / 2])]
            third = np.cross(q[0], q[1])
            found = remedies.lengths(torch.tensor(centre)[None], torch.tensor(np.stack([q[0], q[1], third]))[None], torch.tensor(np.array(half))[None], torch.tensor(['radius' in part]), torch.tensor(directions))
            np.testing.assert_allclose(found[0].numpy(), truth, atol=1e-6)
            single = remedies.lengths(*(torch.tensor(x, dtype=torch.float32)[None] for x in (centre, np.stack([q[0], q[1], third]), half)), torch.tensor(['radius' in part]), torch.tensor(directions).float())
            np.testing.assert_allclose(single[0].numpy()[truth > 0.1], truth[truth > 0.1], atol=0.02)  # a thin wire at 640 mm, in the precision of the training
            self.assertGreater((truth > 0).sum(), 3)

    def test_the_depth_of_the_patient(self):
        poses = torch.tensor(np.concatenate([camera(t)['pose'] for t in (0.3, -0.8)]), dtype=torch.float32)
        torch.testing.assert_close(remedies.Instruments(self.detector(), 1).depth(poses), torch.full((2,), 700.0), rtol=0, atol=1e-2)

    def test_brightness_as_xvr_prepares_an_acquired_x_ray(self):
        """An acquired X-ray: light behind the patient times light through the metal, then XVR's `read_xray` (range to 0..1, logarithm of one plus it)."""
        line = (noise(3, 32, 2) + 3).clamp(min=0)
        line[:, :, :2] = 0  # an open field
        light = torch.ones_like(line)
        light[1, :, 10:20, 5:30] = 0.06
        lowest = torch.tensor([0.1, 0.2])[:, None, None, None]
        found = remedies.darken(line, light, lowest)
        torch.testing.assert_close(found[0], line[0], rtol=0, atol=0)  # without an instrument nothing changes
        top = line.max()
        behind = lowest[1] + (1 - lowest[1]) * (2 ** (1 - line[1] / top) - 1)
        acquired = behind * light[1]
        acquired = (acquired - acquired.min()) / (acquired.max() - acquired.min())
        torch.testing.assert_close(found[1], top * (math.log(2) - torch.log(1 + acquired)) / math.log(2), rtol=0, atol=1e-4)
        self.assertGreater(float(found[1, :, 10:20, 5:30].mean()), float(0.95 * top))
        self.assertLess(float(found[1, :, 21:].max()), float(line[1, :, 21:].max()))  # bone looks fainter beside metal, as in an acquired X-ray

    def test_the_instruments_of_a_training(self):
        poses = torch.tensor(camera()['pose'] * 400, dtype=torch.float32)
        draws = [remedies.Instruments(self.detector(), s) for s in (1, 1, 2)]
        state = torch.get_rng_state()
        light = [d.light(poses) for d in draws]
        self.assertTrue(torch.equal(state, torch.get_rng_state()))  # poses and augmentation stay those of the plain training
        self.assertTrue(torch.equal(light[0], light[1]))
        self.assertFalse(torch.equal(light[0], light[2]))
        self.assertFalse(torch.equal(light[0], draws[0].light(poses)))  # new ones in every update
        share = (light[0] < 1 - exp81.SCATTER).float().mean((1, 2, 3))
        self.assertEqual(tuple(light[0].shape), (400, 1, 32, 32))
        self.assertGreaterEqual(float(light[0].min()), exp81.SCATTER)
        self.assertAlmostEqual(float((share == 0).float().mean()), remedies.NONE, delta=0.1)
        for low, high in exp81.SHARE.values():  # both versions of the test lie well inside what the network sees
            self.assertGreater(float(((share > low) & (share < high)).float().mean()), 0.05)
        self.assertLess(float(share.quantile(0.95)), 0.45)

    def test_the_training_images_of_a_patient(self):
        image = (noise(3, 32, 2) + 3).clamp(min=0)
        poses, seen = torch.tensor(camera()['pose'] * 2, dtype=torch.float32), []

        def plain(density, seg, world2grid, pose):
            seen.append((density, seg, world2grid))
            return image, 'mask', 'keep'
        trainer = SimpleNamespace(render_samples=plain, drr=SimpleNamespace(detector=self.detector()))
        remedies.teach(trainer, 7)
        found = [trainer.render_samples('d', None, 'w', SimpleNamespace(matrix=poses)) for _ in range(8)]
        self.assertEqual(seen, [('d', None, 'w')] * 8)
        self.assertEqual({f[1:] for f in found}, {('mask', 'keep')})
        self.assertGreater(sum(not torch.equal(f[0], image) for f in found), 4)
        self.assertTrue(all(f[0].shape == image.shape and float(f[0].min()) >= 0 and torch.isfinite(f[0]).all() for f in found))


if __name__ == '__main__':
    unittest.main()
