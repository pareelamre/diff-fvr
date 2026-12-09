"""Behavior lock for the spectral decoupled search (gradient-correlation pose hypotheses).

covers: R1, R2, R3, R4
"""
import math
import unittest

import torch

from experiments.spectral_search import (correlation_peaks, edge_field, measure_jacobian, rotation_grid, shift_images,
                                         spectral_pool, suppress_duplicates)

F, SIZE, DIST = 240.0, 96, 600.0


def _rot(omega):
    """Rodrigues rotation matrices for (B,3) axis-angle vectors."""
    angle = omega.norm(dim=1, keepdim=True).clamp(min=1e-12)
    k = omega / angle
    K = torch.zeros(len(omega), 3, 3)
    K[:, 0, 1], K[:, 0, 2], K[:, 1, 0] = -k[:, 2], k[:, 1], k[:, 2]
    K[:, 1, 2], K[:, 2, 0], K[:, 2, 1] = -k[:, 0], -k[:, 1], k[:, 0]
    a = angle[:, :, None]
    return torch.eye(3)[None] + torch.sin(a) * K + (1 - torch.cos(a)) * K @ K


def _cameras():
    """Camera-to-world rotations and centres: A looks along +z, B along +x (both at DIST from the origin)."""
    rA, cA = torch.eye(3), torch.tensor([0., 0., -DIST])
    rB, cB = torch.tensor([[0., 0., 1.], [0., 1., 0.], [-1., 0., 0.]]), torch.tensor([-DIST, 0., 0.])
    return [(rA, cA), (rB, cB)]


def _scene():
    g = torch.Generator().manual_seed(3)
    return (torch.rand(14, 3, generator=g) - 0.5) * 100.0, 0.5 + torch.rand(14, generator=g)


def _toy_render(views):
    """Perspective blob renderer. theta=(omega, t) moves the camera by [R(omega), t] in the world frame (left multiply)."""
    pts, weights = _scene()
    cams = [_cameras()[v] for v in views]
    ys, xs = torch.meshgrid(torch.arange(SIZE) + 0.5, torch.arange(SIZE) + 0.5, indexing='ij')

    def render(theta):
        R = _rot(theta[:, :3])
        out = []
        for r0, c0 in cams:
            rot = R @ r0  # camera-to-world rotation after the move
            centre = (R @ c0[:, None])[..., 0] + theta[:, 3:]
            cam = torch.einsum('bji,bpj->bpi', rot, pts[None] - centre[:, None])
            u = F * cam[..., 0] / cam[..., 2] + SIZE / 2
            v = F * cam[..., 1] / cam[..., 2] + SIZE / 2
            d2 = (xs[None, None] - u[..., None, None]) ** 2 + (ys[None, None] - v[..., None, None]) ** 2
            out.append((weights[None, :, None, None] * torch.exp(-d2 / 4.5)).sum(1, keepdim=True))
        return tuple(out)
    return render


def _ncc_loss(images, targets):
    total = 0.
    for im, tg in zip(images, targets):
        a = im.flatten(1) - im.flatten(1).mean(1, keepdim=True)
        b = tg.flatten(1) - tg.flatten(1).mean(1, keepdim=True)
        total = total + (a * b).sum(1) / (a.norm(dim=1) * b.norm(dim=1) + 1e-9)
    return 1.0 - total / len(images)


def _pattern():
    g = torch.Generator().manual_seed(5)
    ys, xs = torch.meshgrid(torch.arange(64.), torch.arange(64.), indexing='ij')
    image = torch.zeros(64, 64)
    for cy, cx, s in (torch.rand(9, 3, generator=g) * torch.tensor([40., 40., 6.]) + torch.tensor([12., 12., 2.])):
        image += torch.exp(-((ys - cy) ** 2 + (xs - cx) ** 2) / (2 * s ** 2))
    return image[None, None]


class GradientCorrelation(unittest.TestCase):
    def test_r1_recovers_integer_and_subpixel_shifts(self):
        moving = _pattern()
        for shift in ((3.0, -5.0), (2.4, -1.7), (-6.6, 4.2)):
            with self.subTest(shift=shift):
                target = shift_images(moving, torch.tensor([shift]))
                found, height = correlation_peaks(edge_field(target), moving, peaks=1)
                torch.testing.assert_close(found[0, 0], torch.tensor(shift), atol=0.25, rtol=0)
                self.assertGreater(float(height[0, 0]), 0.5)

    def test_r1_shift_images_equals_roll_in_the_interior(self):
        image = _pattern()
        shifted = shift_images(image, torch.tensor([[4.0, -3.0]]))
        rolled = torch.roll(image, shifts=(4, -3), dims=(-2, -1))
        torch.testing.assert_close(shifted[..., 8:-8, 8:-8], rolled[..., 8:-8, 8:-8], atol=1e-5, rtol=0)

    def test_r1_peaks_are_distinct_and_sorted(self):
        moving = _pattern()
        target = shift_images(moving, torch.tensor([[0.0, -12.0]])) + 0.8 * shift_images(moving, torch.tensor([[10.0, 9.0]]))
        found, height = correlation_peaks(edge_field(target), moving, peaks=3)
        self.assertTrue(torch.all(height[0, 1:] <= height[0, :-1]))
        gaps = (found[0, :, None] - found[0, None]).abs().amax(-1) + 99 * torch.eye(3)
        self.assertGreater(float(gaps.min()), 2.0)  # peaks are distinct hypotheses, not one peak thrice
        for true in ([0.0, -12.0], [10.0, 9.0]):  # both displacements survive among the top three
            self.assertLess(float((found[0] - torch.tensor(true)).abs().amax(1).min()), 0.75)


class Jacobian(unittest.TestCase):
    def test_r2_lateral_translation_is_recovered_and_depth_is_the_null_axis(self):
        render = _toy_render([0])
        J = measure_jacobian(render, torch.zeros(6), delta_mm=10.0)
        self.assertEqual(tuple(J.shape), (2, 3))
        axis = torch.linalg.svd(J).Vh[-1]
        self.assertGreater(abs(float(axis[2])), 0.99)  # view A looks along z
        t_true = torch.tensor([12.0, -8.0, 0.0])
        found, _ = correlation_peaks(edge_field(render(torch.cat([torch.zeros(3), t_true])[None])[0]),
                                     render(torch.zeros(1, 6))[0], peaks=1)
        torch.testing.assert_close(torch.linalg.pinv(J) @ found[0, 0], t_true, atol=0.6, rtol=0)

    def test_r2_two_views_make_the_jacobian_full_rank(self):
        J = measure_jacobian(_toy_render([0, 1]), torch.zeros(6), delta_mm=10.0)
        s = torch.linalg.svdvals(J)
        self.assertEqual(tuple(J.shape), (4, 3))
        self.assertGreater(float(s[-1] / s[0]), 0.5)


class SpectralPool(unittest.TestCase):
    def _check(self, views, t_true, depths):
        render = _toy_render(views)
        omega = torch.tensor([5.0, -5.0, 0.0]) * math.pi / 180
        truth = torch.cat([omega, torch.tensor(t_true)])
        targets = render(truth[None])
        pool = spectral_pool(render, targets, lambda ims: _ncc_loss(ims, targets), rotation_grid(10.0, 5.0), depths,
                             peaks=3, keep=40, chunk=32, delta_mm=10.0, rot_tol=math.radians(4.0), trans_tol_mm=4.0,
                             translation_iters=1)
        self.assertTrue(0 < len(pool.theta) <= 40 and pool.theta.shape[1] == 6)
        self.assertTrue(torch.all(pool.score[1:] >= pool.score[:-1]))
        cell = torch.where((pool.theta[:, :3] - omega).abs().amax(1) < 1e-6)[0]
        self.assertGreater(len(cell), 0, 'true rotation cell missing from the pool')
        rank = int(cell[0])
        self.assertLess(rank, 5)
        self.assertLess(float((pool.theta[rank, 3:] - truth[3:]).norm()), 3.0)
        return pool

    def test_r3_single_view_pool_contains_the_true_pose(self):
        pool = self._check([0], [30.0, 20.0, 50.0], depths=(-50.0, 0.0, 50.0))
        self.assertEqual(pool.renders, 125 * 3 + 6 * 3 + 40 * 2)  # hypotheses, a Jacobian per depth, polish + exact score of 40

    def test_r3_biplanar_pool_triangulates_depth_without_a_depth_grid(self):
        self._check([0, 1], [30.0, 20.0, -25.0], depths=(0.0,))

    def test_r3_duplicates_are_suppressed_in_score_order(self):
        theta = torch.tensor([[0., 0, 0, 0, 0, 0], [0.01, 0, 0, 1, 0, 0], [0.2, 0, 0, 0, 0, 0], [0, 0, 0, 30, 0, 0]])
        keep = suppress_duplicates(theta, torch.tensor([0.1, 0.2, 0.3, 0.4]), rot_tol=0.05, trans_tol_mm=5.0, keep=10)
        self.assertEqual(keep.tolist(), [0, 2, 3])
        self.assertEqual(suppress_duplicates(theta, torch.tensor([0.4, 0.3, 0.2, 0.1]), 0.05, 5.0, keep=2).tolist(), [3, 2])


class FailClosed(unittest.TestCase):
    def test_r4_invalid_parameters_raise(self):
        self.assertEqual(tuple(rotation_grid(10.0, 5.0).shape), (125, 3))
        self.assertTrue(torch.any(torch.all(rotation_grid(10.0, 5.0) == 0, dim=1)))
        for args in ((10.0, 0.0), (10.0, 3.0), (-1.0, 5.0)):
            with self.subTest(args=args), self.assertRaises(ValueError):
                rotation_grid(*args)
        render = _toy_render([0])
        targets = render(torch.zeros(1, 6))
        for kwargs in (dict(peaks=0), dict(keep=0), dict(chunk=0), dict(depths=()), dict(translation_iters=-1)):
            call = dict(peaks=2, keep=4, chunk=8, depths=(0.0,), delta_mm=10.0, rot_tol=0.05, trans_tol_mm=4.0)
            call.update(kwargs)
            depths = call.pop('depths')
            with self.subTest(**kwargs), self.assertRaises(ValueError):
                spectral_pool(render, targets, lambda ims: _ncc_loss(ims, targets), rotation_grid(5.0, 5.0), depths, **call)


if __name__ == '__main__':
    unittest.main()
