"""Qualification tests for exact two-basis ContrastDecomposedPoUFVR in XVR learning."""
import math
import unittest

import numpy as np
import torch
import torchio as tio
from diffdrr.data import transform_hu_to_density
from diffdrr.drr import DRR
from diffdrr.metrics import DoubleGeodesicSE3, MultiscaleNormalizedCrossCorrelation2d
from diffdrr.pose import RigidTransform, convert

from src.fvr.xvr_learning import (
    ContrastDecomposedPoUFVR,
    compare_gradient_directions,
    decompose_hu_density_bases,
    render_xvr_spatial,
    verify_pose_derivatives,
)


def _make_synthetic_hu_subject(shape=(48, 48, 48), spacing=2.0):
    """Deterministic synthetic 3D pelvic/femur-like HU phantom (no clinical data)."""
    nz, ny, nx = shape
    zz, yy, xx = torch.meshgrid(
        torch.linspace(-1.0, 1.0, nz),
        torch.linspace(-1.0, 1.0, ny),
        torch.linspace(-1.0, 1.0, nx),
        indexing="ij",
    )
    hu = torch.full(shape, -1000.0, dtype=torch.float32)
    soft = (xx / 0.65) ** 2 + (yy / 0.55) ** 2 + (zz / 0.6) ** 2 <= 1.0
    hu[soft] = 40.0 + 30.0 * xx[soft]
    bone1 = ((xx - 0.18) / 0.16) ** 2 + ((yy + 0.08) / 0.22) ** 2 + ((zz - 0.10) / 0.30) ** 2 <= 1.0
    bone2 = ((xx + 0.22) / 0.12) ** 2 + ((yy - 0.14) / 0.14) ** 2 + ((zz + 0.15) / 0.18) ** 2 <= 1.0
    hu[bone1] = 850.0 + 150.0 * zz[bone1]
    hu[bone2] = 1100.0 - 120.0 * yy[bone2]

    affine = np.diag([-spacing, -spacing, spacing, 1.0]).astype(np.float64)
    affine[:3, 3] = [spacing * (nx - 1) / 2.0, spacing * (ny - 1) / 2.0, -spacing * (nz - 1) / 2.0]
    density = transform_hu_to_density(hu, 1.0)
    subject = tio.Subject(
        volume=tio.ScalarImage(tensor=hu.unsqueeze(0), affine=affine),
        density=tio.ScalarImage(tensor=density.unsqueeze(0), affine=affine),
        mask=None,
    )
    subject.reorient = torch.tensor(
        [[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, -1.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]],
        dtype=torch.float32,
    )
    return subject, hu


class TestXVRLearningAdapter(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.subject, cls.hu = _make_synthetic_hu_subject()
        cls.H = 48
        cls.drr = DRR(cls.subject, sdd=1020.0, height=cls.H, delx=4.0)
        cls.fourier = ContrastDecomposedPoUFVR.from_diffdrr_subject(
            cls.subject,
            grid_blocks=(2, 2, 2),
            block_res=40,
            pad_mult=2,
            use_triton=False,
        )
        cls.lattice = cls.fourier.cache_diffdrr_geometry(cls.drr, cls.H)
        cls.mncc = MultiscaleNormalizedCrossCorrelation2d([None, 9], [0.5, 0.5])
        rot = torch.tensor([[math.radians(180.0), math.radians(8.0), math.radians(-5.0)]], dtype=torch.float32)
        xyz = torch.tensor([[5.0, 720.0, -6.0]], dtype=torch.float32)
        cls.pose_ref = convert(rot, xyz, parameterization="euler_angles", convention="ZXY")

    def _global_ncc_loss(self, pred, target):
        a = pred.flatten(1) - pred.flatten(1).mean(dim=1, keepdim=True)
        b = target.flatten(1) - target.flatten(1).mean(dim=1, keepdim=True)
        return 1.0 - ((a * b).sum(dim=1) / (a.norm(dim=1) * b.norm(dim=1) + 1e-8)).mean()

    def _mncc_loss(self, pred, target):
        p = (pred - pred.min()) / (pred.max() - pred.min() + 1e-6)
        t = (target - target.min()) / (target.max() - target.min() + 1e-6)
        return 1.0 - self.mncc(p, t).mean()

    def test_exact_contrast_basis_identity(self):
        b0, b1, stats = decompose_hu_density_bases(self.hu)
        for c in (1.0, 2.5, 5.0, 7.3, 10.0):
            expected = transform_hu_to_density(self.hu, c)
            reconstructed = (b0 + c * b1) / stats.v_max(c)
            max_err = float((expected - reconstructed).abs().max().item())
            self.assertLess(max_err, 1e-6, f"Contrast decomposition mismatch at c={c}: {max_err}")

    def test_forward_parity_across_contrasts(self):
        for c in (1.0, 4.5, 10.0):
            density_c = transform_hu_to_density(self.hu, c)
            with torch.no_grad():
                img_sp, _, _ = render_xvr_spatial(self.drr, density_c, None, self.pose_ref, n_samples=200)
                img_fv = self.fourier.forward_from_lattice(self.pose_ref.matrix, self.lattice, contrast=c)
            a = img_sp.flatten() - img_sp.mean()
            b = img_fv.flatten() - img_fv.mean()
            ncc = float((a * b).sum() / (a.norm() * b.norm() + 1e-8))
            self.assertGreater(ncc, 0.96, f"Low forward NCC at contrast={c}: {ncc}")

    def test_six_dof_pose_derivatives_match_finite_differences(self):
        c = 5.0
        density_c = transform_hu_to_density(self.hu, c)
        with torch.no_grad():
            target, _, _ = render_xvr_spatial(self.drr, density_c, None, self.pose_ref, n_samples=200)
        pert = convert(
            torch.tensor([[math.radians(12.0), math.radians(-10.0), math.radians(8.0)]], dtype=torch.float32),
            torch.tensor([[12.0, -20.0, -10.0]], dtype=torch.float32),
            parameterization="euler_angles",
            convention="ZXY",
        )
        base_mat = (pert.matrix @ self.pose_ref.matrix).detach()

        def render_fn(mat):
            return self.fourier.forward_from_lattice(mat, self.lattice, contrast=c)

        report = verify_pose_derivatives(
            render_fn, base_mat, target, self._global_ncc_loss, eps_rot=1e-3, eps_trans=1e-1
        )
        self.assertGreater(report["cosine_similarity"], 0.999, f"FD gradient mismatch: {report}")
        self.assertLess(report["max_relative_error"], 0.05, f"FD relative error too high: {report}")
        ga = np.asarray(report["grad_autograd"])
        gf = np.asarray(report["grad_finite_diff"])
        self.assertTrue(np.all(np.sign(ga) == np.sign(gf)), f"Sign mismatch in 6-DoF FD: {report}")

    def test_gradient_direction_aligns_with_spatial_renderer(self):
        c = 3.5
        density_c = transform_hu_to_density(self.hu, c)
        with torch.no_grad():
            target, _, _ = render_xvr_spatial(self.drr, density_c, None, self.pose_ref, n_samples=200)
        pert = convert(
            torch.tensor([[math.radians(12.0), math.radians(-10.0), math.radians(8.0)]], dtype=torch.float32),
            torch.tensor([[12.0, -20.0, -10.0]], dtype=torch.float32),
            parameterization="euler_angles",
            convention="ZXY",
        )
        base_mat = (pert.matrix @ self.pose_ref.matrix).detach()

        def fourier_fn(mat):
            return self.fourier.forward_from_lattice(mat, self.lattice, contrast=c)

        def spatial_fn(mat):
            img, _, _ = render_xvr_spatial(self.drr, density_c, None, RigidTransform(mat), n_samples=200)
            return img

        cmp_ncc = compare_gradient_directions(fourier_fn, spatial_fn, base_mat, target, self._global_ncc_loss)
        self.assertGreater(cmp_ncc["cosine_rotation"], 0.95, f"Global-NCC rotation misalignment: {cmp_ncc}")
        self.assertGreater(cmp_ncc["cosine_translation"], 0.95, f"Global-NCC translation misalignment: {cmp_ncc}")
        self.assertGreater(cmp_ncc["cosine_full_6dof"], 0.95, f"Global-NCC 6-DoF misalignment: {cmp_ncc}")

        cmp_mncc = compare_gradient_directions(fourier_fn, spatial_fn, base_mat, target, self._mncc_loss)
        self.assertGreater(cmp_mncc["cosine_rotation"], 0.80, f"Patch-mNCC rotation misalignment: {cmp_mncc}")
        self.assertGreater(cmp_mncc["cosine_translation"], 0.95, f"Patch-mNCC translation misalignment: {cmp_mncc}")
        self.assertGreater(cmp_mncc["cosine_full_6dof"], 0.80, f"Patch-mNCC 6-DoF misalignment: {cmp_mncc}")

    def test_device_agnostic_cpu_pose_regression_step(self):
        """Verify end-to-end differentiable training step runs on CPU without hardcoded .cuda()."""
        torch.manual_seed(0)
        c = 4.0
        density_c = transform_hu_to_density(self.hu, c)
        with torch.no_grad():
            target, _, keep = render_xvr_spatial(self.drr, density_c, None, self.pose_ref, n_samples=100)
        self.assertTrue(bool(keep.all()))

        # Lightweight CNN regressor predicting 6-DoF pose on CPU
        head = torch.nn.Sequential(
            torch.nn.AdaptiveAvgPool2d((4, 4)),
            torch.nn.Flatten(),
            torch.nn.Linear(16, 6),
        )
        with torch.no_grad():
            head[-1].weight.zero_()
            head[-1].bias.copy_(torch.tensor([math.radians(178.0), 0.05, -0.04, 0.002, 0.71, -0.003]))

        out = head(target)
        pred_pose = convert(out[:, :3], out[:, 3:] * 1000.0, parameterization="euler_angles", convention="ZXY")
        pred_img = self.fourier.forward_from_lattice(pred_pose.matrix, self.lattice, contrast=c)
        geo = DoubleGeodesicSE3(1020.0)
        _, _, dgeo = geo(self.pose_ref, pred_pose)
        loss = self._mncc_loss(pred_img, target) + 1e-2 * dgeo.mean()
        loss.backward()
        self.assertIsNotNone(head[-1].weight.grad)
        self.assertTrue(torch.isfinite(head[-1].weight.grad).all())

    def test_sign_aware_affine_and_rectangular_detector(self):
        """Verify LAS-style positive-Y affine (like Ljubljana 3D-RA) and rectangular (H, W) detector parity."""
        from src.fvr.cone_beam_fvr import PerspectiveSlabFVR

        nz, ny, nx = 32, 32, 32
        hu = torch.full((nz, ny, nx), -1000.0, dtype=torch.float32)
        hu[8:24, 10:22, 12:20] = 50.0
        hu[10:20, 14:24, 14:19] = 900.0  # asymmetric off-center vessel/bone block
        spacing = 2.0
        # Mixed affine signs: [-spacing, +spacing, +spacing] like Ljubljana
        affine = np.diag([-spacing, +spacing, +spacing, 1.0]).astype(np.float64)
        affine[:3, 3] = [spacing * (nx - 1) / 2.0, -spacing * (ny - 1) / 2.0, -spacing * (nz - 1) / 2.0]
        density = transform_hu_to_density(hu, 1.0)
        subj = tio.Subject(
            volume=tio.ScalarImage(tensor=hu.unsqueeze(0), affine=affine),
            density=tio.ScalarImage(tensor=density.unsqueeze(0), affine=affine),
            mask=None,
        )
        subj.reorient = torch.tensor(
            [[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, -1.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]],
            dtype=torch.float32,
        )
        H, W = 36, 48  # rectangular detector
        drr = DRR(subj, sdd=1200.0, height=H, width=W, delx=4.0, dely=4.0, x0=10.0, y0=-4.0, reverse_x_axis=False)
        pou = PerspectiveSlabFVR.from_diffdrr_subject(subj, grid_blocks=(2, 2, 2), block_res=32, use_triton=False)
        lat = pou.cache_diffdrr_geometry(drr, (H, W))
        pose = convert(
            torch.tensor([[math.radians(10.0), math.radians(-5.0), math.radians(3.0)]]),
            torch.tensor([[10.0, 720.0, -5.0]]),
            parameterization="euler_angles",
            convention="ZXY",
        )
        with torch.no_grad():
            im_drr = drr(pose)
            im_pou = pou._forward_from_lattice(pose.matrix, lat)
        self.assertEqual(tuple(im_pou.shape), (1, 1, H, W))
        a, b = im_drr.flatten() - im_drr.mean(), im_pou.flatten() - im_pou.mean()
        ncc = float((a * b).sum() / (a.norm() * b.norm() + 1e-8))
        self.assertGreater(ncc, 0.94, f"Rectangular LAS-affine parity failed: NCC={ncc}")

    def test_combined_spectrum_vs_direct_render_fp32_bf16_and_domain_guards(self):
        """Verify two-basis spectral combination matches direct PoU-FVR in FP32 & BF16, and guards degenerate inputs."""
        from src.fvr.cone_beam_fvr import PerspectiveSlabFVR

        # Degenerate domain guards: empty soft-tissue and constant zero-range volumes
        with self.assertRaises(ValueError):
            decompose_hu_density_bases(torch.full((8, 8, 8), -1000.0))
        with self.assertRaises(ValueError):
            decompose_hu_density_bases(torch.full((8, 8, 8), 50.0))

        # Bone-absent fallback (soft tissue only -> V(c) = max_soft > 0)
        soft_only = torch.linspace(-100.0, 200.0, 8 * 8 * 8).reshape(8, 8, 8)
        b0_s, b1_s, st_s = decompose_hu_density_bases(soft_only)
        self.assertFalse(st_s.has_bone)
        self.assertAlmostEqual(st_s.v_max(5.0), st_s.max_soft, places=6)
        self.assertEqual(float(b1_s.abs().max().item()), 0.0)

        # Combined-spectrum render vs direct single-volume PoU-FVR render across c in {1, 5, 10}
        for dt, tol in ((torch.float32, 1e-5), (torch.bfloat16, 5e-3)):
            cd = ContrastDecomposedPoUFVR.from_diffdrr_subject(
                self.subject, grid_blocks=(2, 2, 2), block_res=40, pad_mult=2, use_triton=False
            )
            cd.to_precision(dt)
            lat_cd = cd.cache_diffdrr_geometry(self.drr, self.H)
            for c in (1.0, 5.0, 10.0):
                dens = transform_hu_to_density(self.hu, c)
                subj_c = tio.Subject(
                    volume=self.subject.volume,
                    density=tio.ScalarImage(tensor=dens.unsqueeze(0), affine=self.subject.volume.affine),
                    mask=None,
                )
                subj_c.reorient = self.subject.reorient
                direct = PerspectiveSlabFVR.from_diffdrr_subject(
                    subj_c, grid_blocks=(2, 2, 2), block_res=40, pad_mult=2, dtype=torch.float32, use_triton=False
                )
                lat_dir = direct.cache_diffdrr_geometry(self.drr, self.H)
                with torch.no_grad():
                    im_cd = cd.forward_from_lattice(self.pose_ref.matrix, lat_cd, contrast=c).float()
                    im_dir = direct._forward_from_lattice(self.pose_ref.matrix, lat_dir).float()
                rel = float((im_cd - im_dir).abs().max() / im_dir.abs().max().clamp_min(1e-12))
                self.assertLess(rel, tol, f"Spectral combination error too high ({dt}, c={c}): {rel}")


if __name__ == "__main__":
    unittest.main()
