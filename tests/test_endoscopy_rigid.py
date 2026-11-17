"""Behavior-lock tests for calibrated rigid 3D liver-to-2D laparoscopic registration."""
import sys
import time
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.fvr.endoscopy_rigid import (
    LaparoscopeIntrinsics,
    build_synthetic_liver_fixture,
    compose_se3,
    compute_polyline_hausdorff_px,
    evaluate_p2ilf_metrics,
    optimize_rigid_curve_baseline,
    project_points,
    render_visible_depth_and_silhouette,
    so3_exp,
)


def _independent_numpy_project(pts_obj, R, t, fx, fy, cx, cy, k1=0.0, k2=0.0, k3=0.0, scale=1.0):
    cam = pts_obj @ R.T + t[None, :]
    if np.any(cam[:, 2] <= 1.0):
        raise ValueError("Point behind camera")
    xn = cam[:, 0] / cam[:, 2]
    yn = cam[:, 1] / cam[:, 2]
    r2 = xn * xn + yn * yn
    dist = 1.0 + k1 * r2 + k2 * (r2 ** 2) + k3 * (r2 ** 3)
    u = scale * (fx * xn * dist + cx)
    v = scale * (fy * yn * dist + cy)
    return np.stack([u, v], axis=-1), cam[:, 2]


class EndoscopyRigidTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.intrinsics = LaparoscopeIntrinsics.p2ilf_default(scale=0.2)
        cls.fixture = build_synthetic_liver_fixture(seed=2026)

    def test_exact_se3_composition_and_pinhole_distortion_parity(self):
        # covers: R1
        p1 = torch.tensor([0.21, -0.17, 0.33, 12.0, -7.5, 195.0], dtype=torch.float64)
        p2 = torch.tensor([-0.14, 0.25, -0.09, -6.0, 9.0, 15.0], dtype=torch.float64)
        composed = compose_se3(p2, p1)

        pts = torch.tensor(self.fixture["ridge_3d"][:10], dtype=torch.float64)
        R1 = so3_exp(p1[:3]).numpy()
        R2 = so3_exp(p2[:3]).numpy()
        R_ref = R2 @ R1
        t_ref = R2 @ p1[3:].numpy() + p2[3:].numpy()

        uv_torch, depth_torch = project_points(
            pts, composed, self.intrinsics, apply_distortion=True, validate_finite=True
        )
        uv_np, depth_np = _independent_numpy_project(
            pts.numpy(),
            R_ref,
            t_ref,
            fx=self.intrinsics.fx,
            fy=self.intrinsics.fy,
            cx=self.intrinsics.cx,
            cy=self.intrinsics.cy,
            k1=self.intrinsics.k1,
            k2=self.intrinsics.k2,
            k3=self.intrinsics.k3,
            scale=self.intrinsics.scale,
        )
        np.testing.assert_allclose(uv_torch.detach().numpy(), uv_np, atol=1e-4, rtol=1e-6)
        np.testing.assert_allclose(depth_torch.detach().numpy(), depth_np, atol=1e-4, rtol=1e-6)

        # Negative Z depth and invalid intrinsics must fail closed.
        with self.assertRaises(ValueError):
            project_points(
                torch.tensor([[0.0, 0.0, -5.0]], dtype=torch.float64),
                torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, -10.0], dtype=torch.float64),
                self.intrinsics,
            )
        with self.assertRaises(ValueError):
            LaparoscopeIntrinsics(width=1920, height=1080, fx=-100.0, fy=952.0, cx=960.0, cy=540.0)

    def test_first_surface_zbuffer_and_occlusion_culling(self):
        # covers: R2
        pose = torch.tensor([0.15, -0.20, 0.10, 4.0, -3.0, 220.0], dtype=torch.float32)
        vis = render_visible_depth_and_silhouette(
            self.fixture["vertices"],
            self.fixture["faces"],
            pose,
            self.intrinsics.with_scale(0.1),
            curve_points={
                "ridge": self.fixture["ridge_3d"],
                "ligament": self.fixture["ligament_3d"],
                "dorsal_hidden": self.fixture["dorsal_hidden_3d"],
            },
        )
        self.assertGreater(int(vis["front_faces"].sum()), 50)
        self.assertGreater(len(vis["silhouette_midpoints_3d"]), 20)
        self.assertGreater(float(vis["curve_visibility"]["ligament"].mean()), 0.70)
        self.assertLess(float(vis["curve_visibility"]["dorsal_hidden"].mean()), 0.25)

    def test_autograd_6dof_gradients_and_hausdorff_rpe(self):
        # covers: R3
        pose_gt = torch.tensor([0.12, -0.18, 0.08, 6.0, -4.0, 215.0], dtype=torch.float64)
        intr = self.intrinsics.with_scale(0.2)
        vis_gt = render_visible_depth_and_silhouette(
            self.fixture["vertices"],
            self.fixture["faces"],
            pose_gt.float(),
            intr,
            curve_points={"ridge": self.fixture["ridge_3d"], "ligament": self.fixture["ligament_3d"]},
        )

        # Evaluate Hausdorff identity + shifted discrepancy cleanly.
        gt_ridge_uv = vis_gt["projected_curves_fullpx"]["ridge"][vis_gt["curve_visibility"]["ridge"]]
        hd_self = compute_polyline_hausdorff_px(gt_ridge_uv, gt_ridge_uv)
        hd_shift = compute_polyline_hausdorff_px(gt_ridge_uv + np.array([[5.0, 0.0]]), gt_ridge_uv)
        self.assertLess(hd_self, 0.1)
        self.assertAlmostEqual(hd_shift, 5.0, delta=0.15)

        # Finite-difference check on continuous projected distance loss away from visibility flips.
        pose = (pose_gt + torch.tensor([0.05, -0.04, 0.03, 3.0, -2.5, 4.0], dtype=torch.float64)).requires_grad_(True)
        vis_eval = render_visible_depth_and_silhouette(
            self.fixture["vertices"],
            self.fixture["faces"],
            pose.detach().float(),
            intr,
            curve_points={"ridge": self.fixture["ridge_3d"], "ligament": self.fixture["ligament_3d"]},
        )
        dt_maps = vis_gt["distance_fields"]
        weights = {"ligament": 5.0, "ridge": 1.0}
        pts_dict = {
            "ligament": torch.tensor(self.fixture["ligament_3d"][vis_eval["curve_visibility"]["ligament"]], dtype=torch.float64),
            "ridge": torch.tensor(self.fixture["ridge_3d"][vis_eval["curve_visibility"]["ridge"]], dtype=torch.float64),
        }

        def curve_loss(p):
            total = p.new_zeros(())
            H_w, W_w = intr.scaled_shape()
            for name, pts in pts_dict.items():
                uv, _ = project_points(pts, p, intr)
                gx = 2.0 * uv[:, 0] / max(1.0, W_w - 1.0) - 1.0
                gy = 2.0 * uv[:, 1] / max(1.0, H_w - 1.0) - 1.0
                grid = torch.stack([gx, gy], dim=-1).view(1, 1, -1, 2)
                dt_tensor = torch.from_numpy(dt_maps[name]).to(dtype=torch.float64)[None, None]
                sampled = torch.nn.functional.grid_sample(
                    dt_tensor, grid, align_corners=True, padding_mode="border"
                )
                total = total + weights[name] * sampled.mean()
            return total

        loss_val = curve_loss(pose)
        grad_auto = torch.autograd.grad(loss_val, pose)[0].detach().numpy()
        grad_fd = np.zeros(6, dtype=np.float64)
        for ax in range(6):
            eps = 1e-4 if ax < 3 else 1e-2
            p_plus = pose.detach().clone()
            p_minus = pose.detach().clone()
            p_plus[ax] += eps
            p_minus[ax] -= eps
            grad_fd[ax] = float((curve_loss(p_plus) - curve_loss(p_minus)) / (2.0 * eps))
        rel_err = np.linalg.norm(grad_auto - grad_fd) / max(1e-8, np.linalg.norm(grad_fd))
        self.assertLess(rel_err, 0.02)

    def test_known_pose_recovery_from_perturbation(self):
        # covers: R4
        pose_gt = np.array([0.14, -0.18, 0.09, 8.0, -6.0, 225.0], dtype=np.float32)
        intr = self.intrinsics.with_scale(0.2)
        target = render_visible_depth_and_silhouette(
            self.fixture["vertices"],
            self.fixture["faces"],
            torch.from_numpy(pose_gt),
            intr,
            curve_points={"ridge": self.fixture["ridge_3d"], "ligament": self.fixture["ligament_3d"]},
        )

        # Perturb ~11 deg rotation, ~18 mm translation in camera space.
        delta = np.array([-0.14, 0.11, -0.10, -10.0, 12.0, -9.0], dtype=np.float32)
        init_pose = pose_gt + delta

        t0 = time.perf_counter()
        result = optimize_rigid_curve_baseline(
            vertices=self.fixture["vertices"],
            faces=self.fixture["faces"],
            ridge_3d=self.fixture["ridge_3d"],
            ligament_3d=self.fixture["ligament_3d"],
            target_curves_fullpx=target["projected_curves_fullpx"],
            target_visibility=target["curve_visibility"],
            target_silhouette_uv_fullpx=target["silhouette_uv_fullpx"],
            intrinsics=intr,
            init_poses=init_pose[None, :],
            n_iters=140,
            lr=0.04,
            seed=0,
        )
        elapsed = time.perf_counter() - t0
        self.assertLess(elapsed, 25.0)

        metrics = evaluate_p2ilf_metrics(
            pose_est=result["best_pose"],
            pose_gt=pose_gt,
            heldout_points_mm=self.fixture["heldout_3d"],
            ridge_3d=self.fixture["ridge_3d"],
            ligament_3d=self.fixture["ligament_3d"],
            target_curves_fullpx=target["projected_curves_fullpx"],
            target_visibility=target["curve_visibility"],
            intrinsics=self.intrinsics.with_scale(1.0),
        )
        self.assertLess(metrics["heldout_tre_mm"], 2.0)
        self.assertLess(metrics["mean_rpe_px"], 5.0)


if __name__ == "__main__":
    unittest.main()
