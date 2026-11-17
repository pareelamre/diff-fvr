"""Behavior-lock tests for Phase 3 geometric vs spectral screening arms."""
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.fvr.endoscopy_rigid import (
    LaparoscopeIntrinsics,
    build_synthetic_liver_fixture,
    render_visible_depth_and_silhouette,
)
from src.fvr.endoscopy_screening import (
    screen_candidates_geometric_edt,
    screen_candidates_geometric_grid,
    screen_candidates_spectral_fft,
)


class EndoscopyScreeningTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.intrinsics = LaparoscopeIntrinsics.p2ilf_default(scale=0.1)
        cls.fixture = build_synthetic_liver_fixture(seed=77)
        cls.pose_gt = np.array([0.15, -0.12, 0.08, 25.0, -20.0, 225.0], dtype=np.float32)
        cls.target = render_visible_depth_and_silhouette(
            cls.fixture["vertices"],
            cls.fixture["faces"],
            torch.from_numpy(cls.pose_gt),
            cls.intrinsics,
            curve_points={"ridge": cls.fixture["ridge_3d"], "ligament": cls.fixture["ligament_3d"]},
        )

    def test_spectral_shift_recovers_large_translation(self):
        # covers: R1
        # Candidate has exact (omega, tz) but zeroed in-plane (tx=0, ty=0) -> 32 mm offset.
        cand = np.array([[0.15, -0.12, 0.08, 0.0, 0.0, 225.0]], dtype=np.float32)
        res = screen_candidates_spectral_fft(
            candidate_poses=cand,
            vertices=self.fixture["vertices"],
            faces=self.fixture["faces"],
            ridge_3d=self.fixture["ridge_3d"],
            ligament_3d=self.fixture["ligament_3d"],
            target_curves_fullpx=self.target["projected_curves_fullpx"],
            target_visibility=self.target["curve_visibility"],
            target_silhouette_uv_fullpx=self.target["silhouette_uv_fullpx"],
            intrinsics=self.intrinsics,
            top_k=1,
            sigma_px=3.0,
        )
        est = res["selected_poses"][0]
        err_xy = float(np.linalg.norm(est[3:5] - self.pose_gt[3:5]))
        self.assertLess(err_xy, 10.0)
        self.assertGreater(res["prep_time_s"] + res["screen_time_s"], 0.0)

    def test_arm_b_and_c_screening_contracts(self):
        # covers: R2
        rng = np.random.default_rng(123)
        B = 16
        cands = np.repeat(self.pose_gt[None, :], B, axis=0)
        cands[:, :3] += rng.uniform(-0.45, 0.45, size=(B, 3)).astype(np.float32)
        cands[:, 3:5] += rng.uniform(-25.0, 25.0, size=(B, 2)).astype(np.float32)
        cands[:, 5] += rng.uniform(-20.0, 20.0, size=(B,)).astype(np.float32)

        res_b = screen_candidates_geometric_edt(
            candidate_poses=cands,
            vertices=self.fixture["vertices"],
            faces=self.fixture["faces"],
            ridge_3d=self.fixture["ridge_3d"],
            ligament_3d=self.fixture["ligament_3d"],
            target_curves_fullpx=self.target["projected_curves_fullpx"],
            target_visibility=self.target["curve_visibility"],
            target_silhouette_uv_fullpx=self.target["silhouette_uv_fullpx"],
            intrinsics=self.intrinsics,
            top_k=3,
            use_ligament_centroid_shift=True,
        )
        res_bg = screen_candidates_geometric_grid(
            candidate_poses=cands,
            vertices=self.fixture["vertices"],
            faces=self.fixture["faces"],
            ridge_3d=self.fixture["ridge_3d"],
            ligament_3d=self.fixture["ligament_3d"],
            target_curves_fullpx=self.target["projected_curves_fullpx"],
            target_visibility=self.target["curve_visibility"],
            target_silhouette_uv_fullpx=self.target["silhouette_uv_fullpx"],
            intrinsics=self.intrinsics,
            top_k=3,
        )
        res_c = screen_candidates_spectral_fft(
            candidate_poses=cands,
            vertices=self.fixture["vertices"],
            faces=self.fixture["faces"],
            ridge_3d=self.fixture["ridge_3d"],
            ligament_3d=self.fixture["ligament_3d"],
            target_curves_fullpx=self.target["projected_curves_fullpx"],
            target_visibility=self.target["curve_visibility"],
            target_silhouette_uv_fullpx=self.target["silhouette_uv_fullpx"],
            intrinsics=self.intrinsics,
            top_k=3,
        )
        for res in (res_b, res_bg, res_c):
            self.assertEqual(res["selected_poses"].shape, (3, 6))
            self.assertTrue(np.isfinite(res["selected_poses"]).all())
            self.assertGreater(res["screen_time_s"], 0.0)
            self.assertGreaterEqual(res["prep_time_s"], 0.0)

    def test_exp34_pilot_smoke(self):
        # covers: R3
        import csv
        import json
        import tempfile
        from types import SimpleNamespace
        from experiments.exp34_endoscopy_screening_pilot import run_pilot

        with tempfile.TemporaryDirectory() as tmp:
            args = SimpleNamespace(smoke=True, overwrite=True, output_dir=tmp)
            run_pilot(args)
            csv_path = Path(tmp) / "exp34_pilot_cases.csv"
            sum_path = Path(tmp) / "exp34_pilot_summary.json"
            self.assertTrue(csv_path.exists())
            self.assertTrue(sum_path.exists())
            with csv_path.open(encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 20)  # 2 patients x 2 tiers x 5 arms
            for r in rows:
                self.assertEqual(r["target_source"], "synthetic_p2ilf_calibrated")
                self.assertGreater(float(r["peak_tree_rss_mb"]), 0.0)
                tot = float(r["total_time_s"])
                comp = float(r["prep_time_s"]) + float(r["screen_time_s"]) + float(r["refine_time_s"])
                self.assertAlmostEqual(tot, comp, places=2)
            summary = json.loads(sum_path.read_text(encoding="utf-8"))
            self.assertEqual(summary["clinical_validation"], False)


if __name__ == "__main__":
    unittest.main()
