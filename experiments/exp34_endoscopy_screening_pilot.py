"""
Phase 3 & 4 Controlled Multi-Patient Synthetic Screening Pilot:
Arm A_full / Arm A_matched (Multi-start Differential Curve Reference)
vs. Arm B_geo (Geometric EDT + Ligament Centroid Screen + Refinement)
vs. Arm C_spec (Band-limited 2D FFT Shift-Marginalized Screen + Refinement)

Evaluates candidate retention, held-out 3D TRE (mm), official P2ILF Hausdorff RPE (px),
failure rates, complete wall-time (prep + screen + refine), and host RSS telemetry.
"""

import argparse
import csv
import json
import math
import os
from pathlib import Path
import sys
import threading
import time
from typing import Dict, List, Tuple

import numpy as np
import psutil
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.process_resources import ResourceAccumulator
from src.fvr.endoscopy_rigid import (
    LaparoscopeIntrinsics,
    build_synthetic_liver_fixture,
    evaluate_p2ilf_metrics,
    optimize_rigid_curve_baseline,
    render_visible_depth_and_silhouette,
    so3_exp,
    so3_log,
)
from src.fvr.endoscopy_screening import (
    screen_candidates_geometric_edt,
    screen_candidates_geometric_grid,
    screen_candidates_spectral_fft,
)


def _tree_rss_bytes(proc: psutil.Process) -> int:
    total = proc.memory_info().rss
    for child in proc.children(recursive=True):
        try:
            total += child.memory_info().rss
        except psutil.Error:
            pass
    return int(total)


def _measure_arm(fn):
    """Run `fn()` while sampling contemporaneous process-tree RSS cleanly."""
    proc = psutil.Process(os.getpid())
    acc = ResourceAccumulator(interval_s=0.05)
    stop = threading.Event()

    def _poll():
        while not stop.is_set():
            rss = _tree_rss_bytes(proc)
            acc.add(time.monotonic(), rss, rss, None)
            stop.wait(0.05)

    t = threading.Thread(target=_poll, daemon=True)
    t0 = time.monotonic()
    acc.add(t0, _tree_rss_bytes(proc), _tree_rss_bytes(proc), None)
    t.start()
    try:
        out = fn()
    finally:
        stop.set()
        t.join(timeout=1.0)
        t1 = time.monotonic()
        acc.add(t1, _tree_rss_bytes(proc), _tree_rss_bytes(proc), None)
    res_report = acc.report(max(1e-6, t1 - t0), 0, gpu_required=False, max_gap_s=1.0)
    return out, res_report


def _pose_distance_deg_mm(cands: np.ndarray, pose_gt: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    R_gt = so3_exp(torch.from_numpy(pose_gt[:3]).double())
    ang_deg = np.zeros(len(cands), dtype=np.float64)
    for i, c in enumerate(cands):
        R_c = so3_exp(torch.from_numpy(c[:3]).double())
        ang_rad = float(so3_log(R_c @ R_gt.T).norm())
        ang_deg[i] = math.degrees(ang_rad)
    trans_mm = np.linalg.norm(cands[:, 3:6] - pose_gt[None, 3:6], axis=1)
    return ang_deg, trans_mm


def _generate_case_problem(
    patient_id: int, tier: str, intrinsics_eval: LaparoscopeIntrinsics
) -> Dict[str, object]:
    """Construct patient-specific synthetic liver, GT pose, target curves, and B=24 candidates."""
    rng = np.random.default_rng(10000 + patient_id * 100 + sum(ord(c) for c in tier))
    fixture = build_synthetic_liver_fixture(seed=patient_id, vary_morphology=True)

    # Nominal camera-to-liver GT pose in physical mm.
    base_omega = rng.uniform([-0.22, -0.25, -0.18], [0.22, 0.25, 0.18]).astype(np.float32)
    if tier == "T2_large_shift_occluded_ligament":
        # Push liver markedly off-center and crop left side covering ligament.
        base_t = np.array([rng.choice([-38.0, 38.0]), rng.uniform(-28.0, 28.0), rng.uniform(210.0, 250.0)], dtype=np.float32)
        crop = (0.38, 0.96, 0.04, 0.96) if base_t[0] > 0 else (0.04, 0.62, 0.04, 0.96)
    elif tier == "T3_noise_truncated":
        base_t = np.array([rng.uniform(-16.0, 16.0), rng.uniform(-14.0, 14.0), rng.uniform(205.0, 245.0)], dtype=np.float32)
        crop = (0.04, 0.72, 0.04, 0.96)
    else:
        base_t = np.array([rng.uniform(-14.0, 14.0), rng.uniform(-12.0, 12.0), rng.uniform(205.0, 245.0)], dtype=np.float32)
        crop = None

    pose_gt = np.concatenate([base_omega, base_t]).astype(np.float32)

    ridge_tgt_pts = fixture["ridge_3d"].copy()
    lig_tgt_pts = fixture["ligament_3d"].copy()
    verts_tgt = fixture["vertices"].copy()
    if tier == "T4_soft_deform_stress":
        # Smooth low-order pneumoperitoneum warp (~4.5 mm RMS) on target curves only (model remains rigid!).
        def _warp(pts):
            dx = 4.0 * np.sin(pts[:, 1] / 55.0)
            dy = 3.5 * np.cos(pts[:, 0] / 65.0)
            dz = 4.5 * np.sin((pts[:, 0] + pts[:, 1]) / 70.0)
            return (pts + np.stack([dx, dy, dz], axis=-1)).astype(np.float32)
        verts_tgt = _warp(verts_tgt)
        ridge_tgt_pts = _warp(ridge_tgt_pts)
        lig_tgt_pts = _warp(lig_tgt_pts)

    target = render_visible_depth_and_silhouette(
        verts_tgt,
        fixture["faces"],
        torch.from_numpy(pose_gt),
        intrinsics_eval,
        curve_points={"ridge": ridge_tgt_pts, "ligament": lig_tgt_pts},
        crop_box_frac=crop,
    )

    curves_full = {k: v.copy() for k, v in target["projected_curves_fullpx"].items()}
    vis_full = {k: v.copy() for k, v in target["curve_visibility"].items()}
    sil_full = target["silhouette_uv_fullpx"].copy()

    if tier == "T2_large_shift_occluded_ligament":
        # Explicitly simulate missing ligament detector/visibility due to instrument or blood occlusion.
        vis_full["ligament"][:] = False

    if tier == "T3_noise_truncated":
        # Add realistic 2D curve annotation jitter (6 px std at 1080p) on observed pixels.
        for k in curves_full:
            curves_full[k] = curves_full[k] + rng.normal(0.0, 6.0, size=curves_full[k].shape).astype(np.float32)
        if len(sil_full) > 0:
            sil_full = sil_full + rng.normal(0.0, 6.0, size=sil_full.shape).astype(np.float32)

    # Identical candidate pool (B=16): wide rotational spread +/-40 deg, +/-35 mm XY, +/-25 mm Z.
    B = 16
    cands = np.zeros((B, 6), dtype=np.float32)
    for b in range(B):
        d_omega = rng.uniform(-0.70, 0.70, size=3).astype(np.float32)
        d_xy = rng.uniform(-35.0, 35.0, size=2).astype(np.float32)
        d_z = float(rng.uniform(-25.0, 25.0))
        cands[b, :3] = pose_gt[:3] + d_omega
        cands[b, 3:5] = pose_gt[3:5] + d_xy
        cands[b, 5] = float(np.clip(pose_gt[5] + d_z, 130.0, 310.0))

    return {
        "patient_id": patient_id,
        "split": "dev" if patient_id <= 103 else "heldout",
        "tier": tier,
        "fixture": fixture,
        "pose_gt": pose_gt,
        "curves_full": curves_full,
        "vis_full": vis_full,
        "sil_full": sil_full,
        "candidates": cands,
    }


def run_pilot(args):
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "exp34_pilot_cases.csv"
    summary_path = out_dir / "exp34_pilot_summary.json"

    intr_full = LaparoscopeIntrinsics.p2ilf_default(scale=1.0)
    intr_screen = intr_full.with_scale(0.1)   # 192 x 108 coarse screening
    intr_refine = intr_full.with_scale(0.2)   # 384 x 216 refinement (1/5 scale matching Team NCT)

    patients = [101, 102] if args.smoke else [101, 102, 103, 104, 105]
    tiers = (
        ["T1_standard", "T2_large_shift_occluded_ligament"]
        if args.smoke
        else ["T1_standard", "T2_large_shift_occluded_ligament", "T3_noise_truncated", "T4_soft_deform_stress"]
    )
    n_iters = 50 if args.smoke else 140
    top_k = 2 if args.smoke else 3

    existing_keys = set()
    rows: List[Dict[str, object]] = []
    if csv_path.exists() and not args.overwrite:
        with csv_path.open("r", newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                rows.append(r)
                existing_keys.add((int(r["patient_id"]), r["tier"], r["arm"]))

    fieldnames = [
        "patient_id", "split", "tier", "arm", "target_source",
        "pool_size", "refined_k", "prep_time_s", "screen_time_s",
        "refine_time_s", "total_time_s", "peak_tree_rss_mb",
        "retained_lt25deg_25mm", "ridge_hd_px", "ligament_hd_px",
        "mean_rpe_px", "heldout_tre_mm", "success_lt5mm", "success_lt2mm",
    ]

    for pid in patients:
        for tier in tiers:
            prob = _generate_case_problem(pid, tier, intr_refine)
            fx = prob["fixture"]
            cands = prob["candidates"]
            pose_gt = prob["pose_gt"]

            def _record(arm_name: str, prep_s: float, scr_s: float, selected: np.ndarray, ref_out: Dict, res_rep: Dict):
                best_pose = ref_out["best_pose"]
                ref_s = float(ref_out["wall_time_s"])
                tot_s = float(prep_s + scr_s + ref_s)
                metrics = evaluate_p2ilf_metrics(
                    pose_est=best_pose,
                    pose_gt=pose_gt,
                    heldout_points_mm=fx["heldout_3d"],
                    ridge_3d=fx["ridge_3d"],
                    ligament_3d=fx["ligament_3d"],
                    target_curves_fullpx=prob["curves_full"],
                    target_visibility=prob["vis_full"],
                    intrinsics=intr_full,
                )
                ang_d, tr_d = _pose_distance_deg_mm(selected, pose_gt)
                retained = int(np.any((ang_d <= 25.0) & (tr_d <= 25.0)))
                tre = metrics["heldout_tre_mm"]
                rss_mb = float(res_rep["peak_tree_rss_bytes"]) / (1024.0 * 1024.0)
                row = {
                    "patient_id": pid,
                    "split": prob["split"],
                    "tier": tier,
                    "arm": arm_name,
                    "target_source": "synthetic_p2ilf_calibrated",
                    "pool_size": len(cands),
                    "refined_k": len(selected),
                    "prep_time_s": round(prep_s, 4),
                    "screen_time_s": round(scr_s, 4),
                    "refine_time_s": round(ref_s, 4),
                    "total_time_s": round(tot_s, 4),
                    "peak_tree_rss_mb": round(rss_mb, 2),
                    "retained_lt25deg_25mm": retained,
                    "ridge_hd_px": round(metrics["ridge_hd_px"], 2) if math.isfinite(metrics["ridge_hd_px"]) else "nan",
                    "ligament_hd_px": round(metrics["ligament_hd_px"], 2) if math.isfinite(metrics["ligament_hd_px"]) else "nan",
                    "mean_rpe_px": round(metrics["mean_rpe_px"], 2),
                    "heldout_tre_mm": round(tre, 3),
                    "success_lt5mm": int(tre < 5.0),
                    "success_lt2mm": int(tre < 2.0),
                }
                rows.append(row)
                write_header = not csv_path.exists()
                with csv_path.open("a", newline="", encoding="utf-8") as f:
                    w = csv.DictWriter(f, fieldnames=fieldnames)
                    if write_header:
                        w.writeheader()
                    w.writerow(row)
                print(
                    f"[P{pid} {tier:30s} {arm_name:11s}] "
                    f"tot={tot_s:5.2f}s (scr={scr_s:5.3f}s) TRE={tre:5.2f}mm RPE={metrics['mean_rpe_px']:5.1f}px RSS={rss_mb:5.0f}MB"
                )

            # Arm A_matched: first top_k unscreened random starts from same pool
            if (pid, tier, "ArmA_matched") not in existing_keys:
                sel_am = cands[:top_k]
                ref_am, rep_am = _measure_arm(
                    lambda: optimize_rigid_curve_baseline(
                        fx["vertices"], fx["faces"], fx["ridge_3d"], fx["ligament_3d"],
                        prob["curves_full"], prob["vis_full"], prob["sil_full"],
                        intr_refine, sel_am, n_iters=n_iters, lr=0.04, seed=pid,
                    )
                )
                _record("ArmA_matched", 0.0, 0.0, sel_am, ref_am, rep_am)

            # Arm A_full: all B starts refined (unscreened oracle reference ceiling; skipped in --smoke for speed or B=6)
            pool_full = cands[:8] if args.smoke else cands
            if (pid, tier, "ArmA_full") not in existing_keys:
                ref_af, rep_af = _measure_arm(
                    lambda: optimize_rigid_curve_baseline(
                        fx["vertices"], fx["faces"], fx["ridge_3d"], fx["ligament_3d"],
                        prob["curves_full"], prob["vis_full"], prob["sil_full"],
                        intr_refine, pool_full, n_iters=n_iters, lr=0.04, seed=pid,
                    )
                )
                _record("ArmA_full", 0.0, 0.0, pool_full, ref_af, rep_af)

            # Arm B_geo: Geometric EDT + Ligament Centroid Screen -> top_k refinement
            if (pid, tier, "ArmB_geo") not in existing_keys:
                def _run_b():
                    sb = screen_candidates_geometric_edt(
                        cands, fx["vertices"], fx["faces"], fx["ridge_3d"], fx["ligament_3d"],
                        prob["curves_full"], prob["vis_full"], prob["sil_full"],
                        intr_screen, top_k=top_k, use_ligament_centroid_shift=True,
                    )
                    rb = optimize_rigid_curve_baseline(
                        fx["vertices"], fx["faces"], fx["ridge_3d"], fx["ligament_3d"],
                        prob["curves_full"], prob["vis_full"], prob["sil_full"],
                        intr_refine, sb["selected_poses"], n_iters=n_iters, lr=0.04, seed=pid,
                    )
                    return sb, rb
                (sb, rb), rep_b = _measure_arm(_run_b)
                _record("ArmB_geo", sb["prep_time_s"], sb["screen_time_s"], sb["selected_poses"], rb, rep_b)

            # Arm B_grid: Strong 5x5 Translation Grid Geometric EDT Screen -> top_k refinement
            if (pid, tier, "ArmB_grid") not in existing_keys:
                def _run_bg():
                    sbg = screen_candidates_geometric_grid(
                        cands, fx["vertices"], fx["faces"], fx["ridge_3d"], fx["ligament_3d"],
                        prob["curves_full"], prob["vis_full"], prob["sil_full"],
                        intr_screen, top_k=top_k,
                    )
                    rbg = optimize_rigid_curve_baseline(
                        fx["vertices"], fx["faces"], fx["ridge_3d"], fx["ligament_3d"],
                        prob["curves_full"], prob["vis_full"], prob["sil_full"],
                        intr_refine, sbg["selected_poses"], n_iters=n_iters, lr=0.04, seed=pid,
                    )
                    return sbg, rbg
                (sbg, rbg), rep_bg = _measure_arm(_run_bg)
                _record("ArmB_grid", sbg["prep_time_s"], sbg["screen_time_s"], sbg["selected_poses"], rbg, rep_bg)

            # Arm C_spec: Spectral 2D FFT Shift-Marginalized Screen -> top_k refinement
            if (pid, tier, "ArmC_spec") not in existing_keys:
                def _run_c():
                    sc = screen_candidates_spectral_fft(
                        cands, fx["vertices"], fx["faces"], fx["ridge_3d"], fx["ligament_3d"],
                        prob["curves_full"], prob["vis_full"], prob["sil_full"],
                        intr_screen, top_k=top_k, sigma_px=3.0,
                    )
                    rc = optimize_rigid_curve_baseline(
                        fx["vertices"], fx["faces"], fx["ridge_3d"], fx["ligament_3d"],
                        prob["curves_full"], prob["vis_full"], prob["sil_full"],
                        intr_refine, sc["selected_poses"], n_iters=n_iters, lr=0.04, seed=pid,
                    )
                    return sc, rc
                (sc, rc), rep_c = _measure_arm(_run_c)
                _record("ArmC_spec", sc["prep_time_s"], sc["screen_time_s"], sc["selected_poses"], rc, rep_c)

    # Aggregate patient-level and arm-level summary honestly.
    summary: Dict[str, object] = {
        "target_source": "synthetic_p2ilf_calibrated",
        "clinical_validation": False,
        "arms": {},
        "by_tier": {},
    }
    arms = sorted({r["arm"] for r in rows})
    for arm in arms:
        arows = [r for r in rows if r["arm"] == arm]
        tres = [float(r["heldout_tre_mm"]) for r in arows]
        rpes = [float(r["mean_rpe_px"]) for r in arows]
        tots = [float(r["total_time_s"]) for r in arows]
        scrs = [float(r["prep_time_s"]) + float(r["screen_time_s"]) for r in arows]
        rsss = [float(r["peak_tree_rss_mb"]) for r in arows]
        rets = [int(r["retained_lt25deg_25mm"]) for r in arows]
        s5 = [int(r["success_lt5mm"]) for r in arows]
        s2 = [int(r["success_lt2mm"]) for r in arows]
        summary["arms"][arm] = {
            "n_cases": len(arows),
            "median_tre_mm": float(np.median(tres)),
            "mean_tre_mm": float(np.mean(tres)),
            "median_rpe_px": float(np.median(rpes)),
            "mean_total_time_s": float(np.mean(tots)),
            "mean_prep_plus_screen_s": float(np.mean(scrs)),
            "max_peak_rss_mb": float(np.max(rsss)),
            "retention_pct": 100.0 * float(np.mean(rets)),
            "success_lt5mm_pct": 100.0 * float(np.mean(s5)),
            "success_lt2mm_pct": 100.0 * float(np.mean(s2)),
        }
    for tier in sorted({r["tier"] for r in rows}):
        summary["by_tier"][tier] = {}
        for arm in arms:
            trows = [r for r in rows if r["tier"] == tier and r["arm"] == arm]
            if not trows:
                continue
            summary["by_tier"][tier][arm] = {
                "n_cases": len(trows),
                "median_tre_mm": float(np.median([float(r["heldout_tre_mm"]) for r in trows])),
                "median_rpe_px": float(np.median([float(r["mean_rpe_px"]) for r in trows])),
                "success_lt5mm_pct": 100.0 * float(np.mean([int(r["success_lt5mm"]) for r in trows])),
                "mean_total_time_s": float(np.mean([float(r["total_time_s"]) for r in trows])),
            }

    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== SUMMARY ===")
    print(json.dumps(summary["arms"], indent=2))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--smoke", action="store_true", help="Fast 2-patient x 2-tier smoke verification")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--output-dir", type=str, default="outputs/endoscopy_pilot")
    args = p.parse_args()
    if args.overwrite:
        csv_p = Path(args.output_dir) / "exp34_pilot_cases.csv"
        if csv_p.exists():
            csv_p.unlink()
    run_pilot(args)


if __name__ == "__main__":
    main()
