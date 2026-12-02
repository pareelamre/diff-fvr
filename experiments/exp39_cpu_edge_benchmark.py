"""
Experiment 39: Surgical-Edge CPU Benchmark across All Three Clinical/Cadaveric Modalities.

Measures pure-CPU (no GPU) rendering latency, peak RSS memory, one-time FFT setup cost,
and complete multi-start search wall time comparing:
  - Spatial DiffDRR (trilinear, n_points=200)
  - PoU-FVR (2x2x2 @ 64, pure PyTorch CPU)
  - Two-Basis Contrast-Decomposed PoU-FVR (stochastic bone contrast c in [1, 10])
across DeepFluoro pelvis (subject01), Cadaveric Femur (subject01), and Ljubljana
cerebral DSA vessels (subject01, rectangular detector).
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import psutil
import torch
import torch.nn.functional as F
from diffdrr.data import read
from diffdrr.drr import DRR
from diffdrr.pose import RigidTransform, convert

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.exp32_reviewer_rebuttal_gpu import _compute_mtre, _ncc_2d, _sample_multistart_theta, _se3_exp
from experiments.exp37_ljubljana_vessels import load_ljubljana_view
from src.fvr.cone_beam_fvr import PerspectiveSlabFVR, edge_dominant_ncc
from src.fvr.xvr_learning import ContrastDecomposedPoUFVR


def get_cpu_model() -> str:
    if platform.system() == "Windows":
        try:
            out = subprocess.check_output(
                ["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"],
                text=True,
                timeout=10,
            ).strip()
            if out:
                return out
        except Exception:
            pass
    return platform.processor() or platform.machine()


def load_case_cpu(dataset: str, data_root: Path, height: int):
    subj_dir = data_root / dataset / "subject01"
    vol_path = subj_dir / "volume.nii.gz"
    fids = torch.load(subj_dir / "fiducials.pt", map_location="cpu", weights_only=True).float()
    subject = read(str(vol_path), orientation="AP")

    if dataset == "ljubljana":
        scale = 15 if height <= 128 else 10
        poseA, xA, dA, mA = load_ljubljana_view(subject, subj_dir, "frontal", scale=scale, device=torch.device("cpu"))
        H, W = int(mA["height"]), int(mA["width"])
        drr_tri = DRR(
            subject,
            sdd=mA["sdd"],
            height=H,
            width=W,
            delx=mA["delx"],
            dely=mA["dely"],
            x0=mA["x0"],
            y0=mA["y0"],
            reverse_x_axis=False,
            renderer="trilinear",
        )
        return subject, fids, poseA, xA, drr_tri, (H, W)

    # DeepFluoro / Femur: load first view that has both .dcm and .pt locally
    xrays_dir = subj_dir / "xrays"
    dcm_files = sorted(p for p in xrays_dir.glob("*.dcm") if (xrays_dir / f"{p.stem}.pt").exists())
    if not dcm_files:
        raise FileNotFoundError(f"No paired .dcm/.pt views in {xrays_dir}")
    dcm_path = dcm_files[0]
    view_pt = torch.load(xrays_dir / f"{dcm_path.stem}.pt", map_location="cpu", weights_only=True)
    intr = view_pt["intrinsics"]
    poseA = RigidTransform(view_pt["pose"].float())
    raw_h = int(intr["height"])
    scale = raw_h / float(height)
    delx_s = float(intr["delx"]) * scale
    dely_s = float(intr.get("dely", intr["delx"])) * scale

    import pydicom

    ds = pydicom.dcmread(dcm_path)
    raw = torch.from_numpy(ds.pixel_array.astype(np.float32))[None, None]
    x = (raw.max() - raw) / (raw.max() - raw.min() + 1e-6)
    xray = F.interpolate(x, size=(height, height), mode="bilinear", align_corners=False)

    drr_tri = DRR(
        subject,
        sdd=float(intr["sdd"]),
        height=height,
        width=height,
        delx=delx_s,
        dely=dely_s,
        x0=float(intr["x0"]),
        y0=float(intr["y0"]),
        reverse_x_axis=True,
        renderer="trilinear",
    )
    return subject, fids, poseA, xray, drr_tri, (height, height)


def bench_pass(fn, n_warmup: int = 1, n_iters: int = 5) -> Dict[str, float]:
    for _ in range(n_warmup):
        fn()
    times_ms = []
    for _ in range(n_iters):
        t0 = time.perf_counter()
        fn()
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    return {
        "median_ms": round(statistics.median(times_ms), 2),
        "min_ms": round(min(times_ms), 2),
        "max_ms": round(max(times_ms), 2),
    }


def benchmark_dataset_cpu(
    dataset: str,
    data_root: Path,
    height: int = 128,
    batch_sizes: Tuple[int, ...] = (1, 16),
    grid_blocks: Tuple[int, int, int] = (2, 2, 2),
    block_res: int = 64,
    n_points: int = 200,
) -> Dict[str, object]:
    proc = psutil.Process(os.getpid())
    subject, fids, poseA, xray, drr_tri, (H, W) = load_case_cpu(dataset, data_root, height=height)

    # One-time setup: single-basis PoU-FVR and Two-Basis Contrast PoU-FVR
    t0 = time.perf_counter()
    pou = PerspectiveSlabFVR.from_diffdrr_subject(
        subject,
        grid_blocks=grid_blocks,
        block_res=block_res,
        pad_mult=2,
        energy_thresh=1e-4,
        use_triton=False,
    )
    lat = pou.cache_diffdrr_geometry(drr_tri, (H, W))
    pou_setup_s = time.perf_counter() - t0

    t0 = time.perf_counter()
    two_basis = ContrastDecomposedPoUFVR.from_diffdrr_subject(
        subject,
        grid_blocks=grid_blocks,
        block_res=block_res,
        pad_mult=2,
        use_triton=False,
    )
    lat_tb = two_basis.cache_diffdrr_geometry(drr_tri, (H, W))
    two_basis_setup_s = time.perf_counter() - t0

    with torch.no_grad():
        ref_drr = drr_tri(poseA, n_points=n_points)
        ref_pou = pou._forward_from_lattice(poseA.matrix, lat)
        ref_tb = two_basis.forward_from_lattice(poseA.matrix, lat_tb, contrast=2.5)
        ncc_pou_vs_drr = float(_ncc_2d(ref_pou, ref_drr))
        ncc_drr_vs_xray = float(_ncc_2d(ref_drr, xray))
        ncc_pou_vs_xray = float(_ncc_2d(ref_pou, xray))

    per_batch = {}
    for B in batch_sizes:
        base_pose = poseA.matrix.repeat(B, 1, 1)
        iters = 5 if B == 1 else 3

        def spatial_fwd():
            with torch.no_grad():
                _ = drr_tri(RigidTransform(base_pose), n_points=n_points)

        def spatial_fwd_bwd():
            theta = torch.zeros(B, 6, requires_grad=True)
            im = drr_tri(RigidTransform(_se3_exp(theta) @ base_pose), n_points=n_points)
            im.mean().backward()

        def pou_fwd():
            with torch.no_grad():
                _ = pou._forward_from_lattice(base_pose, lat)

        def pou_fwd_bwd():
            theta = torch.zeros(B, 6, requires_grad=True)
            im = pou._forward_from_lattice(_se3_exp(theta) @ base_pose, lat)
            im.mean().backward()

        def tb_fwd_bwd():
            theta = torch.zeros(B, 6, requires_grad=True)
            im = two_basis.forward_from_lattice(_se3_exp(theta) @ base_pose, lat_tb, contrast=4.2)
            im.mean().backward()

        sp_f = bench_pass(spatial_fwd, n_warmup=1, n_iters=iters)
        sp_fb = bench_pass(spatial_fwd_bwd, n_warmup=1, n_iters=iters)
        po_f = bench_pass(pou_fwd, n_warmup=1, n_iters=iters)
        po_fb = bench_pass(pou_fwd_bwd, n_warmup=1, n_iters=iters)
        tb_fb = bench_pass(tb_fwd_bwd, n_warmup=1, n_iters=iters)

        per_batch[f"B{B}"] = {
            "batch_size": B,
            "spatial_fwd": sp_f,
            "spatial_fwd_bwd": sp_fb,
            "pou_fwd": po_f,
            "pou_fwd_bwd": po_fb,
            "two_basis_fwd_bwd": tb_fb,
            "speedup_fwd": round(sp_f["median_ms"] / po_f["median_ms"], 2),
            "speedup_fwd_bwd": round(sp_fb["median_ms"] / po_fb["median_ms"], 2),
            "speedup_two_basis_fwd_bwd": round(sp_fb["median_ms"] / tb_fb["median_ms"], 2),
        }

    # Actual end-to-end single-view CPU multi-start registration timing (C=16, 20 screen + 10 polish vs 30 spatial)
    rng = np.random.default_rng(20261202)
    perturb = np.concatenate([rng.uniform(-0.08, 0.08, (1, 3)), rng.uniform(-10.0, 10.0, (1, 3))], axis=1)
    p_t = torch.tensor(perturb, dtype=torch.float32)
    init_pose = convert(p_t[:, :3], p_t[:, 3:], parameterization="euler_angles", convention="ZYX").matrix @ poseA.matrix
    init_mtre = float(_compute_mtre(RigidTransform(init_pose), poseA, fids))

    # Measure PoU-FVR hybrid search on CPU (C=16, 20 steps PoU screen -> K=2, 10 steps spatial polish)
    seeds = _sample_multistart_theta(16, torch.device("cpu"), 20261202, 0.08, 10.0, keep_zero=True)
    t_hyb0 = time.perf_counter()
    rot_s = seeds[:, :3].clone().requires_grad_(True)
    trn_s = seeds[:, 3:].clone().requires_grad_(True)
    opt = torch.optim.Adam([{"params": [rot_s], "lr": 0.03}, {"params": [trn_s], "lr": 3.0}])
    for _ in range(20):
        opt.zero_grad(set_to_none=True)
        th_cur = torch.cat([rot_s, trn_s], dim=-1)
        im = pou._forward_from_lattice(_se3_exp(th_cur) @ init_pose, lat)
        losses = 1.0 - edge_dominant_ncc(im, xray.expand(16, -1, -1, -1), reduction="none")
        losses.sum().backward()
        opt.step()
    with torch.no_grad():
        th_cur = torch.cat([rot_s, trn_s], dim=-1)
        im = pou._forward_from_lattice(_se3_exp(th_cur) @ init_pose, lat)
        scores = 1.0 - edge_dominant_ncc(im, xray.expand(16, -1, -1, -1), reduction="none")
        topk = torch.topk(scores, k=2, largest=False).indices
        surv = th_cur.detach()[topk].clone()
    t_screen_s = time.perf_counter() - t_hyb0

    rot_p = surv[:, :3].clone().requires_grad_(True)
    trn_p = surv[:, 3:].clone().requires_grad_(True)
    opt_p = torch.optim.Adam([{"params": [rot_p], "lr": 0.01}, {"params": [trn_p], "lr": 1.0}])
    for _ in range(10):
        opt_p.zero_grad(set_to_none=True)
        th_p = torch.cat([rot_p, trn_p], dim=-1)
        im = drr_tri(RigidTransform(_se3_exp(th_p) @ init_pose), n_points=n_points)
        losses = 1.0 - edge_dominant_ncc(im, xray.expand(2, -1, -1, -1), reduction="none")
        losses.sum().backward()
        opt_p.step()
    with torch.no_grad():
        th_p = torch.cat([rot_p, trn_p], dim=-1)
        im = drr_tri(RigidTransform(_se3_exp(th_p) @ init_pose), n_points=n_points)
        best_i = int((1.0 - edge_dominant_ncc(im, xray.expand(2, -1, -1, -1), reduction="none")).argmin().item())
        best_th = th_p.detach()[best_i : best_i + 1]
    t_hyb_total_s = time.perf_counter() - t_hyb0
    t_polish_s = t_hyb_total_s - t_screen_s
    final_mtre_hyb = float(_compute_mtre(RigidTransform(_se3_exp(best_th) @ init_pose), poseA, fids))

    # Measure 3 steps of full spatial C=16 and extrapolate exact 30-step spatial C=16 wall time
    rot_f = seeds[:, :3].clone().requires_grad_(True)
    trn_f = seeds[:, 3:].clone().requires_grad_(True)
    opt_s = torch.optim.Adam([{"params": [rot_f], "lr": 0.03}, {"params": [trn_f], "lr": 3.0}])
    t_sp0 = time.perf_counter()
    for _ in range(3):
        opt_s.zero_grad(set_to_none=True)
        th_f = torch.cat([rot_f, trn_f], dim=-1)
        im = drr_tri(RigidTransform(_se3_exp(th_f) @ init_pose), n_points=n_points)
        losses = 1.0 - edge_dominant_ncc(im, xray.expand(16, -1, -1, -1), reduction="none")
        losses.sum().backward()
        opt_s.step()
    sp_step_s = (time.perf_counter() - t_sp0) / 3.0
    est_spatial_30_s = sp_step_s * 30.0

    rss_mib = proc.memory_info().rss / (2**20)
    res = {
        "dataset": dataset,
        "subject": "subject01",
        "image_shape": [H, W],
        "volume_shape": list(subject.density.data.shape[-3:]),
        "pou_setup_s": round(pou_setup_s, 3),
        "two_basis_setup_s": round(two_basis_setup_s, 3),
        "ncc_pou_vs_drr": round(ncc_pou_vs_drr, 4),
        "ncc_drr_vs_xray": round(ncc_drr_vs_xray, 4),
        "ncc_pou_vs_xray": round(ncc_pou_vs_xray, 4),
        "per_batch": per_batch,
        "cpu_multistart_c16": {
            "init_mtre_mm": round(init_mtre, 3),
            "hybrid_final_mtre_mm": round(final_mtre_hyb, 3),
            "hybrid_screen_20step_s": round(t_screen_s, 3),
            "hybrid_polish_10step_s": round(t_polish_s, 3),
            "hybrid_total_search_s": round(t_hyb_total_s, 3),
            "spatial_c16_step_s": round(sp_step_s, 3),
            "spatial_c16_30step_est_s": round(est_spatial_30_s, 2),
            "hybrid_speedup_vs_spatial_30step": round(est_spatial_30_s / t_hyb_total_s, 2),
        },
        "rss_MiB": round(rss_mib, 1),
    }
    print(
        f"[CPU/{dataset} {H}x{W}] B1 fb: {per_batch['B1']['spatial_fwd_bwd']['median_ms']:.1f}->{per_batch['B1']['pou_fwd_bwd']['median_ms']:.1f}ms "
        f"({per_batch['B1']['speedup_fwd_bwd']}x) | B16 fb: {per_batch['B16']['spatial_fwd_bwd']['median_ms']:.1f}->{per_batch['B16']['pou_fwd_bwd']['median_ms']:.1f}ms "
        f"({per_batch['B16']['speedup_fwd_bwd']}x) | C16 hybrid={t_hyb_total_s:.2f}s vs spatial30~{est_spatial_30_s:.1f}s "
        f"({est_spatial_30_s/t_hyb_total_s:.1f}x) | setup={pou_setup_s:.2f}s | init->{final_mtre_hyb:.2f}mm",
        flush=True,
    )
    return res


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root", type=Path, default=Path("data/coverage-20261130"))
    p.add_argument("--output", type=Path, default=Path("outputs/coverage-20261130/cpu-edge-benchmark-20261202"))
    p.add_argument("--height", type=int, default=128)
    p.add_argument("--datasets", nargs="+", default=["deepfluoro", "femur", "ljubljana"])
    args = p.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    results = []
    for ds in args.datasets:
        results.append(benchmark_dataset_cpu(ds, args.data_root, height=args.height))

    report = {
        "schema": "DFVR-CPU-EDGE-1",
        "cpu_model": get_cpu_model(),
        "physical_cores": psutil.cpu_count(logical=False),
        "logical_cores": psutil.cpu_count(logical=True),
        "torch_threads": torch.get_num_threads(),
        "ram_gb": round(psutil.virtual_memory().total / (2**30), 1),
        "pytorch_version": torch.__version__,
        "height": args.height,
        "grid_blocks": [2, 2, 2],
        "block_res": 64,
        "n_points_spatial": 200,
        "datasets": results,
    }
    out_path = args.output / "cpu_edge_summary.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("WROTE_CPU_EDGE_SUMMARY", out_path, flush=True)


if __name__ == "__main__":
    main()
