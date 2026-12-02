"""
Experiment 37: Ljubljana 2D/3D Cerebral Angiography (DSA Vessels) Multi-Start Benchmark.

Dedicated modality-qualified evaluation for all 10 patients of the Ljubljana cerebral DSA
dataset (eigenvivek/xvr-data@7a46053, Mitrovic et al. 2013):
  - Native rectangular detectors (1920x2480, 2480x1920, 1920x1920) downsampled preserving
    exact aspect ratio and square pixel pitch (default scale=15 -> 128-px short edge,
    matching XVR's native 128-px resolution).
  - Affine-sign-aware RAS alignment for 3D-RA vessel volumes ([-sx, +sy, +sz]) and
    air-background calibration (0 -> -1000 HU) giving NCC >= 0.985 parity between
    Triton nanodrr and DiffDRR on every view.
  - Exact upstream XVR preprocessing (skip *_max.dcm MIPs, linearize + subtract
    background mode, x0 = -intrinsics.x0, reverse_x_axis=False).
  - Three matched arms using calibrated Triton nanodrr (exact J34/J35 competitor):
      1. nanodrr-C64-FP32          : 64 candidates, 50 spatial steps (micro-batched)
      2. PoU-FVR+nanodrr-K4-FP32   : 64 candidates, 35 PoU-FVR screen -> 4 survivors -> 20 nanodrr steps
      3. Random-nanodrr-K4-FP32    : random 4 initial candidates -> identical 20 nanodrr steps
  - 4 starts/subject (2 bounded + 2 wide, matching J34/J35 capture-range tiers),
    world-frame fiducial mTRE over vessel centerline fiducials.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pydicom
import torch
import torch.nn.functional as F
from diffdrr.data import read
from diffdrr.drr import DRR
from diffdrr.pose import RigidTransform, convert

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.coverage import case_seed, random_survivors
from experiments.exp32_reviewer_rebuttal_gpu import (
    _compute_mtre,
    _ncc_2d,
    _optimize_multistart_microbatched,
    _sample_multistart_theta,
    _se3_exp,
)
from experiments.exp33_softspot_fixes_gpu import _optimize_multistart_topk
from experiments.journal_protocol import PROTOCOL
from src.fvr.cone_beam_fvr import PerspectiveSlabFVR

METHODS = ["nanodrr-C64-FP32", "PoU-FVR+nanodrr-K4-FP32", "Random-nanodrr-K4-FP32"]

# Camera-basis transform mapping nanodrr (+u, +v, +z_ray) to DiffDRR (reverse_x_axis=False)
C_CAM_NANO_TO_DIFF_NOREV = torch.tensor(
    [[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, -1.0, 0.0]], dtype=torch.float32
)


def load_ljubljana_view(
    subject,
    subj_dir: Path,
    view: str,
    scale: int,
    device: torch.device,
) -> Tuple[RigidTransform, torch.Tensor, DRR, Dict[str, float]]:
    pt = torch.load(subj_dir / "xrays" / f"{view}.pt", map_location="cpu", weights_only=True)
    intr = pt["intrinsics"]
    pose = RigidTransform(pt["pose"].to(device=device, dtype=torch.float32))

    raw_h, raw_w = int(intr["height"]), int(intr["width"])
    H, W = raw_h // scale, raw_w // scale
    ds = pydicom.dcmread(subj_dir / "xrays" / f"{view}.dcm")
    raw = torch.from_numpy(ds.pixel_array.astype(np.float32))[None, None]
    if raw.shape[-2:] != (raw_h, raw_w):
        raise ValueError(f"Expected {raw_h}x{raw_w} DICOM, got {tuple(raw.shape[-2:])}")

    # Exact upstream XVR preprocessing: --linearize --subtract-background (no --equalize)
    x = (raw - raw.min()) / (raw.max() - raw.min() + 1e-6)
    bg = x.flatten().mode().values.item()
    x = torch.clamp(x - bg, -1.0, 0.0) + 1.0
    x = (x + 1.0).max().log() - (x + 1.0).log()
    xray = F.interpolate(x, size=(H, W), mode="bilinear", align_corners=False).to(
        device=device, dtype=torch.float32
    )

    delx_s = float(intr["delx"]) * scale
    dely_s = float(intr["dely"]) * scale
    # Upstream register.py line 159: intrinsics.x0 = -intrinsics.x0, reverse_x_axis=False
    drr = DRR(
        subject,
        sdd=float(intr["sdd"]),
        height=H,
        width=W,
        delx=delx_s,
        dely=dely_s,
        x0=-float(intr["x0"]),
        y0=float(intr["y0"]),
        reverse_x_axis=False,
    ).to(device)
    meta = {
        "view": view,
        "sdd": float(intr["sdd"]),
        "height": H,
        "width": W,
        "delx": delx_s,
        "dely": dely_s,
        "x0": -float(intr["x0"]),
        "y0": float(intr["y0"]),
    }
    return pose, xray, drr, meta


def calibrate_ljubljana_nanodrr(
    subject,
    pose: RigidTransform,
    ref_drr: torch.Tensor,
    meta: Dict[str, float],
    device: torch.device,
    n_samples: int,
    min_ncc: float = 0.985,
):
    """Build air-background-calibrated NanoSubject & NanoDRR matching DiffDRR (NCC >= min_ncc)."""
    from nanodrr.camera import make_k_inv
    from nanodrr.data import Subject as NanoSubject
    from nanodrr.drr import DRR as NanoDRR

    ns = NanoSubject.from_images(subject.volume).to(dtype=torch.float32, device=device)
    # 3D-RA background is 0 (non-vessel), not -1000 HU air; map <=0 to -1000 HU so mu(background)=0.
    ns._image_hu = torch.where(ns._image_hu <= 0.0, torch.full_like(ns._image_hu, -1000.0), ns._image_hu)
    iso = ns.isocenter.to(device=device, dtype=torch.float32)

    H, W = int(meta["height"]), int(meta["width"])
    C = C_CAM_NANO_TO_DIFF_NOREV.to(device)
    pose_mat = pose.matrix[0]
    best_ncc = -1.0
    best_cfg = None
    backend = "torch" if device.type != "cuda" else "auto"

    with torch.no_grad():
        for x_sgn in (-1.0, 1.0):
            for y_sgn in (1.0, -1.0):
                k = make_k_inv(
                    sdd=float(meta["sdd"]),
                    delx=float(meta["delx"]),
                    dely=float(meta["dely"]),
                    x0=x_sgn * float(meta["x0"]),
                    y0=y_sgn * float(meta["y0"]),
                    height=H,
                    width=W,
                ).to(device)
                nd = NanoDRR(k_inv=k, sdd=torch.tensor([float(meta["sdd"])], device=device), height=H, width=W)
                rt = torch.eye(4, device=device, dtype=torch.float32)
                rt[:3, :3] = pose_mat[:3, :3] @ C
                rt[:3, 3] = pose_mat[:3, 3] + iso
                out = nd(ns, rt.unsqueeze(0), n_samples=n_samples, backend=backend)
                val = _ncc_2d(out, ref_drr)
                if val > best_ncc:
                    best_ncc = val
                    best_cfg = (nd, x_sgn, y_sgn)

    if best_ncc < min_ncc:
        raise RuntimeError(f"nanodrr calibration failed on Ljubljana view {meta['view']}: NCC={best_ncc:.4f} < {min_ncc}")
    nano_mod, x_sgn, y_sgn = best_cfg
    return ns, nano_mod, iso, best_ncc, (x_sgn, y_sgn)


def diff_pose_to_nano_rt_norev(pose_mats: torch.Tensor, iso: torch.Tensor) -> torch.Tensor:
    C = C_CAM_NANO_TO_DIFF_NOREV.to(device=pose_mats.device, dtype=pose_mats.dtype)
    rt = torch.zeros_like(pose_mats)
    rt[:, :3, :3] = pose_mats[:, :3, :3] @ C.unsqueeze(0)
    rt[:, :3, 3] = pose_mats[:, :3, 3] + iso.unsqueeze(0)
    rt[:, 3, 3] = 1.0
    return rt


def run_subject(
    subj_name: str,
    data_root: Path,
    device: torch.device,
    scale: int,
    n_samples: int,
    grid_blocks: Tuple[int, int, int],
    block_res: int,
    micro_batch: int,
    methods: List[str],
    smoke: bool = False,
) -> Dict[str, object]:
    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize()

    subj_dir = data_root / "ljubljana" / subj_name
    vol_path = subj_dir / "volume.nii.gz"
    fids_path = subj_dir / "fiducials.pt"
    subject = read(str(vol_path), orientation="AP")
    fids = torch.load(fids_path, map_location="cpu", weights_only=True).to(device=device, dtype=torch.float32)

    poseA, xA, dA, metaA = load_ljubljana_view(subject, subj_dir, "frontal", scale=scale, device=device)
    poseB, xB, dB, metaB = load_ljubljana_view(subject, subj_dir, "lateral", scale=scale, device=device)
    relative = poseA.matrix.inverse() @ poseB.matrix

    with torch.no_grad():
        sA, tA = dA.detector(poseA, calibration=None)
        sB, tB = dB.detector(poseB, calibration=None)
        rA = (tA.mean(dim=1) - sA[:, 0])[0]
        rB = (tB.mean(dim=1) - sB[:, 0])[0]
        rA = rA / (rA.norm() + 1e-12)
        rB = rB / (rB.norm() + 1e-12)
        angle_deg = math.degrees(math.acos(float(torch.clamp(torch.dot(rA, rB), -1.0, 1.0).item())))
        ref_drrA, ref_drrB = dA(poseA), dB(poseB)
        ref_nccA = _ncc_2d(ref_drrA, xA)
        ref_nccB = _ncc_2d(ref_drrB, xB)

    n_subj, nanoA, iso, nano_nccA, sgnA = calibrate_ljubljana_nanodrr(
        subject, poseA, ref_drrA, metaA, device, n_samples=n_samples
    )
    _, nanoB, _, nano_nccB, sgnB = calibrate_ljubljana_nanodrr(
        subject, poseB, ref_drrB, metaB, device, n_samples=n_samples
    )
    backend = "torch" if device.type != "cuda" else "auto"

    seed_base = case_seed("ljubljana", subj_name, ["frontal", "lateral"])
    index = int(subj_name.removeprefix("subject"))
    tiers = PROTOCOL["tiers"][:1] if smoke else PROTOCOL["tiers"]
    inits_per_tier = 1 if smoke else PROTOCOL["inits_per_tier"]
    n_cand = 8 if smoke else PROTOCOL["candidates"]
    n_surv = PROTOCOL["survivors"]
    steps_spatial = 8 if smoke else PROTOCOL["steps"]["spatial"]
    steps_screen = 5 if smoke else PROTOCOL["steps"]["screen"]
    steps_polish = 5 if smoke else PROTOCOL["steps"]["polish"]
    params = PROTOCOL["parameters"]
    lr_main = dict(lr_rot=params["lr_rotation"], lr_trans=params["lr_translation"])
    lr_pol = dict(lr_rot=params["polish_lr_rotation"], lr_trans=params["polish_lr_translation"])

    results_by_method: Dict[str, object] = {}
    for method in methods:
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        sync()
        t_setup0 = time.perf_counter()
        pou = latA = latB = None
        pou_nccA = pou_nccB = None
        if method.startswith("PoU"):
            pou = PerspectiveSlabFVR.from_diffdrr_subject(
                subject,
                grid_blocks=grid_blocks,
                block_res=block_res,
                pad_mult=2,
                energy_thresh=1e-4,
                use_triton=(device.type == "cuda"),
            ).to(device)
            if device.type == "cuda":
                pou.to_precision(torch.bfloat16)
            latA = pou.cache_diffdrr_geometry(dA, (metaA["height"], metaA["width"]))
            latB = pou.cache_diffdrr_geometry(dB, (metaB["height"], metaB["width"]))
            with torch.no_grad():
                pA_im = pou._forward_from_lattice(poseA.matrix, latA)
                pB_im = pou._forward_from_lattice(poseB.matrix, latB)
                pou_nccA = _ncc_2d(ref_drrA, pA_im)
                pou_nccB = _ncc_2d(ref_drrB, pB_im)
        sync()
        setup_s = time.perf_counter() - t_setup0

        rows = []
        warmup_s = None
        for tier_index, (tier, rlim, tlim, sr, st) in enumerate(tiers):
            for init_idx in range(inits_per_tier):
                rng = np.random.default_rng(seed_base + index * 100 + tier_index * 20 + init_idx)
                perturb = np.concatenate(
                    [rng.uniform(-rlim, rlim, (1, 3)), rng.uniform(-tlim, tlim, (1, 3))], axis=1
                )
                perturb_t = torch.tensor(perturb, device=device, dtype=torch.float32)
                initial = (
                    convert(perturb_t[:, :3], perturb_t[:, 3:], parameterization="euler_angles", convention="ZYX").matrix
                    @ poseA.matrix
                )
                initialB = initial @ relative
                seeds = _sample_multistart_theta(
                    n_cand, device, seed_base + 3000 + index * 100 + tier_index * 20 + init_idx, sr, st, keep_zero=(tier == "bounded")
                )
                rand_seeds = None
                if method == "Random-nanodrr-K4-FP32":
                    rand_seeds, _ = random_survivors(
                        seeds, n_surv, seed_base + 9000 + index * 100 + tier_index * 20 + init_idx
                    )

                def spatial(dT):
                    return (
                        nanoA(n_subj, diff_pose_to_nano_rt_norev(dT @ initial, iso), n_samples=n_samples, backend=backend),
                        nanoB(n_subj, diff_pose_to_nano_rt_norev(dT @ initialB, iso), n_samples=n_samples, backend=backend),
                    )

                def spectral(dT):
                    return pou._forward_from_lattice(dT @ initial, latA), pou._forward_from_lattice(dT @ initialB, latB)

                def run_once(s_sp=steps_spatial, s_sc=steps_screen, s_po=steps_polish):
                    if method == "nanodrr-C64-FP32":
                        return _optimize_multistart_microbatched(
                            spatial, seeds, xA, xB, s_sp, micro_batch=micro_batch, **lr_main
                        )
                    if method == "Random-nanodrr-K4-FP32":
                        return _optimize_multistart_microbatched(
                            spatial, rand_seeds, xA, xB, s_po, micro_batch=micro_batch, **lr_pol
                        )
                    th, _ = _optimize_multistart_topk(spectral, seeds, xA, xB, s_sc, top_k=n_surv, **lr_main)
                    return _optimize_multistart_microbatched(
                        spatial, th, xA, xB, s_po, micro_batch=micro_batch, **lr_pol
                    )

                if warmup_s is None:
                    sync()
                    tw = time.perf_counter()
                    w_th, w_loss = run_once(s_sp=3, s_sc=3, s_po=3)
                    del w_th, w_loss
                    sync()
                    warmup_s = time.perf_counter() - tw

                if device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats()
                sync()
                t0 = time.perf_counter()
                theta, loss = run_once()
                sync()
                elapsed = time.perf_counter() - t0

                err = _compute_mtre(RigidTransform(_se3_exp(theta[:1]) @ initial), poseA, fids)
                init_err = _compute_mtre(RigidTransform(initial), poseA, fids)
                finite = bool(np.isfinite(err) and torch.isfinite(loss).all())
                peak_mib = (torch.cuda.max_memory_allocated() / 2**20) if device.type == "cuda" else None
                rows.append({
                    "subject": subj_name,
                    "tier": tier,
                    "init_idx": init_idx + 1,
                    "init_mtre_mm": init_err,
                    "final_mtre_mm": err if finite else None,
                    "status": "ok" if finite else "nonfinite",
                    "reg_time_s": elapsed,
                    "setup_s": setup_s,
                    "warmup_s": warmup_s,
                    "peak_allocated_MiB": peak_mib,
                })

        good = [r for r in rows if r["status"] == "ok"]
        b_ok = sum(1 for r in good if r["tier"] == "bounded" and r["final_mtre_mm"] < 2.0)
        w_ok = sum(1 for r in good if r["tier"] == "wide" and r["final_mtre_mm"] < 2.0)
        results_by_method[method] = {
            "status": "ok" if len(good) == len(rows) else "partial",
            "below_2mm": b_ok + w_ok,
            "bounded_below_2mm": b_ok,
            "wide_below_2mm": w_ok,
            "planned_trials": len(rows),
            "median_mtre_mm": statistics.median(r["final_mtre_mm"] for r in good) if good else None,
            "median_registration_s": statistics.median(r["reg_time_s"] for r in good) if good else None,
            "setup_s": setup_s,
            "warmup_s": warmup_s,
            "peak_allocated_MiB": max((r["peak_allocated_MiB"] for r in good if r["peak_allocated_MiB"] is not None), default=None),
            "pou_vs_drr_ncc": [pou_nccA, pou_nccB] if pou_nccA is not None else None,
            "rows": rows,
        }
        print(
            f"[ljubljana/{subj_name}] {method:26s}: <2mm={b_ok+w_ok}/{len(rows)} (B:{b_ok} W:{w_ok}) "
            f"med_mTRE={results_by_method[method]['median_mtre_mm']:.3f}mm "
            f"med_reg={results_by_method[method]['median_registration_s']:.2f}s setup={setup_s:.1f}s "
            f"vram={results_by_method[method]['peak_allocated_MiB']:.0f}MiB",
            flush=True,
        )
        del pou

    del n_subj, nanoA, nanoB, dA, dB
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "subject": subj_name,
        "dataset": "ljubljana",
        "modality": "3D-RA / 2D-DSA cerebral vessels",
        "angle_deg": angle_deg,
        "views": [metaA, metaB],
        "reference_drr_vs_dsa_ncc": [ref_nccA, ref_nccB],
        "nanodrr_vs_drr_ncc": [nano_nccA, nano_nccB],
        "nanodrr_n_samples": n_samples,
        "n_fiducials": int(fids.shape[-2]),
        "methods": results_by_method,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--subjects", nargs="+", default=[f"subject{i:02d}" for i in range(1, 11)])
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--scale", type=int, default=15)
    p.add_argument("--n-samples", type=int, default=250)
    p.add_argument("--grid-blocks", type=int, nargs=3, default=[2, 2, 2])
    p.add_argument("--block-res", type=int, default=80)
    p.add_argument("--micro-batch", type=int, default=16)
    p.add_argument("--methods", nargs="+", default=METHODS)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()

    device = torch.device(args.device)
    args.output.mkdir(parents=True, exist_ok=True)
    cases = []
    for subj in args.subjects:
        res = run_subject(
            subj,
            args.data_root,
            device=device,
            scale=args.scale,
            n_samples=args.n_samples,
            grid_blocks=tuple(args.grid_blocks),
            block_res=args.block_res,
            micro_batch=args.micro_batch,
            methods=args.methods,
            smoke=args.smoke,
        )
        cases.append(res)
        (args.output / f"ljubljana_{subj}.json").write_text(json.dumps(res, indent=2), encoding="utf-8")

    summary = {
        "schema": "DFVR-LJUBLJANA-DSA-2",
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "scale": args.scale,
        "n_samples": args.n_samples,
        "grid_blocks": list(args.grid_blocks),
        "block_res": args.block_res,
        "micro_batch": args.micro_batch,
        "smoke": args.smoke,
        "cases": cases,
    }
    out_file = args.output / "summary.json"
    out_file.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("WROTE_LJUBLJANA_SUMMARY", out_file, flush=True)


if __name__ == "__main__":
    main()
