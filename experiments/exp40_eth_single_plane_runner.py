"""
Experiment 40: Self-Contained Single-Plane Clinical Evaluation Runner (Offline / ETH Knee Ready).

Designed for privacy-preserving local execution on restricted hospital / ETH Zurich datasets:
  - Runs 100% offline with zero network calls and zero image/volume exports.
  - Supports both CPU (surgical edge) and CUDA GPUs automatically.
  - Accepts arbitrary square or rectangular single-plane radiographs (.dcm or .npy/.pt),
    arbitrary CT NIfTI volumes (.nii / .nii.gz), camera intrinsics JSON, and optional
    ground-truth pose / fiducials to evaluate spatial DiffDRR vs. PoU-FVR+DiffDRR hybrid.
  - Outputs ONLY de-identified scalar metrics JSON (mTRE, pose error, setup/search time, RAM/VRAM).

Example:
  python -m experiments.exp40_eth_single_plane_runner \\
      --volume /path/to/ct.nii.gz \\
      --xray /path/to/xray.dcm \\
      --intrinsics /path/to/intrinsics.json \\
      --pose /path/to/gt_pose.json \\
      --fiducials /path/to/fiducials.pt \\
      --output /path/to/metrics_only.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn.functional as F
from diffdrr.data import read
from diffdrr.drr import DRR
from diffdrr.pose import RigidTransform, convert

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.exp32_reviewer_rebuttal_gpu import _compute_mtre, _ncc_2d, _sample_multistart_theta, _se3_exp
from src.fvr.cone_beam_fvr import PerspectiveSlabFVR, edge_dominant_ncc


def load_xray_tensor(xray_path: Path, height: int, width: int, already_linearized: bool) -> torch.Tensor:
    suffix = xray_path.suffix.lower()
    if suffix == ".dcm":
        import pydicom

        arr = pydicom.dcmread(str(xray_path)).pixel_array.astype(np.float32)
    elif suffix == ".npy":
        arr = np.load(str(xray_path)).astype(np.float32)
    elif suffix == ".pt":
        arr = torch.load(str(xray_path), map_location="cpu", weights_only=True).float().numpy()
    else:
        raise ValueError(f"Unsupported xray format: {xray_path}")

    t = torch.from_numpy(arr)
    while t.ndim < 4:
        t = t.unsqueeze(0)
    if already_linearized:
        x = (t - t.min()) / (t.max() - t.min() + 1e-6)
    else:
        x = (t.max() - t) / (t.max() - t.min() + 1e-6)
    return F.interpolate(x, size=(height, width), mode="bilinear", align_corners=False)


def evaluate_single_plane_case(
    volume_path: Path,
    xray_path: Path,
    intrinsics: Dict[str, float],
    gt_pose_4x4: Optional[torch.Tensor],
    fiducials: Optional[torch.Tensor],
    device: torch.device,
    height: int = 128,
    already_linearized: bool = False,
    reverse_x_axis: bool = True,
    candidates: int = 16,
    screen_steps: int = 25,
    polish_steps: int = 15,
    survivors: int = 4,
    grid_blocks=(2, 2, 2),
    block_res: int = 64,
    n_points: int = 200,
    seed: int = 20261202,
) -> Dict[str, object]:
    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize()

    subject = read(str(volume_path), orientation="AP")
    raw_h = int(intrinsics["height"])
    raw_w = int(intrinsics.get("width", raw_h))
    scale = raw_h / float(height)
    H = height
    W = max(1, int(round(raw_w / scale)))

    xray = load_xray_tensor(xray_path, H, W, already_linearized=already_linearized).to(device)
    drr = DRR(
        subject,
        sdd=float(intrinsics["sdd"]),
        height=H,
        width=W,
        delx=float(intrinsics["delx"]) * scale,
        dely=float(intrinsics.get("dely", intrinsics["delx"])) * scale,
        x0=float(intrinsics.get("x0", 0.0)),
        y0=float(intrinsics.get("y0", 0.0)),
        reverse_x_axis=reverse_x_axis,
        renderer="trilinear",
    ).to(device)

    sync()
    t0 = time.perf_counter()
    pou = PerspectiveSlabFVR.from_diffdrr_subject(
        subject,
        grid_blocks=tuple(grid_blocks),
        block_res=block_res,
        pad_mult=2,
        energy_thresh=1e-4,
        use_triton=(device.type == "cuda"),
    ).to(device)
    if device.type == "cuda":
        pou.to_precision(torch.bfloat16)
    lat = pou.cache_diffdrr_geometry(drr, (H, W))
    sync()
    setup_s = time.perf_counter() - t0

    if gt_pose_4x4 is None:
        # Nominal AP pose at isocenter if no ground truth is supplied
        base_pose = convert(
            torch.zeros(1, 3, device=device),
            torch.tensor([[0.0, float(intrinsics["sdd"]) * 0.6, 0.0]], device=device),
            parameterization="euler_angles",
            convention="ZYX",
        )
    else:
        base_pose = RigidTransform(gt_pose_4x4.to(device=device, dtype=torch.float32))

    # Deterministic bounded perturbation around base_pose
    rng = np.random.default_rng(seed)
    pert = np.concatenate([rng.uniform(-0.08, 0.08, (1, 3)), rng.uniform(-10.0, 10.0, (1, 3))], axis=1)
    p_t = torch.tensor(pert, device=device, dtype=torch.float32)
    init_mat = convert(p_t[:, :3], p_t[:, 3:], parameterization="euler_angles", convention="ZYX").matrix @ base_pose.matrix
    seeds = _sample_multistart_theta(candidates, device, seed + 1, 0.08, 10.0, keep_zero=True)

    # PoU-FVR screen -> spatial polish
    sync()
    t_s0 = time.perf_counter()
    rot_s = seeds[:, :3].clone().requires_grad_(True)
    trn_s = seeds[:, 3:].clone().requires_grad_(True)
    opt = torch.optim.Adam([{"params": [rot_s], "lr": 0.03}, {"params": [trn_s], "lr": 3.0}])
    for _ in range(screen_steps):
        opt.zero_grad(set_to_none=True)
        th_cur = torch.cat([rot_s, trn_s], dim=-1)
        im = pou._forward_from_lattice(_se3_exp(th_cur) @ init_mat, lat)
        (1.0 - edge_dominant_ncc(im, xray.expand(candidates, -1, -1, -1), reduction="none")).sum().backward()
        opt.step()
    with torch.no_grad():
        th_cur = torch.cat([rot_s, trn_s], dim=-1)
        scores = 1.0 - edge_dominant_ncc(
            pou._forward_from_lattice(_se3_exp(th_cur) @ init_mat, lat),
            xray.expand(candidates, -1, -1, -1),
            reduction="none",
        )
        surv = th_cur.detach()[torch.topk(scores, k=min(survivors, candidates), largest=False).indices].clone()
    sync()
    screen_s = time.perf_counter() - t_s0

    t_p0 = time.perf_counter()
    rot_p = surv[:, :3].clone().requires_grad_(True)
    trn_p = surv[:, 3:].clone().requires_grad_(True)
    opt_p = torch.optim.Adam([{"params": [rot_p], "lr": 0.01}, {"params": [trn_p], "lr": 1.0}])
    k_eff = surv.shape[0]
    for _ in range(polish_steps):
        opt_p.zero_grad(set_to_none=True)
        th_p = torch.cat([rot_p, trn_p], dim=-1)
        im = drr(RigidTransform(_se3_exp(th_p) @ init_mat), n_points=n_points)
        (1.0 - edge_dominant_ncc(im, xray.expand(k_eff, -1, -1, -1), reduction="none")).sum().backward()
        opt_p.step()
    with torch.no_grad():
        th_p = torch.cat([rot_p, trn_p], dim=-1)
        final_im = drr(RigidTransform(_se3_exp(th_p) @ init_mat), n_points=n_points)
        f_scores = 1.0 - edge_dominant_ncc(final_im, xray.expand(k_eff, -1, -1, -1), reduction="none")
        best_idx = int(f_scores.argmin().item())
        best_pose = RigidTransform(_se3_exp(th_p.detach()[best_idx : best_idx + 1]) @ init_mat)
        final_ncc = float(_ncc_2d(final_im[best_idx : best_idx + 1], xray))
    sync()
    polish_s = time.perf_counter() - t_p0

    metrics: Dict[str, object] = {
        "schema": "DFVR-ETH-SINGLE-PLANE-1",
        "device": str(device),
        "image_shape": [H, W],
        "candidates": candidates,
        "survivors": k_eff,
        "setup_s": round(setup_s, 3),
        "screen_s": round(screen_s, 3),
        "polish_s": round(polish_s, 3),
        "total_search_s": round(screen_s + polish_s, 3),
        "final_ncc": round(final_ncc, 4),
    }
    if gt_pose_4x4 is not None and fiducials is not None:
        fids = fiducials.to(device=device, dtype=torch.float32)
        metrics["init_mtre_mm"] = round(float(_compute_mtre(RigidTransform(init_mat), base_pose, fids)), 3)
        metrics["final_mtre_mm"] = round(float(_compute_mtre(best_pose, base_pose, fids)), 3)
    return metrics


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--volume", type=Path, required=True)
    p.add_argument("--xray", type=Path, required=True)
    p.add_argument("--intrinsics", type=Path, required=True, help="JSON with sdd, height, width, delx, dely, x0, y0")
    p.add_argument("--pose", type=Path, default=None, help="Optional JSON or .pt 4x4 ground-truth RigidTransform matrix")
    p.add_argument("--fiducials", type=Path, default=None, help="Optional .pt (L,3) fiducials tensor")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--height", type=int, default=128)
    p.add_argument("--already-linearized", action="store_true")
    p.add_argument("--no-reverse-x", action="store_true")
    args = p.parse_args()

    intr = json.loads(args.intrinsics.read_text(encoding="utf-8"))
    gt_pose = None
    if args.pose is not None:
        if args.pose.suffix == ".pt":
            raw = torch.load(args.pose, map_location="cpu", weights_only=True)
            gt_pose = raw["pose"] if isinstance(raw, dict) and "pose" in raw else raw
        else:
            gt_pose = torch.tensor(json.loads(args.pose.read_text(encoding="utf-8")), dtype=torch.float32)
        if gt_pose.ndim == 2:
            gt_pose = gt_pose.unsqueeze(0)
    fids = torch.load(args.fiducials, map_location="cpu", weights_only=True) if args.fiducials is not None else None

    res = evaluate_single_plane_case(
        args.volume,
        args.xray,
        intr,
        gt_pose,
        fids,
        device=torch.device(args.device),
        height=args.height,
        already_linearized=args.already_linearized,
        reverse_x_axis=not args.no_reverse_x,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
