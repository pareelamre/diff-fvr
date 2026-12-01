"""
Experiment 36: Controlled XVR Patient-Specific Pose-Regression Learning Benchmark.

Compares exact spatial ray-marching vs. two-basis Contrast-Decomposed PoU-FVR
for the differentiable predicted-image branch inside XVR's pose-regression training loop
(pinned upstream eigenvivek/xvr@e5d135ca1aa3deb8eb4989dbbbd12d8277128b6c):

  1. spatial_ncc_geo   : spatial predicted image, mNCC + 0.01 * DoubleGeodesicSE3
  2. fourier_ncc_geo   : 2-basis ContrastDecomposedPoUFVR predicted image, identical mNCC + 0.01 * dgeo
  3. spatial_full_mask : full upstream spatial predicted image + mask Dice (reference arm)

All arms share identical spatially rendered targets, sampled poses, contrast draws,
augmentations, initial ResNet-34 weights, and optimizer hyperparameters.
Measures setup/FFT cost, per-step timing breakdown, peak VRAM, validation pose/mTRE
vs. updates and vs. elapsed wall time, and acquired-radiograph initialization mTRE.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pydicom
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from diffdrr.data import read, transform_hu_to_density
from diffdrr.drr import DRR
from diffdrr.metrics import DoubleGeodesicSE3, MultiscaleNormalizedCrossCorrelation2d
from diffdrr.pose import RigidTransform, convert
from diffdrr.registration import N_ANGULAR_COMPONENTS
from diffdrr.utils import resample
from torchvision.transforms import Compose, Normalize, Resize
from torchvision.transforms.functional import center_crop

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.fvr.xvr_learning import (
    ContrastDecomposedPoUFVR,
    compare_gradient_directions,
    render_xvr_spatial,
    verify_pose_derivatives,
)

PROFILES: Dict[str, Dict[str, object]] = {
    "deepfluoro": {
        "alphamin": 135.0, "alphamax": 225.0,
        "betamin": -45.0, "betamax": 45.0,
        "gammamin": -15.0, "gammamax": 15.0,
        "txmin": -150.0, "txmax": 150.0,
        "tymin": 450.0, "tymax": 1000.0,
        "tzmin": -150.0, "tzmax": 150.0,
        "sdd": 1020.0, "height": 128, "delx": 2.1764375,
        "crop": 100,
    },
    "femur": {
        "alphamin": 75.0, "alphamax": 270.0,
        "betamin": -20.0, "betamax": 20.0,
        "gammamin": -20.0, "gammamax": 20.0,
        "txmin": -75.0, "txmax": 75.0,
        "tymin": 650.0, "tymax": 950.0,
        "tzmin": 0.0, "tzmax": 100.0,
        "sdd": 1150.0, "height": 128, "delx": 2.31796875,
        "crop": 20,
    },
    "ljubljana": {
        "alphamin": -45.0, "alphamax": 105.0,
        "betamin": -5.0, "betamax": 5.0,
        "gammamin": -5.0, "gammamax": 5.0,
        "txmin": -25.0, "txmax": 25.0,
        "tymin": 700.0, "tymax": 800.0,
        "tzmin": -25.0, "tzmax": 25.0,
        "sdd": 1250.0, "height": 128, "delx": 2.31,
        "crop": 0,
        "subtract_background": True,
        "flip_x0": True,
    },
}


class Standardize(nn.Module):
    def __init__(self, eps: float = 1e-6):
        super().__init__()
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Per-sample standardization to [0, 1]
        flat = x.flatten(1)
        mn = flat.min(dim=1).values.view(-1, 1, 1, 1)
        mx = flat.max(dim=1).values.view(-1, 1, 1, 1)
        return (x - mn) / (mx - mn + self.eps)


class PoseRegressor(nn.Module):
    """Exact architectural reproduction of XVR's PoseRegressor (device-agnostic)."""

    def __init__(
        self,
        model_name: str = "resnet34",
        parameterization: str = "quaternion_adjugate",
        convention: str = "ZXY",
        pretrained: bool = True,
        height: int = 128,
        unit_conversion_factor: float = 1000.0,
    ):
        super().__init__()
        self.parameterization = parameterization
        self.convention = convention
        self.unit_conversion_factor = float(unit_conversion_factor)
        n_ang = N_ANGULAR_COMPONENTS[parameterization]
        self.backbone = timm.create_model(
            model_name,
            pretrained=pretrained,
            num_classes=0,
            in_chans=1,
            norm_layer="groupnorm",
        )
        with torch.no_grad():
            feat_dim = self.backbone(torch.randn(1, 1, height, height)).shape[-1]
        self.xyz_regression = nn.Linear(feat_dim, 3)
        self.rot_regression = nn.Linear(feat_dim, n_ang)

    def forward(self, x: torch.Tensor) -> RigidTransform:
        feat = self.backbone(x)
        rot = self.rot_regression(feat)
        xyz = self.unit_conversion_factor * self.xyz_regression(feat)
        return convert(
            rot,
            xyz,
            convention=self.convention,
            parameterization=self.parameterization,
        )


def _uniform_angle(low: float, high: float, n: int, gen: torch.Generator) -> torch.Tensor:
    x = (high - low) * torch.rand((n, 1), generator=gen) + low
    return ((x + 180.0) % 360.0) - 180.0


def sample_xvr_poses(profile: Dict[str, object], batch_size: int, gen: torch.Generator) -> RigidTransform:
    alpha = _uniform_angle(profile["alphamin"], profile["alphamax"], batch_size, gen)
    beta = _uniform_angle(profile["betamin"], profile["betamax"], batch_size, gen)
    gamma = _uniform_angle(profile["gammamin"], profile["gammamax"], batch_size, gen)
    tx = (profile["txmax"] - profile["txmin"]) * torch.rand((batch_size, 1), generator=gen) + profile["txmin"]
    ty = (profile["tymax"] - profile["tymin"]) * torch.rand((batch_size, 1), generator=gen) + profile["tymin"]
    tz = (profile["tzmax"] - profile["tzmin"]) * torch.rand((batch_size, 1), generator=gen) + profile["tzmin"]
    rot = torch.cat([alpha, beta, gamma], dim=1)
    xyz = torch.cat([tx, ty, tz], dim=1)
    return convert(rot, xyz, parameterization="euler_angles", convention="ZXY", degrees=True)


def make_offset(subject, device: torch.device) -> RigidTransform:
    center = torch.tensor(subject.volume.get_center(), dtype=torch.float32, device=device).unsqueeze(0)
    return convert(torch.zeros_like(center), center, parameterization="euler_angles", convention="ZXY")


def compute_mtre_batch(pose_est: RigidTransform, pose_gt: RigidTransform, fids: torch.Tensor) -> torch.Tensor:
    """World-frame fiducial mTRE (mm) per sample in batch."""
    f = fids.to(device=pose_est.matrix.device, dtype=torch.float32)
    if f.ndim == 2:
        f = f.unsqueeze(0)
    T_err = RigidTransform(pose_est.matrix @ pose_gt.matrix.inverse())
    return (T_err(f) - f).norm(dim=-1).mean(dim=-1)


def compute_pose_errors(pose_est: RigidTransform, pose_gt: RigidTransform) -> Tuple[torch.Tensor, torch.Tensor]:
    """Rotation geodesic error (deg) and translation L2 error (mm) per sample."""
    R_est = pose_est.matrix[:, :3, :3]
    R_gt = pose_gt.matrix[:, :3, :3]
    R_rel = R_est @ R_gt.transpose(-1, -2)
    tr = R_rel[:, 0, 0] + R_rel[:, 1, 1] + R_rel[:, 2, 2]
    cos_a = ((tr - 1.0) * 0.5).clamp(-1.0 + 1e-6, 1.0 - 1e-6)
    rot_deg = torch.rad2deg(torch.acos(cos_a))
    trans_mm = (pose_est.matrix[:, :3, 3] - pose_gt.matrix[:, :3, 3]).norm(dim=-1)
    return rot_deg, trans_mm


def dice_loss(mask_true: torch.Tensor, mask_pred: torch.Tensor) -> torch.Tensor:
    yp = mask_pred.float().view(mask_pred.shape[0], mask_pred.shape[1], -1)[:, 1:]
    yt = mask_true.float().view(mask_true.shape[0], mask_true.shape[1], -1)[:, 1:]
    if yp.shape[1] == 0:
        return torch.zeros(mask_pred.shape[0], device=mask_pred.device)
    inter = (yp * yt).sum(dim=2)
    denom = yp.sum(dim=2) + yt.sum(dim=2)
    d = (2.0 * inter / denom.clamp(min=1e-6)).nanmean(dim=1)
    return 1.0 - d


def evaluate_synthetic_val(
    model: PoseRegressor,
    val_imgs: torch.Tensor,
    val_poses: RigidTransform,
    fids: torch.Tensor,
    transforms,
    device: torch.device,
) -> Dict[str, float]:
    model.eval()
    with torch.no_grad():
        x = transforms(val_imgs.to(device))
        pred = model(x)
        rot_deg, trans_mm = compute_pose_errors(pred, val_poses.to(device))
        mtre = compute_mtre_batch(pred, val_poses.to(device), fids)
    model.train()
    return {
        "median_rot_deg": float(rot_deg.median().item()),
        "mean_rot_deg": float(rot_deg.mean().item()),
        "median_trans_mm": float(trans_mm.median().item()),
        "mean_trans_mm": float(trans_mm.mean().item()),
        "median_mtre_mm": float(mtre.median().item()),
        "mean_mtre_mm": float(mtre.mean().item()),
    }


def evaluate_acquired_views(
    model: PoseRegressor,
    subj_dir: Path,
    profile: Dict[str, object],
    fids: torch.Tensor,
    transforms,
    device: torch.device,
    max_views: int = 12,
) -> Dict[str, object]:
    """Evaluate learned initialization on acquired radiographs without refinement."""
    xrays_dir = subj_dir / "xrays"
    pt_files = sorted(xrays_dir.glob("*.pt"))[:max_views]
    model.eval()
    rows = []
    for pt_path in pt_files:
        vid = pt_path.stem
        dcm_path = xrays_dir / f"{vid}.dcm"
        if not dcm_path.exists():
            continue
        pt = torch.load(pt_path, map_location="cpu", weights_only=True)
        intr = pt["intrinsics"]
        pose_gt = RigidTransform(pt["pose"].to(device=device, dtype=torch.float32))
        ds = pydicom.dcmread(dcm_path)
        arr = ds.pixel_array.astype(np.float32)
        img = torch.from_numpy(arr)[None, None]
        crop = int(profile["crop"])
        if crop > 0:
            h0, w0 = img.shape[-2:]
            img = center_crop(img, (h0 - crop, w0 - crop))
        # Log-linearize transmitted X-ray matching XVR io/xray.py
        img = (img - img.min()) / (img.max() - img.min() + 1e-6)
        if profile.get("subtract_background"):
            bg = img.flatten().mode().values.item()
            img = torch.clamp(img - bg, -1.0, 0.0) + 1.0
        img = img + 1.0
        img = img.max().log() - img.log()
        # Resample to model nominal intrinsics matching XVR model/inference.py
        _, _, h_cur, w_cur = img.shape
        subsample = min(h_cur, w_cur) / float(profile["height"])
        new_delx = float(profile["delx"]) / subsample
        x0_val = -float(intr["x0"]) if profile.get("flip_x0") else float(intr["x0"])
        img_res = resample(
            img,
            float(intr["sdd"]),
            float(intr["delx"]),
            x0_val,
            float(intr["y0"]),
            float(profile["sdd"]),
            new_delx,
            0.0,
            0.0,
        )
        side = min(h_cur, w_cur)
        img_res = center_crop(img_res, (side, side))
        with torch.no_grad():
            x = transforms(img_res.to(device))
            pred = model(x)
            rot_deg, trans_mm = compute_pose_errors(pred, pose_gt)
            mtre = compute_mtre_batch(pred, pose_gt, fids)
        rows.append({
            "view": vid,
            "rot_deg": float(rot_deg.item()),
            "trans_mm": float(trans_mm.item()),
            "mtre_mm": float(mtre.item()),
        })
    model.train()
    if not rows:
        return {"n_views": 0, "rows": []}
    return {
        "n_views": len(rows),
        "median_rot_deg": float(np.median([r["rot_deg"] for r in rows])),
        "median_trans_mm": float(np.median([r["trans_mm"] for r in rows])),
        "median_mtre_mm": float(np.median([r["mtre_mm"] for r in rows])),
        "rows": rows,
    }


def run_arm(
    arm: str,
    subject,
    seg_tensor: Optional[torch.Tensor],
    fids: torch.Tensor,
    subj_dir: Path,
    profile: Dict[str, object],
    init_state: Dict[str, torch.Tensor],
    val_imgs: torch.Tensor,
    val_poses: RigidTransform,
    device: torch.device,
    steps: int,
    batch_size: int,
    n_samples: int,
    lr: float,
    eval_every: int,
    seed: int,
    grid_blocks: Tuple[int, int, int],
    block_res: int,
    fourier_bf16: bool,
    model_name: str,
    pretrained: bool,
) -> Dict[str, object]:
    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize()

    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    H = int(profile["height"])
    t_setup0 = time.perf_counter()
    drr = DRR(subject, sdd=float(profile["sdd"]), height=H, delx=float(profile["delx"])).to(device)
    offset = make_offset(subject, device)
    vol_hu = subject.volume.data.squeeze(0).to(device=device, dtype=torch.float32)
    seg_dev = seg_tensor.to(device=device, dtype=torch.float32) if (seg_tensor is not None and arm == "spatial_full_mask") else None

    fourier = None
    lattice = None
    if arm == "fourier_ncc_geo":
        fourier = ContrastDecomposedPoUFVR.from_diffdrr_subject(
            subject,
            grid_blocks=grid_blocks,
            block_res=block_res,
            pad_mult=2,
            use_triton=(device.type == "cuda"),
        ).to(device)
        if fourier_bf16 and device.type == "cuda":
            fourier.to_precision(torch.bfloat16)
        lattice = fourier.cache_diffdrr_geometry(drr, H)
    sync()
    setup_s = time.perf_counter() - t_setup0

    transforms = Compose([Standardize(), Resize((H, H)), Normalize([0.15], [0.1])])
    mncc_fn = MultiscaleNormalizedCrossCorrelation2d([None, 9], [0.5, 0.5]).to(device)
    geo_fn = DoubleGeodesicSE3(float(profile["sdd"])).to(device)

    model = PoseRegressor(
        model_name=model_name,
        pretrained=pretrained,
        height=H,
    ).to(device)
    model.load_state_dict(copy.deepcopy(init_state))
    model.train()

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, steps), eta_min=lr * 0.05)

    # Warmup (1 step discarded from timed average if CUDA, or counted separately)
    gen = torch.Generator(device="cpu").manual_seed(seed)

    history: List[Dict[str, object]] = []
    val0 = evaluate_synthetic_val(model, val_imgs, val_poses, fids, transforms, device)
    history.append({"step": 0, "cum_wall_s": 0.0, "val": val0})

    cum_wall_s = 0.0
    step_times: List[Dict[str, float]] = []

    for step in range(1, steps + 1):
        sync()
        ts0 = time.perf_counter()

        pose_raw = sample_xvr_poses(profile, batch_size, gen).to(device)
        pose = pose_raw.compose(offset)
        contrast = float(1.0 + 9.0 * torch.rand((), generator=gen).item())
        density_c = transform_hu_to_density(vol_hu, contrast)

        # Target generation is ALWAYS exact spatial ray-marching (held fixed across arms)
        with torch.no_grad():
            img_tgt, mask_tgt, keep = render_xvr_spatial(
                drr, density_c, seg_dev, pose, n_samples=n_samples
            )
            # Deterministic mild additive Gaussian noise (identical across arms via gen)
            noise = 0.01 * torch.randn(img_tgt.shape, generator=gen).to(device=device, dtype=img_tgt.dtype)
            x_in = transforms(Standardize()(img_tgt) + noise)
        sync()
        ts_tgt = time.perf_counter()

        optimizer.zero_grad(set_to_none=True)
        pred_pose = model(x_in)
        sync()
        ts_net = time.perf_counter()

        if arm == "fourier_ncc_geo":
            pred_img = fourier.forward_from_lattice(pred_pose.matrix, lattice, contrast=contrast)
            pred_mask = None
        else:
            pred_img, pred_mask, _ = render_xvr_spatial(
                drr, density_c, seg_dev, pred_pose, n_samples=n_samples
            )
        sync()
        ts_pred = time.perf_counter()

        img_t = transforms(img_tgt)
        pred_t = transforms(pred_img)
        mncc = mncc_fn(img_t, pred_t)
        rgeo, tgeo, dgeo = geo_fn(pose, pred_pose)
        per_sample = (1.0 - mncc) + 1e-2 * dgeo
        d_loss_val = 0.0
        if arm == "spatial_full_mask" and pred_mask is not None:
            dl = dice_loss(mask_tgt, pred_mask)
            per_sample = per_sample + dl
            d_loss_val = float(dl.mean().item())

        n_kept = keep.sum().clamp(min=1)
        loss = (per_sample * keep).sum() / n_kept
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()
        scheduler.step()
        sync()
        ts_end = time.perf_counter()

        step_s = ts_end - ts0
        cum_wall_s += step_s
        step_times.append({
            "step": step,
            "target_gen_s": ts_tgt - ts0,
            "net_fwd_s": ts_net - ts_tgt,
            "pred_render_s": ts_pred - ts_net,
            "loss_bwd_step_s": ts_end - ts_pred,
            "total_step_s": step_s,
            "loss": float(loss.item()),
            "mncc": float(mncc.mean().item()),
            "dgeo": float(dgeo.mean().item()),
            "dice": d_loss_val,
            "kept_frac": float(keep.float().mean().item()),
        })

        if step % eval_every == 0 or step == steps:
            val_m = evaluate_synthetic_val(model, val_imgs, val_poses, fids, transforms, device)
            rec = {
                "step": step,
                "cum_wall_s": cum_wall_s,
                "train_loss": float(loss.item()),
                "train_mncc": float(mncc.mean().item()),
                "val": val_m,
            }
            history.append(rec)
            print(
                f"[{arm}] step={step:4d}/{steps} wall={cum_wall_s:6.1f}s "
                f"pred_s={ts_pred-ts_net:.3f}s loss={loss.item():.4f} "
                f"val_mTRE={val_m['median_mtre_mm']:.2f}mm val_rot={val_m['median_rot_deg']:.2f}deg",
                flush=True,
            )

    acq_eval = evaluate_acquired_views(model, subj_dir, profile, fids, transforms, device)
    peak_alloc_mib = (torch.cuda.max_memory_allocated() / 2**20) if device.type == "cuda" else None
    peak_res_mib = (torch.cuda.max_memory_reserved() / 2**20) if device.type == "cuda" else None

    # Steady-state medians (excluding step 1 compilation/JIT)
    steady = step_times[1:] if len(step_times) > 1 else step_times
    return {
        "arm": arm,
        "setup_s": setup_s,
        "total_train_wall_s": cum_wall_s,
        "total_including_setup_s": setup_s + cum_wall_s,
        "median_step_s": float(np.median([x["total_step_s"] for x in steady])),
        "median_target_gen_s": float(np.median([x["target_gen_s"] for x in steady])),
        "median_pred_render_s": float(np.median([x["pred_render_s"] for x in steady])),
        "median_loss_bwd_s": float(np.median([x["loss_bwd_step_s"] for x in steady])),
        "peak_allocated_MiB": peak_alloc_mib,
        "peak_reserved_MiB": peak_res_mib,
        "final_val": history[-1]["val"],
        "acquired_init_eval": acq_eval,
        "history": history,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", choices=("deepfluoro", "femur", "ljubljana"), default="deepfluoro")
    p.add_argument("--subject", default="subject01")
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--mask-path", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--steps", type=int, default=150)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--n-samples", type=int, default=200)
    p.add_argument("--val-size", type=int, default=32)
    p.add_argument("--eval-every", type=int, default=25)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=20261201)
    p.add_argument("--grid-blocks", type=int, nargs=3, default=[2, 2, 2])
    p.add_argument("--block-res", type=int, default=64)
    p.add_argument("--fourier-fp32", action="store_true")
    p.add_argument("--model-name", default="resnet34")
    p.add_argument("--no-pretrained", action="store_true")
    p.add_argument("--arms", nargs="+", default=["spatial_ncc_geo", "fourier_ncc_geo", "spatial_full_mask"])
    args = p.parse_args()

    device = torch.device(args.device)
    profile = PROFILES[args.dataset]
    subj_dir = args.data_root / args.dataset / args.subject
    vol_path = subj_dir / "volume.nii.gz"
    fids_path = subj_dir / "fiducials.pt"
    assert vol_path.exists() and fids_path.exists(), f"Missing volume or fiducials under {subj_dir}"

    subject = read(str(vol_path), orientation="AP")
    fids = torch.load(fids_path, map_location="cpu", weights_only=True).to(dtype=torch.float32)

    seg_tensor = None
    if args.mask_path and args.mask_path.exists():
        import nibabel as nib
        seg_np = nib.load(str(args.mask_path)).get_fdata().astype(np.float32)
        seg_tensor = torch.from_numpy(seg_np)

    # Fixed validation set rendered with exact spatial renderer
    H = int(profile["height"])
    drr_val = DRR(subject, sdd=float(profile["sdd"]), height=H, delx=float(profile["delx"])).to(device)
    offset = make_offset(subject, device)
    vol_hu = subject.volume.data.squeeze(0).to(device=device, dtype=torch.float32)
    gen_val = torch.Generator(device="cpu").manual_seed(args.seed + 77777)
    val_poses = sample_xvr_poses(profile, args.val_size, gen_val).to(device).compose(offset)
    val_density = transform_hu_to_density(vol_hu, 2.5)
    with torch.no_grad():
        val_imgs, _, _ = render_xvr_spatial(drr_val, val_density, None, val_poses, n_samples=args.n_samples)
    val_imgs = val_imgs.cpu()
    val_poses_cpu = RigidTransform(val_poses.matrix.cpu())

    # Pre-training 6-DoF derivative & gradient-alignment qualification on this CT
    fourier_q = ContrastDecomposedPoUFVR.from_diffdrr_subject(
        subject,
        grid_blocks=tuple(args.grid_blocks),
        block_res=args.block_res,
        pad_mult=2,
        use_triton=(device.type == "cuda"),
    ).to(device)
    lat_q = fourier_q.cache_diffdrr_geometry(drr_val, H)
    mncc_q = MultiscaleNormalizedCrossCorrelation2d([None, 9], [0.5, 0.5]).to(device)

    def _q_loss(pred, target):
        p0 = (pred - pred.min()) / (pred.max() - pred.min() + 1e-6)
        t0 = (target - target.min()) / (target.max() - target.min() + 1e-6)
        return 1.0 - mncc_q(p0, t0).mean()

    q_gt = RigidTransform(val_poses.matrix[:1])
    pert = convert(
        torch.tensor([[math.radians(4.0), math.radians(-3.0), math.radians(2.0)]], device=device),
        torch.tensor([[10.0, -15.0, 8.0]], device=device),
        parameterization="euler_angles",
        convention="ZXY",
    )
    q_base = (pert.matrix @ q_gt.matrix).detach()
    q_tgt = val_imgs[:1].to(device)
    fd_check = verify_pose_derivatives(
        lambda m: fourier_q.forward_from_lattice(m, lat_q, contrast=2.5),
        q_base, q_tgt, _q_loss, eps_rot=2e-3, eps_trans=2e-1,
    )
    grad_align = compare_gradient_directions(
        lambda m: fourier_q.forward_from_lattice(m, lat_q, contrast=2.5),
        lambda m: render_xvr_spatial(drr_val, val_density, None, RigidTransform(m), n_samples=args.n_samples)[0],
        q_base, q_tgt, _q_loss,
    )
    del fourier_q, drr_val

    # Shared initial model weights across all arms
    torch.manual_seed(args.seed)
    init_model = PoseRegressor(
        model_name=args.model_name,
        pretrained=not args.no_pretrained,
        height=H,
    )
    init_state = copy.deepcopy(init_model.state_dict())
    del init_model

    results = {}
    for arm in args.arms:
        if arm == "spatial_full_mask" and seg_tensor is None:
            continue
        results[arm] = run_arm(
            arm=arm,
            subject=subject,
            seg_tensor=seg_tensor,
            fids=fids,
            subj_dir=subj_dir,
            profile=profile,
            init_state=init_state,
            val_imgs=val_imgs,
            val_poses=val_poses_cpu,
            device=device,
            steps=args.steps,
            batch_size=args.batch_size,
            n_samples=args.n_samples,
            lr=args.lr,
            eval_every=args.eval_every,
            seed=args.seed,
            grid_blocks=tuple(args.grid_blocks),
            block_res=args.block_res,
            fourier_bf16=not args.fourier_fp32,
            model_name=args.model_name,
            pretrained=not args.no_pretrained,
        )

    args.output.mkdir(parents=True, exist_ok=True)
    report = {
        "schema": "DFVR-XVR-LEARNING-1",
        "dataset": args.dataset,
        "subject": args.subject,
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "config": {
            "steps": args.steps,
            "batch_size": args.batch_size,
            "n_samples": args.n_samples,
            "val_size": args.val_size,
            "lr": args.lr,
            "seed": args.seed,
            "grid_blocks": list(args.grid_blocks),
            "block_res": args.block_res,
            "fourier_bf16": not args.fourier_fp32,
            "model_name": args.model_name,
            "pretrained": not args.no_pretrained,
            "profile": profile,
        },
        "qualification": {
            "six_dof_finite_diff": fd_check,
            "gradient_alignment_vs_spatial": grad_align,
        },
        "arms": results,
    }
    out_file = args.output / f"xvr_learning_{args.dataset}_{args.subject}.json"
    out_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("WROTE_REPORT", out_file, flush=True)


if __name__ == "__main__":
    main()
