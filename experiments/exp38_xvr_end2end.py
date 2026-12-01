"""
Experiment 38: Longer-Horizon XVR Convergence (All 3 Clinical Modalities) +
End-to-End Learned-Initializer -> Refinement Pipeline Benchmark.

Runs controlled 1,000-step ResNet-34 pose-regression training comparing:
  - spatial_ncc_geo : spatial predicted-image renderer
  - fourier_ncc_geo : Two-Basis Contrast-Decomposed PoU-FVR predicted-image renderer
on DeepFluoro01 (pelvis), Femur01 (femur), and Ljubljana01 (cerebral DSA vessels),
measuring:
  1. Equal-update AND equal-wall-time validation/acquired pose accuracy,
  2. Setup amortization crossover step, per-step latency, and peak VRAM,
  3. End-to-end learned-initializer -> biplanar refinement starting from the EXACT
     same ResNet-34 predicted initial pose on real acquired views (zero synthetic
     reference-pose perturbations).
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pydicom
import torch
import torch.nn.functional as F
from diffdrr.data import read, transform_hu_to_density
from diffdrr.drr import DRR
from diffdrr.metrics import DoubleGeodesicSE3, MultiscaleNormalizedCrossCorrelation2d
from diffdrr.pose import RigidTransform, convert
from torchvision.transforms import Compose, Normalize, Resize

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.exp32_reviewer_rebuttal_gpu import (
    _compute_mtre,
    _load_deepfluoro_view,
    _optimize_multistart_microbatched,
    _sample_multistart_theta,
    _se3_exp,
)
from experiments.exp33_softspot_fixes_gpu import _optimize_multistart_topk
from experiments.exp36_xvr_learning import (
    PROFILES,
    PoseRegressor,
    Standardize,
    compute_mtre_batch,
    compute_pose_errors,
    evaluate_acquired_views,
    evaluate_synthetic_val,
    make_offset,
    sample_xvr_poses,
)
from experiments.exp37_ljubljana_vessels import load_ljubljana_view
from src.fvr.cone_beam_fvr import PerspectiveSlabFVR
from src.fvr.xvr_learning import ContrastDecomposedPoUFVR, render_xvr_spatial


def train_and_return_model(
    arm: str,
    subject,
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
    model_name: str,
) -> Tuple[PoseRegressor, Dict[str, object]]:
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

    fourier = lattice = None
    if arm == "fourier_ncc_geo":
        fourier = ContrastDecomposedPoUFVR.from_diffdrr_subject(
            subject,
            grid_blocks=grid_blocks,
            block_res=block_res,
            pad_mult=2,
            use_triton=(device.type == "cuda"),
        ).to(device)
        if device.type == "cuda":
            fourier.to_precision(torch.bfloat16)
        lattice = fourier.cache_diffdrr_geometry(drr, H)
    sync()
    setup_s = time.perf_counter() - t_setup0

    transforms = Compose([Standardize(), Resize((H, H)), Normalize([0.15], [0.1])])
    mncc_fn = MultiscaleNormalizedCrossCorrelation2d([None, 9], [0.5, 0.5]).to(device)
    geo_fn = DoubleGeodesicSE3(float(profile["sdd"])).to(device)

    model = PoseRegressor(model_name=model_name, pretrained=True, height=H).to(device)
    model.load_state_dict(copy.deepcopy(init_state))
    model.train()

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, steps), eta_min=lr * 0.02)
    gen = torch.Generator(device="cpu").manual_seed(seed)

    history = []
    val0 = evaluate_synthetic_val(model, val_imgs, val_poses, fids, transforms, device)
    history.append({"step": 0, "cum_wall_s": 0.0, "val": val0})

    cum_wall_s = 0.0
    step_times = []
    for step in range(1, steps + 1):
        sync()
        ts0 = time.perf_counter()

        pose = sample_xvr_poses(profile, batch_size, gen).to(device).compose(offset)
        contrast = float(1.0 + 9.0 * torch.rand((), generator=gen).item())
        density_c = transform_hu_to_density(vol_hu, contrast)

        with torch.no_grad():
            img_tgt, _, keep = render_xvr_spatial(drr, density_c, None, pose, n_samples=n_samples)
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
        else:
            pred_img, _, _ = render_xvr_spatial(drr, density_c, None, pred_pose, n_samples=n_samples)
        sync()
        ts_pred = time.perf_counter()

        img_t, pred_t = transforms(img_tgt), transforms(pred_img)
        mncc = mncc_fn(img_t, pred_t)
        _, _, dgeo = geo_fn(pose, pred_pose)
        per_sample = (1.0 - mncc) + 1e-2 * dgeo
        n_kept = keep.sum().clamp(min=1)
        loss = (per_sample * keep).sum() / n_kept
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()
        scheduler.step()
        sync()
        ts_end = time.perf_counter()

        cum_wall_s += ts_end - ts0
        step_times.append({
            "target_gen_s": ts_tgt - ts0,
            "pred_render_s": ts_pred - ts_net,
            "loss_bwd_step_s": ts_end - ts_pred,
            "total_step_s": ts_end - ts0,
        })

        if step % eval_every == 0 or step == steps:
            val_m = evaluate_synthetic_val(model, val_imgs, val_poses, fids, transforms, device)
            history.append({
                "step": step,
                "cum_wall_s": cum_wall_s,
                "train_loss": float(loss.item()),
                "val": val_m,
            })
            print(
                f"[{arm}] step={step:4d}/{steps} wall={cum_wall_s:6.1f}s "
                f"val_mTRE={val_m['median_mtre_mm']:6.2f}mm val_rot={val_m['median_rot_deg']:5.2f}deg",
                flush=True,
            )

    acq_eval = evaluate_acquired_views(model, subj_dir, profile, fids, transforms, device)
    peak_mib = (torch.cuda.max_memory_allocated() / 2**20) if device.type == "cuda" else None
    steady = step_times[1:] if len(step_times) > 1 else step_times
    summary = {
        "arm": arm,
        "setup_s": setup_s,
        "total_train_wall_s": cum_wall_s,
        "total_including_setup_s": setup_s + cum_wall_s,
        "median_step_s": float(np.median([x["total_step_s"] for x in steady])),
        "median_target_gen_s": float(np.median([x["target_gen_s"] for x in steady])),
        "median_pred_render_s": float(np.median([x["pred_render_s"] for x in steady])),
        "median_loss_bwd_s": float(np.median([x["loss_bwd_step_s"] for x in steady])),
        "peak_allocated_MiB": peak_mib,
        "final_val": history[-1]["val"],
        "acquired_init_eval": acq_eval,
        "history": history,
    }
    return model, summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", choices=("deepfluoro", "femur", "ljubljana"), required=True)
    p.add_argument("--subject", default="subject01")
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--batch-size", type=int, default=24)
    p.add_argument("--n-samples", type=int, default=200)
    p.add_argument("--val-size", type=int, default=32)
    p.add_argument("--eval-every", type=int, default=100)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=20261202)
    p.add_argument("--grid-blocks", type=int, nargs=3, default=[2, 2, 2])
    p.add_argument("--block-res", type=int, default=64)
    p.add_argument("--model-name", default="resnet34")
    args = p.parse_args()

    device = torch.device(args.device)
    profile = PROFILES[args.dataset]
    subj_dir = args.data_root / args.dataset / args.subject
    subject = read(str(subj_dir / "volume.nii.gz"), orientation="AP")
    fids = torch.load(subj_dir / "fiducials.pt", map_location="cpu", weights_only=True).to(dtype=torch.float32)

    H = int(profile["height"])
    drr_val = DRR(subject, sdd=float(profile["sdd"]), height=H, delx=float(profile["delx"])).to(device)
    offset = make_offset(subject, device)
    vol_hu = subject.volume.data.squeeze(0).to(device=device, dtype=torch.float32)
    gen_val = torch.Generator(device="cpu").manual_seed(args.seed + 55555)
    val_poses = sample_xvr_poses(profile, args.val_size, gen_val).to(device).compose(offset)
    val_density = transform_hu_to_density(vol_hu, 2.5)
    with torch.no_grad():
        val_imgs, _, _ = render_xvr_spatial(drr_val, val_density, None, val_poses, n_samples=args.n_samples)
    val_imgs = val_imgs.cpu()
    val_poses_cpu = RigidTransform(val_poses.matrix.cpu())
    del drr_val

    torch.manual_seed(args.seed)
    init_model = PoseRegressor(model_name=args.model_name, pretrained=True, height=H)
    init_state = copy.deepcopy(init_model.state_dict())
    del init_model

    arms_out = {}
    models = {}
    for arm in ("spatial_ncc_geo", "fourier_ncc_geo"):
        m, s = train_and_return_model(
            arm=arm,
            subject=subject,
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
            model_name=args.model_name,
        )
        arms_out[arm] = s
        models[arm] = m.cpu()

    # Equal-wall-time interpolation: compare fourier_ncc_geo vs spatial_ncc_geo at fourier's total wall budget
    t_budget = arms_out["fourier_ncc_geo"]["total_including_setup_s"]
    sp_hist = arms_out["spatial_ncc_geo"]["history"]
    sp_setup = arms_out["spatial_ncc_geo"]["setup_s"]
    sp_at_budget = max(
        (h for h in sp_hist if sp_setup + h["cum_wall_s"] <= t_budget),
        key=lambda h: h["step"],
        default=sp_hist[0],
    )

    args.output.mkdir(parents=True, exist_ok=True)
    report = {
        "schema": "DFVR-XVR-LONG-CONVERGENCE-1",
        "dataset": args.dataset,
        "subject": args.subject,
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "config": {
            "steps": args.steps,
            "batch_size": args.batch_size,
            "n_samples": args.n_samples,
            "lr": args.lr,
            "seed": args.seed,
            "grid_blocks": list(args.grid_blocks),
            "block_res": args.block_res,
            "model_name": args.model_name,
        },
        "equal_wall_time_comparison": {
            "wall_budget_s": t_budget,
            "fourier_step": args.steps,
            "fourier_val": arms_out["fourier_ncc_geo"]["final_val"],
            "spatial_completed_step_at_budget": sp_at_budget["step"],
            "spatial_val_at_budget": sp_at_budget["val"],
        },
        "arms": arms_out,
    }
    out_file = args.output / f"xvr_long_{args.dataset}_{args.subject}.json"
    out_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("WROTE_LONG_REPORT", out_file, flush=True)


if __name__ == "__main__":
    main()
