"""
Experiment 37: Ljubljana 2D/3D Cerebral Angiography (DSA Vessels) Multi-Start Benchmark.

Development-only adapter for the 10-subject Ljubljana cerebral DSA
dataset (eigenvivek/xvr-data@7a46053, Mitrovic et al. 2013):
  - Native rectangular detectors (1920x2480, 2480x1920, 1920x1920) downsampled 10x
    using actual resized dimensions to preserve physical detector extent.
  - Affine-sign-aware RAS alignment for 3D-RA vessel volumes ([-sx, +sy, +sz]).
  - Exact upstream XVR preprocessing (skip *_max.dcm MIPs, linearize + subtract
    background mode, x0 = -intrinsics.x0, reverse_x_axis=False).
  - Three matched arms using DiffDRR (exact upstream spatial renderer):
      1. DiffDRR-C64-FP32          : 64 candidates, 50 spatial steps (micro-batched)
      2. PoU-FVR+DiffDRR-K4-FP32   : legacy name; BF16 spectra, FP32 spatial polish
      3. Random-DiffDRR-K4-FP32    : random 4 initial candidates -> identical 20 DiffDRR steps
  - 4 starts/subject (2 bounded + 2 wide, matching J34/J35 capture-range tiers),
    world-frame fiducial mTRE over vessel centerline fiducials.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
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
    _biplanar_edge_loss,
    _compute_mtre,
    _ncc_2d,
    _optimize_multistart_microbatched,
    _sample_multistart_theta,
    _se3_exp,
)
from experiments.exp33_softspot_fixes_gpu import _optimize_multistart_topk
from experiments.journal_protocol import PROTOCOL
from src.fvr.cone_beam_fvr import PerspectiveSlabFVR, edge_dominant_ncc
from experiments.learning_protocol import run_stages,write_new,verify_development_inputs

METHODS = ["DiffDRR-C64-FP32", "PoU-FVR+DiffDRR-K4-FP32", "Random-DiffDRR-K4-FP32"]
COHORT_SCHEMA = "DFVR-LJ-REPAIRED-COHORT-1"
FROZEN_SETTINGS = ("scale", "micro_batch", "grid_blocks", "block_res", "methods")


def load_cohort_freeze(path: Path, expected_sha256: str) -> Dict[str, object]:
    """Load a pre-registered vessel roster; any byte change invalidates it."""
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected_sha256:
        raise ValueError("Cohort freeze differs from its pre-registered SHA-256")
    freeze = json.loads(raw)
    if freeze.get("schema") != COHORT_SCHEMA:
        raise ValueError(f"Expected freeze schema {COHORT_SCHEMA}")
    if not freeze.get("subjects") or set(freeze["subjects"]) != set(freeze.get("roles", {})):
        raise ValueError("Freeze must assign a role to every rostered subject")
    if any(key not in freeze.get("settings", {}) for key in FROZEN_SETTINGS):
        raise ValueError("Freeze must fix every numerical setting")
    return freeze


def validate_cohort_request(freeze, subjects: List[str], settings: Dict[str, object]) -> None:
    """Without a freeze only development subject01 may run; with one, nothing may drift."""
    if freeze is None:
        if list(subjects) != ["subject01"]:
            raise ValueError("Repaired vessel adapter is development-only until a new qualified freeze exists")
        return
    if not subjects or any(s not in freeze["subjects"] for s in subjects):
        raise ValueError("Requested subject is not in the frozen roster")
    for key in FROZEN_SETTINGS:
        got = list(settings[key]) if isinstance(settings[key], (list, tuple)) else settings[key]
        if key == "methods":
            # Each isolated worker runs one frozen arm; no unfrozen arm may appear.
            if not got or any(m not in freeze["settings"]["methods"] for m in got):
                raise ValueError("Requested method is not a frozen arm")
        elif got != freeze["settings"][key]:
            raise ValueError(f"Setting {key} differs from the frozen protocol")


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

    delx_s = float(intr["delx"]) * raw_w/W
    dely_s = float(intr["dely"]) * raw_h/H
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
        renderer='trilinear',
        voxel_shift=0.,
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


def run_subject(
    subj_name: str,
    data_root: Path,
    device: torch.device,
    scale: int,
    grid_blocks: Tuple[int, int, int],
    block_res: int,
    micro_batch: int,
    methods: List[str],
    smoke: bool = False,
    journal: Path = None,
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

    # Compute biplanar optical-axis separation angle
    with torch.no_grad():
        sA, tA = dA.detector(poseA, calibration=None)
        sB, tB = dB.detector(poseB, calibration=None)
        rA = (tA.mean(dim=1) - sA[:, 0])[0]
        rB = (tB.mean(dim=1) - sB[:, 0])[0]
        rA = rA / (rA.norm() + 1e-12)
        rB = rB / (rB.norm() + 1e-12)
        angle_deg = math.degrees(math.acos(float(torch.clamp(torch.dot(rA, rB), -1.0, 1.0).item())))

        # Reference representation quality check (no tuning!)
        ref_drrA, ref_drrB = dA(poseA), dB(poseB)
        ref_nccA = _ncc_2d(ref_drrA, xA)
        ref_nccB = _ncc_2d(ref_drrB, xB)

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
                if method == "Random-DiffDRR-K4-FP32":
                    rand_seeds, _ = random_survivors(
                        seeds, n_surv, seed_base + 9000 + index * 100 + tier_index * 20 + init_idx
                    )

                def spatial(dT):
                    return dA(RigidTransform(dT @ initial)), dB(RigidTransform(dT @ initialB))

                def spectral(dT):
                    return pou._forward_from_lattice(dT @ initial, latA), pou._forward_from_lattice(dT @ initialB, latB)

                def run_once():
                    if method == "DiffDRR-C64-FP32":
                        return _optimize_multistart_microbatched(
                            spatial, seeds, xA, xB, steps_spatial, micro_batch=micro_batch, **lr_main
                        )
                    if method == "Random-DiffDRR-K4-FP32":
                        return _optimize_multistart_microbatched(
                            spatial, rand_seeds, xA, xB, steps_polish, micro_batch=micro_batch, **lr_pol
                        )
                    th, _ = _optimize_multistart_topk(spectral, seeds, xA, xB, steps_screen, top_k=n_surv, **lr_main)
                    return _optimize_multistart_microbatched(
                        spatial, th, xA, xB, steps_polish, micro_batch=micro_batch, **lr_pol
                    )

                if warmup_s is None:
                    sync()
                    tw = time.perf_counter()
                    w_th, w_loss = run_once()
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
                if journal is not None:
                    with journal.open('a') as stream:
                        stream.write(json.dumps(dict(method=method,**rows[-1]),allow_nan=False)+'\n')
                        stream.flush()

        good = [r for r in rows if r["status"] == "ok"]
        b_ok = sum(1 for r in good if r["tier"] == "bounded" and r["final_mtre_mm"] < 2.0)
        w_ok = sum(1 for r in good if r["tier"] == "wide" and r["final_mtre_mm"] < 2.0)
        results_by_method[method] = {
            "spectral_dtype": ("bfloat16" if device.type == "cuda" else "float32") if method.startswith("PoU-") else None,
            "spatial_dtype": "float32",
            "method_label_note": "Historical FP32 label describes spatial refinement; Fourier spectra are BF16",
            "status": "ok" if len(good) == len(rows) else "partial",
            "below_2mm": b_ok + w_ok,
            "bounded_below_2mm": b_ok,
            "wide_below_2mm": w_ok,
            "planned_trials": len(rows),
            "median_mtre_mm": statistics.median(r["final_mtre_mm"] for r in good) if good else None,
            "median_registration_s": statistics.median(r["reg_time_s"] for r in good) if good else None,
            "setup_s": setup_s,
            "warmup_s": warmup_s,
            "pou_vs_drr_ncc": [pou_nccA, pou_nccB] if pou_nccA is not None else None,
            "rows": rows,
        }
        print(
            f"[ljubljana/{subj_name}] {method:26s}: <2mm={b_ok+w_ok}/{len(rows)} (B:{b_ok} W:{w_ok}) "
            f"med_mTRE={results_by_method[method]['median_mtre_mm']:.3f}mm "
            f"med_reg={results_by_method[method]['median_registration_s']:.2f}s setup={setup_s:.1f}s",
            flush=True,
        )
        del pou

    return {
        "subject": subj_name,
        "dataset": "ljubljana",
        "modality": "3D-RA / 2D-DSA cerebral vessels",
        "angle_deg": angle_deg,
        "views": [metaA, metaB],
        "reference_drr_vs_dsa_ncc": [ref_nccA, ref_nccB],
        "n_fiducials": int(fids.shape[-2]),
        "methods": results_by_method,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--subjects", nargs="+", default=['subject01'])
    p.add_argument("--device", default="cuda")
    p.add_argument("--scale", type=int, default=10)
    p.add_argument("--grid-blocks", type=int, nargs=3, default=[4, 4, 4])
    p.add_argument("--block-res", type=int, default=64)
    p.add_argument("--micro-batch", type=int, default=1)
    p.add_argument("--methods", nargs="+", default=METHODS)
    p.add_argument("--smoke", action="store_true")
    p.add_argument('--worker',action='store_true')
    p.add_argument('--resource-gated',action='store_true')
    p.add_argument('--freeze',type=Path,help='pre-registered DFVR-LJ-REPAIRED-COHORT-1 roster')
    p.add_argument('--freeze-sha256')
    args = p.parse_args()

    from experiments.coverage_validation import require_release,check_decode_bounds
    require_release(args.worker,args.resource_gated,sys.stdin.buffer)
    if (args.freeze is None)!=(args.freeze_sha256 is None):
        raise ValueError('--freeze and --freeze-sha256 must be supplied together')
    freeze=load_cohort_freeze(args.freeze,args.freeze_sha256) if args.freeze else None
    if freeze is not None and args.smoke:
        raise ValueError('A frozen cohort always runs the full protocol')
    validate_cohort_request(freeze,args.subjects,dict(scale=args.scale,micro_batch=args.micro_batch,
        grid_blocks=args.grid_blocks,block_res=args.block_res,methods=args.methods))
    if not 1<=args.micro_batch<=4 or args.scale<4 or any(m not in METHODS for m in args.methods):
        raise ValueError('Invalid bounded vessel profile')
    if args.worker:
        if len(args.methods)!=1 or len(args.subjects)!=1:raise ValueError('One isolated subject/method per worker')
        subject=args.subjects[0]
        args.output.mkdir(parents=True,exist_ok=False)
        case=dict(dataset='ljubljana',subject=subject,views=['frontal','lateral'])
        verify_development_inputs(args.data_root,'ljubljana',subject,case['views'])
        journal=args.output/'trials.jsonl'
        with journal.open('x'):pass
        result=run_subject(subject,args.data_root,device=torch.device(args.device),scale=args.scale,
            grid_blocks=tuple(args.grid_blocks),block_res=args.block_res,micro_batch=args.micro_batch,
            methods=args.methods,smoke=args.smoke,journal=journal)
        if freeze is not None:
            result['cohort_role']=freeze['roles'][subject]
        write_new(args.output/'result.json',result)
        return
    from experiments.process_resources import run_profiled
    from experiments.exp34_journal_replication import code_identity
    args.output.mkdir(parents=True,exist_ok=False)
    identity=code_identity()
    import tarfile
    with tarfile.open(args.output/'executed-source.tar.gz','x:gz') as archive:
        for path in sorted((ROOT/'src').rglob('*.py'))+sorted((ROOT/'experiments').glob('*.py')):
            archive.add(path,arcname=path.relative_to(ROOT).as_posix())
    write_new(args.output/'manifest.json',dict(
        schema=COHORT_SCHEMA if freeze else 'DFVR-LJ-REPAIRED-DEVELOPMENT-1',code_identity=identity,
        freeze_sha256=args.freeze_sha256,
        scale=args.scale,micro_batch=args.micro_batch,smoke=args.smoke,subjects=args.subjects,
        renderer='trilinear',samples=500,planned_trials_per_method=1 if args.smoke else 4,
        limitations=freeze['limitations'] if freeze else ['subject01 adapter development',
            'reference-centred starts and known relative geometry','sampled process peaks are lower bounds']))
    # Full 64x50 spatial search with trilinear DiffDRR is far slower than the n=1 smoke.
    timeout_s=900 if args.smoke else 7200
    def execute(subject,method):
        folder=args.output/subject/method
        cmd=[sys.executable,'-m','experiments.exp37_ljubljana_vessels','--data-root',str(args.data_root),
            '--output',str(folder),'--subjects',subject,'--methods',method,'--worker','--resource-gated',
            '--device',args.device,'--scale',str(args.scale),'--micro-batch',str(args.micro_batch),
            '--block-res',str(args.block_res),'--grid-blocks',*map(str,args.grid_blocks)]
        if freeze:cmd+=['--freeze',str(args.freeze),'--freeze-sha256',args.freeze_sha256]
        if args.smoke:cmd.append('--smoke')
        (args.output/subject).mkdir(exist_ok=True)
        with (args.output/subject/(method+'.log')).open('x') as log:
            result=run_profiled(cmd,args.output/subject/(method+'.resources.json'),gpu_required=True,stdout=log,
                env=dict(os.environ),gpu_index=0,timeout_s=timeout_s,result_path=folder/'result.json')
        if result['status']!='ok' or result['returncode']!=0:raise RuntimeError('Worker failed; journal/resources retained')
        return json.loads((folder/'result.json').read_text())
    rows=run_stages([(f'{s}/{m}',lambda s=s,m=m:execute(s,m)) for s in args.subjects for m in args.methods],
        args.output/'attempts')
    write_new(args.output/'summary.json',dict(status='complete' if all(r['status']=='complete' for r in rows) else 'incomplete',attempts=rows))


if __name__ == "__main__":
    main()
