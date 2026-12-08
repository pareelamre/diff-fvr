"""Experiment 53: end-to-end learned initializer -> Fourier screening -> spatial refinement.

Factorial design on the two exposed development CTs (DeepFluoro subject01,
femur subject01) using the retained 500-update checkpoints of the
allocator-controlled Fourier training comparison (native cached R1; Fourier2
R1 and R2). For every acquired view and initializer, the XVR prediction is the
centre of a 64-candidate wide-tier cloud (J34 settings, prediction kept as
candidate 0) and the same pool is refined by:

  * spatial-C64           : native 64-candidate NanoDRR search, 50 steps
  * hybrid-<policy>       : shared PoU-FVR screen (35 steps, top 8) followed by
                            every refinement policy in refinement_policies.POLICIES

Single-view registration: the biplanar J34 loss is evaluated with the same
image twice, which reduces exactly to the single-view edge-dominant NCC.
Reference poses are used only for mTRE. Training times are the measured
setup-plus-loop costs of the source study and are combined in the aggregator.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import sys
import time

from experiments.exp52_refinement_budget import code_identity, sanitize, sha256_file, write_result

SCHEMA = 'DFVR-EXP53-END-TO-END-1'
INITIALIZERS = {  # job names of the verified private checkpoint inventory (fourier-500-20261205/t4-01)
    'native': 'main-{dataset}-0-cached',
    'fourier-R1': 'main-{dataset}-0-fourier2',
    'fourier-R2': 'main-{dataset}-1-fourier2',
}
DEVELOPMENT_VIEWS = {'deepfluoro': ['000', '001', '002', '004'], 'femur': ['04', '08', '09', '11']}


def select_views(dataset, available):
    """All femur views; DeepFluoro development views plus every fifth remaining view (fixed before outcomes)."""
    available = sorted(available)
    if dataset == 'femur':
        return available
    rest = [v for v in available if v not in DEVELOPMENT_VIEWS[dataset]]
    return sorted(set(DEVELOPMENT_VIEWS[dataset]) | set(rest[::5]))


def worker(args):
    import numpy as np
    import torch
    from diffdrr.data import read
    from diffdrr.pose import RigidTransform, convert
    from experiments.exp32_reviewer_rebuttal_gpu import (_compute_mtre, _diff_pose_to_nano_rt, _load_deepfluoro_view,
        _sample_multistart_theta, _se3_exp)
    from experiments.exp33_softspot_fixes_gpu import _calibrate_nanodrr_pair, _optimize_multistart_topk
    from experiments.exp36_xvr_learning import PROFILES
    from experiments.journal_protocol import PROTOCOL
    from experiments.learning_protocol import use_upstream, verify_warp, verify_upstream_modules
    from experiments.refinement_policies import POLICIES, budgeted_polish
    from src.fvr.cone_beam_fvr import PerspectiveSlabFVR

    upstream = use_upstream(args.upstream)
    verify_upstream_modules(upstream)
    from xvr.io import read_xray
    from xvr.model.inference import _correct_pose, predict_pose
    from xvr.model.network import load_model

    device = torch.device('cuda')
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    dataset = args.dataset
    folder = args.data_root / dataset / 'subject01'
    verify_warp(args.warp, dataset)
    if args.views:  # the launcher selects from the full public catalog; never re-select from a partial download
        views = sorted(args.views.split(','))
        missing = [v for v in views if not (folder / 'xrays' / f'{v}.dcm').is_file()]
        if missing:
            raise FileNotFoundError(f'Selected views missing on disk: {missing}')
    else:
        views = select_views(dataset, [p.stem for p in (folder / 'xrays').glob('*.dcm')])
    if args.max_views:
        views = views[:args.max_views]
    params = PROTOCOL['parameters']
    tier, rlim, tlim, sr, st = PROTOCOL['tiers'][1]  # wide cloud around the learned prediction
    candidates = PROTOCOL['candidates'] if not args.smoke else 8
    steps = dict(PROTOCOL['steps']) if not args.smoke else dict(PROTOCOL['steps'], spatial=3, screen=3)
    policies = POLICIES if not args.smoke else {k: dict(v, schedule=[(n, max(1, s // 10)) for n, s in v['schedule']])
                                                for k, v in POLICIES.items()}
    lr_main = dict(lr_rot=params['lr_rotation'], lr_trans=params['lr_translation'])
    lr_pol = dict(lr_rot=params['polish_lr_rotation'], lr_trans=params['polish_lr_translation'])
    H = PROTOCOL['height']
    profile = PROFILES[dataset]

    def sync():
        torch.cuda.synchronize()

    def timed(fn):
        sync(); start = time.perf_counter(); value = fn(); sync()
        return value, time.perf_counter() - start

    subject = read(str(folder / 'volume.nii.gz'), orientation='AP')
    fids = torch.load(folder / 'fiducials.pt', weights_only=True, map_location='cpu').float().to(device)
    models = {}
    for name, job in INITIALIZERS.items():
        path = args.checkpoints / f"{job.format(dataset=dataset)}.pt"
        model, config = load_model(str(path))  # private checkpoints produced by this project's own verified run
        models[name] = dict(model=model, config=config, sha256=sha256_file(path))
    fixed = torch.tensor(PROTOCOL['canonical_poses'], device=device, dtype=torch.float32)
    canonical = convert(fixed[:, :3], fixed[:, 3:], parameterization='euler_angles', convention='ZYX')

    rows = []
    journal = (out / 'trials.jsonl').open('x', encoding='utf-8')
    setup = []
    warmed = False
    for view_index, view in enumerate(views):
        sync(); t0 = time.perf_counter()
        gt, x, drr, intr = _load_deepfluoro_view(subject, str(folder), view, H=H, device=device)
        nano_subject, unused, nano, unused_b, iso, ncc = _calibrate_nanodrr_pair(
            str(folder / 'volume.nii.gz'), drr, RigidTransform(canonical.matrix[:1]), intr,
            drr, RigidTransform(canonical.matrix[1:]), intr, device, min_ncc=params['calibration_min_ncc'])
        del unused, unused_b
        sync(); spatial_setup_s = time.perf_counter() - t0; t0 = time.perf_counter()
        pou = PerspectiveSlabFVR.from_diffdrr_subject(subject, grid_blocks=tuple(params['screen_grid']), block_res=params['block_res'],
                                                      pad_mult=params['padding'], use_triton=True).to(device)
        pou.to_precision(torch.bfloat16)
        lattice = pou.cache_diffdrr_geometry(drr, H)
        del drr
        torch.cuda.empty_cache()
        sync(); fourier_setup_s = time.perf_counter() - t0
        setup.append(dict(view=view, spatial_setup_s=spatial_setup_s, fourier_setup_s=fourier_setup_s, calibration_ncc=float(ncc)))

        def spatial(dT, initial):
            image = nano(nano_subject, _diff_pose_to_nano_rt(dT @ initial, iso), n_samples=PROTOCOL['nano_samples'], backend='auto')
            return image, image

        def spectral(dT, initial):
            image = pou._forward_from_lattice(dT @ initial, lattice)
            return image, image

        def run_arms(initial, seeds):
            spat = lambda dT: spatial(dT, initial)
            spec = lambda dT: spectral(dT, initial)
            return (lambda: _optimize_multistart_topk(spat, seeds, x, x, steps['spatial'], **lr_main),
                    lambda: _optimize_multistart_topk(spec, seeds, x, x, steps['screen'], top_k=8, **lr_main),
                    lambda pool, policy: budgeted_polish(spat, pool[:policy['survivors']], x, x, policy['schedule'], **lr_pol))

        if not warmed:  # timed batch sizes, centred on the synthetic canonical pose (never the reference)
            warm_seeds = _sample_multistart_theta(candidates, device, 1, 5., 5., keep_zero=True)
            reference, screen, polish = run_arms(canonical.matrix[:1], warm_seeds)
            sync(); tw = time.perf_counter()
            reference(); pool, _ = screen()
            for policy in policies.values():
                polish(pool, dict(policy, schedule=[(n, 1) for n, _ in policy['schedule']]))
            sync(); warmup_s = time.perf_counter() - tw
            warmed = True

        image, xintr, _ = read_xray(folder / 'xrays' / f'{view}.dcm', crop=profile['crop'],
                                    subtract_background=dataset == 'femur', linearize=True)
        names = list(INITIALIZERS)
        random.Random(53000 + view_index).shuffle(names)
        for name in names:
            spec_model = models[name]
            def infer():
                with torch.no_grad():
                    pred = predict_pose(spec_model['model'], spec_model['config'], image.cpu(), **xintr)
                    return _correct_pose(pred, str(args.warp), str(folder / 'volume.nii.gz'), invert=False)
            prediction, inference_s = timed(infer)
            initial = prediction.matrix.detach().float()
            base_pose = initial[0].cpu().tolist()
            seed = 53000 + view_index * 10 + 1
            seeds = _sample_multistart_theta(candidates, device, seed, sr, st, keep_zero=True)
            base = dict(dataset=dataset, subject='subject01', view=view, development_view=view in DEVELOPMENT_VIEWS[dataset],
                        initializer=name, checkpoint_sha256=spec_model['sha256'], inference_s=inference_s, initial_pose=base_pose,
                        init_mtre_mm=_compute_mtre(RigidTransform(initial), gt, fids),
                        candidate_sha256=hashlib.sha256(seeds.cpu().numpy().tobytes()).hexdigest(),
                        seed_pool_min_mtre_mm=min(_compute_mtre(RigidTransform(_se3_exp(seeds[i:i + 1]) @ initial), gt, fids)
                                                  for i in range(len(seeds))))
            reference, screen, polish = run_arms(initial, seeds)
            def mtre(theta):
                return _compute_mtre(RigidTransform(_se3_exp(theta) @ initial), gt, fids)
            blocks = ['reference', 'hybrid']
            random.Random(seed).shuffle(blocks)
            for block in blocks:
                torch.cuda.reset_peak_memory_stats()
                if block == 'reference':
                    (theta, loss), elapsed = timed(reference)
                    _emit(rows, journal, dict(base, method='spatial-C64', reg_time_s=elapsed, final_edge_loss=float(loss[0]),
                                              final_mtre_mm=mtre(theta[:1]), spatial_candidate_steps=candidates * steps['spatial'],
                                              final_pose=(_se3_exp(theta[:1]) @ initial)[0].cpu().tolist()))
                    continue
                (pool, pool_loss), screen_s = timed(screen)
                pool_mtre = [mtre(pool[i:i + 1]) for i in range(len(pool))]
                order = list(policies)
                random.Random(seed + 7).shuffle(order)
                for key in order:
                    policy = policies[key]
                    result, polish_s = timed(lambda: polish(pool, policy))
                    _emit(rows, journal, dict(base, method=f'hybrid-{key}', reg_time_s=screen_s + polish_s, screen_s=screen_s,
                                              polish_s=polish_s, final_edge_loss=float(result.losses[0]),
                                              final_mtre_mm=mtre(result.theta[:1]), spatial_candidate_steps=result.candidate_steps,
                                              final_pose=(_se3_exp(result.theta[:1]) @ initial)[0].cpu().tolist(),
                                              selected_pool_rank=result.ids[0], screened_pool_mtre_mm=pool_mtre[:policy['survivors']],
                                              screened_pool_loss=pool_loss[:policy['survivors']].tolist()))
        del pou, lattice, nano, nano_subject
        torch.cuda.empty_cache()
    journal.close()
    finite = not any('nonfinite' in r for r in rows)
    result = dict(schema=SCHEMA, status='complete' if finite else 'nonfinite', dataset=dataset, views=views,
                  initializers={k: dict(job=v.format(dataset=dataset), checkpoint_sha256=models[k]['sha256']) for k, v in INITIALIZERS.items()},
                  protocol=dict(candidates=candidates, steps=steps, cloud=dict(tier=tier, rotation_deg=sr, translation_mm=st),
                                policies=policies, height=H, nano_samples=PROTOCOL['nano_samples'], parameters=params, smoke=args.smoke),
                  code_identity=code_identity(), upstream=upstream, warp_sha256=sha256_file(args.warp), view_setup=setup, warmup_s=warmup_s,
                  gpu=dict(name=torch.cuda.get_device_name(), uuid=str(torch.cuda.get_device_properties(0).uuid)),
                  python=platform.python_version(), torch=torch.__version__, rows=rows,
                  limitations=['two exposed development CTs; views are not independent patients',
                               '500-update initializers, not converged published XVR models',
                               'single-view registration; the learned prediction centres a synthetic 64-candidate cloud',
                               'training time comes from the source study measured on a different T4 session',
                               'per-view spatial calibration and Fourier lattice setup are recorded separately and excluded from arm timing'])
    write_result(out, result)
    if not finite:
        raise SystemExit('Nonfinite registration outcome retained in result.json (status nonfinite)')


def _emit(rows, journal, row):
    import torch
    row['peak_allocated_MiB'] = torch.cuda.max_memory_allocated() / 2**20
    row = sanitize(row)
    rows.append(row)
    journal.write(json.dumps(row, allow_nan=False) + '\n')
    journal.flush()
    print(f"{row['dataset']} {row['view']} {row['initializer']:10s} {row['method']:16s} init={row['init_mtre_mm']} "
          f"mTRE={row['final_mtre_mm']} t={row['reg_time_s']:.2f}s" + (f" NONFINITE {row['nonfinite']}" if 'nonfinite' in row else ''), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', choices=('deepfluoro', 'femur'), required=True)
    p.add_argument('--data-root', type=Path, required=True)
    p.add_argument('--checkpoints', type=Path, required=True, help='folder holding <job>.pt private checkpoints')
    p.add_argument('--warp', type=Path, required=True)
    p.add_argument('--upstream', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--views', help='comma-separated view names selected by the launcher from the full catalog')
    p.add_argument('--max-views', type=int)
    p.add_argument('--smoke', action='store_true')
    worker(p.parse_args())


if __name__ == '__main__':
    main()
