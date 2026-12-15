"""Experiment 54: threshold-free success levers on the frozen biplanar coverage cohort.

Same trials, starts and 64-candidate clouds as exp52 (frozen J35 roster and the
repaired Ljubljana cohort). Per trial, paired arms in one worker process:

  * spatial-C64        native 64-candidate spatial search (frozen J34); vessels reuse the frozen reference
  * spatial-C64-R2     the same followed by up to two re-centred native rounds
  * hybrid-SH80        Fourier screen of the frozen cloud (35 steps, top 8) + K8-SH80 successive halving
  * hybrid-SH80-R2     the same followed by up to two re-centred hybrid rounds
  * hybrid-S256-SH80   Fourier screen of the frozen cloud plus 192 extra candidates from the same
                       distribution (screened in independent 64-candidate chunks) + K8-SH80
  * hybrid-S256-SH80-R2
  * hybrid-SDS-SH80     biplanar spectral decoupled search (spectral_search.spectral_pool): a 7^3 rotation
                       grid (+-15 deg in 5 deg steps, covering the wide-tier 0.2 rad perturbation) rendered
                       forward-only by PoU-FVR, translation triangulated from FFT gradient-correlation peaks
                       of both views through their measured Jacobians (no translation grid), 256 distinct
                       candidates translation-polished and scored exactly; the best 64 replace the frozen
                       cloud ahead of the same screen and K8-SH80. Bone/femur search at H/2, vessels at the
                       loss resolution (thin vessels vanish at half of an already 10x downsampled image)
  * hybrid-SDS-SH80-R2  (re-centred rounds use the bounded-cloud hybrid search, as for hybrid-SH80-R2)

A re-centred round draws a fresh bounded-tier cloud (frozen J34 bounded extent,
candidate 0 = current best) around the current best pose, runs the same search
and keeps its answer only when the registration loss drops by more than
``recentre_tol``; the first non-improving round ends the search
(``success_search.recentred_search``). R2 arms continue the corresponding base
arm, so their time is the base time plus the extra rounds. Reference poses are
used only for mTRE, never inside a search or a stopping decision.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import random
import subprocess
import sys
import time

from experiments.exp52_refinement_budget import complete_result, load_case, sanitize, sha256_file, write_result

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = 'DFVR-EXP54-SUCCESS-LEVERS-1'
SOURCES = ['experiments/exp54_success_levers.py', 'experiments/success_search.py', 'experiments/refinement_policies.py',
           'experiments/spectral_search.py',
           'experiments/exp52_refinement_budget.py', 'experiments/exp32_reviewer_rebuttal_gpu.py',
           'experiments/exp33_softspot_fixes_gpu.py', 'experiments/exp37_ljubljana_vessels.py',
           'experiments/journal_protocol.py', 'experiments/coverage.py', 'src/fvr/cone_beam_fvr.py']


def code_identity():
    identity = dict(source_sha256={s: sha256_file(ROOT / s) for s in SOURCES})
    try:
        identity['commit'] = subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True, stderr=subprocess.STDOUT).strip()
        identity['dirty'] = subprocess.check_output(['git', '-C', str(ROOT), 'status', '--porcelain', '--', 'src', 'experiments'],
                                                    text=True, stderr=subprocess.STDOUT).strip()
    except (OSError, subprocess.CalledProcessError) as exc:
        identity['git_error'] = f'{type(exc).__name__}: {exc}'
    return identity


def protocol(smoke):
    from experiments.journal_protocol import PROTOCOL
    from experiments.refinement_policies import POLICIES
    p = dict(schema=SCHEMA, candidates=PROTOCOL['candidates'], tiers=PROTOCOL['tiers'], inits_per_tier=PROTOCOL['inits_per_tier'],
             steps=dict(PROTOCOL['steps']), parameters=PROTOCOL['parameters'], nano_samples=PROTOCOL['nano_samples'],
             canonical_poses=PROTOCOL['canonical_poses'], height=PROTOCOL['height'], screen_pool=8, screen_chunk=64,
             polish=dict(name='K8-SH80', **POLICIES['K8-SH80']), extra_candidates=192, recentre_rounds=2, recentre_tol=1e-3,
             recentre_tier='bounded', success_mm=2.0, ljubljana=dict(scale=10, micro_batch=4, grid_blocks=[4, 4, 4], block_res=64),
             sds=dict(rotation_deg=15.0, step_deg=5.0, peaks=3, keep=256, height_div=2, chunk=64, delta_mm=10.0, rot_tol_deg=5.0,
                      trans_tol_mm=10.0, translation_iters=1))
    if smoke:
        p.update(candidates=8, inits_per_tier=1, tiers=PROTOCOL['tiers'][:1], height=64, nano_samples=100, screen_chunk=8,
                 extra_candidates=8, steps=dict(PROTOCOL['steps'], spatial=3, screen=3))
        p['polish'] = dict(p['polish'], schedule=[(n, max(1, s // 10)) for n, s in p['polish']['schedule']])
        p['ljubljana'] = dict(p['ljubljana'], scale=20, block_res=32)
        p['sds'] = dict(p['sds'], rotation_deg=5.0, keep=16, chunk=16)
    p['sha256'] = hashlib.sha256(json.dumps(p, sort_keys=True).encode()).hexdigest()
    return p


def worker(args):
    import numpy as np
    import torch
    from diffdrr.data import read
    from diffdrr.pose import RigidTransform, convert
    from experiments.coverage import case_seed
    from experiments.exp32_reviewer_rebuttal_gpu import (_biplanar_edge_loss, _compute_mtre, _diff_pose_to_nano_rt, _load_deepfluoro_view,
        _optimize_multistart_microbatched, _sample_multistart_theta, _se3_exp)
    from experiments.exp33_softspot_fixes_gpu import _calibrate_nanodrr_pair, _optimize_multistart_topk
    from experiments.learning_protocol import verify_development_inputs
    from experiments.refinement_policies import budgeted_polish
    from experiments.spectral_search import rotation_grid, spectral_pool
    from experiments.success_search import expanded_cloud, recentred_search, screen_chunked
    from src.fvr.cone_beam_fvr import PerspectiveSlabFVR

    case = load_case(args.dataset, args.case_id)
    P = protocol(args.smoke)
    device = torch.device(args.device)
    if device.type == 'cpu' and not args.smoke:
        raise ValueError('Full protocol requires CUDA')
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    verify_development_inputs(args.data_root, case['dataset'], case['subject'], case['views'])
    torch.manual_seed(20261205)

    def sync():
        if device.type == 'cuda':
            torch.cuda.synchronize()

    def timed(fn):
        sync(); start = time.perf_counter(); value = fn(); sync()
        return value, time.perf_counter() - start

    lj = case['dataset'] == 'ljubljana'
    subj_dir = args.data_root / case['dataset'] / case['subject']
    subject = read(str(subj_dir / 'volume.nii.gz'), orientation='AP')
    fids = torch.load(subj_dir / 'fiducials.pt', weights_only=True, map_location='cpu').to(device=device, dtype=torch.float32)
    vA, vB = case['views']
    params = P['parameters']
    sync(); t0 = time.perf_counter()
    if lj:
        from experiments.exp37_ljubljana_vessels import load_ljubljana_view
        L = P['ljubljana']
        poseA, xA, dA, metaA = load_ljubljana_view(subject, subj_dir, vA, scale=L['scale'], device=device)
        poseB, xB, dB, metaB = load_ljubljana_view(subject, subj_dir, vB, scale=L['scale'], device=device)
        sizeA, sizeB = (metaA['height'], metaA['width']), (metaB['height'], metaB['width'])
        blocks, block_res, micro = tuple(L['grid_blocks']), L['block_res'], L['micro_batch']
        seed_base = case_seed('ljubljana', case['subject'], case['views'])
    else:
        linear = (case['dataset'], case['subject']) == ('femur', 'subject04')
        poseA, xA, dA, intrA = _load_deepfluoro_view(subject, str(subj_dir), vA, H=P['height'], device=device, already_linearized=linear)
        poseB, xB, dB, intrB = _load_deepfluoro_view(subject, str(subj_dir), vB, H=P['height'], device=device, already_linearized=linear)
        sizeA = sizeB = P['height']
        blocks, block_res, micro = tuple(params['screen_grid']), params['block_res'], None
        seed_base = case['seed']
    relative = poseA.matrix.inverse() @ poseB.matrix
    calibration = None
    if lj:
        def spatial(dT, initial, initialB):
            return dA(RigidTransform(dT @ initial)), dB(RigidTransform(dT @ initialB))
    else:
        fixed = torch.tensor(P['canonical_poses'], device=device, dtype=torch.float32)
        canonical = convert(fixed[:, :3], fixed[:, 3:], parameterization='euler_angles', convention='ZYX')
        nano_subject, unused, nanoA, nanoB, iso, ncc = _calibrate_nanodrr_pair(
            str(subj_dir / 'volume.nii.gz'), dA, RigidTransform(canonical.matrix[:1]), intrA,
            dB, RigidTransform(canonical.matrix[1:]), intrB, device, min_ncc=params['calibration_min_ncc'])
        del unused
        calibration = dict(canonical_ncc=float(ncc))
        backend = 'auto' if device.type == 'cuda' else 'torch'

        def spatial(dT, initial, initialB):
            return (nanoA(nano_subject, _diff_pose_to_nano_rt(dT @ initial, iso), n_samples=P['nano_samples'], backend=backend),
                    nanoB(nano_subject, _diff_pose_to_nano_rt(dT @ initialB, iso), n_samples=P['nano_samples'], backend=backend))
    sync(); spatial_setup_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    pou = PerspectiveSlabFVR.from_diffdrr_subject(subject, grid_blocks=blocks, block_res=block_res, pad_mult=params['padding'],
                                                  use_triton=device.type == 'cuda', **({'energy_thresh': 1e-4} if lj else {})).to(device)
    if device.type == 'cuda':
        pou.to_precision(torch.bfloat16)
    latA = pou.cache_diffdrr_geometry(dA, sizeA)
    latB = pou.cache_diffdrr_geometry(dB, sizeB)
    sync(); fourier_setup_s = time.perf_counter() - t0
    if not lj:
        del dA, dB
        if device.type == 'cuda':
            torch.cuda.empty_cache()
    S = P['sds']
    sync(); t0 = time.perf_counter()
    if lj:  # vessels: search at the loss resolution
        xA_s, xB_s, latA_s, latB_s = xA, xB, latA, latB
    else:  # same loader and preprocessing at H/2, with its own lattices
        H_s = P['height'] // S['height_div']
        unused_pa, xA_s, dA_s, unused_ia = _load_deepfluoro_view(subject, str(subj_dir), vA, H=H_s, device=device, already_linearized=linear)
        unused_pb, xB_s, dB_s, unused_ib = _load_deepfluoro_view(subject, str(subj_dir), vB, H=H_s, device=device, already_linearized=linear)
        latA_s, latB_s = pou.cache_diffdrr_geometry(dA_s, H_s), pou.cache_diffdrr_geometry(dB_s, H_s)
        del dA_s, dB_s, unused_pa, unused_pb, unused_ia, unused_ib
    sync(); sds_setup_s = time.perf_counter() - t0

    lr_main = dict(lr_rot=params['lr_rotation'], lr_trans=params['lr_translation'])
    lr_pol = dict(lr_rot=params['polish_lr_rotation'], lr_trans=params['polish_lr_translation'])
    index = int(case['subject'].removeprefix('subject'))
    run_reference = not (lj and args.skip_vessel_reference)
    schedule = P['polish']['schedule']
    survivors = P['polish']['survivors']
    rc = next(t for t in P['tiers'] if t[0] == P['recentre_tier'])
    rc_rot, rc_trans = rc[3], rc[4]

    def renderers(centre):
        centreB = centre @ relative
        return (lambda dT: spatial(dT, centre, centreB),
                lambda dT: (pou._forward_from_lattice(dT @ centre, latA), pou._forward_from_lattice(dT @ centreB, latB)))

    def native(seeds, centre):
        spat, _ = renderers(centre)
        if lj:
            theta, loss = _optimize_multistart_microbatched(spat, seeds, xA, xB, P['steps']['spatial'], micro_batch=micro, **lr_main)
        else:
            theta, loss = _optimize_multistart_topk(spat, seeds, xA, xB, P['steps']['spatial'], **lr_main)
        return _se3_exp(theta[:1]) @ centre, float(loss[0]), {}

    def hybrid(seeds, centre, rounds=schedule):
        spat, spec = renderers(centre)
        pool, pool_loss = screen_chunked(lambda chunk, k: _optimize_multistart_topk(spec, chunk, xA, xB, P['steps']['screen'], top_k=k, **lr_main),
                                         seeds, top_k=P['screen_pool'], chunk=P['screen_chunk'])
        result = budgeted_polish(spat, pool[:survivors], xA, xB, rounds, micro_batch=micro, **lr_pol)
        pose = _se3_exp(result.theta[:1]) @ centre
        return pose, float(result.losses[0]), dict(selected_pool_rank=result.ids[0], pool=pool[:survivors], pool_loss=pool_loss[:survivors])

    sds_grid = rotation_grid(S['rotation_deg'], S['step_deg'], device=device)

    def sds(centre):
        centreB = centre @ relative

        def render_s(theta):
            dT = _se3_exp(theta)
            return pou._forward_from_lattice(dT @ centre, latA_s), pou._forward_from_lattice(dT @ centreB, latB_s)
        sync(); ts = time.perf_counter()
        pool = spectral_pool(render_s, (xA_s, xB_s), lambda ims: _biplanar_edge_loss(ims[0], ims[1], xA_s, xB_s), sds_grid, (0.0,),
                             peaks=S['peaks'], keep=S['keep'], chunk=S['chunk'], delta_mm=S['delta_mm'],
                             rot_tol=math.radians(S['rot_tol_deg']), trans_tol_mm=S['trans_tol_mm'], translation_iters=S['translation_iters'])
        sync(); pool_s = time.perf_counter() - ts
        pose, loss, info = hybrid(pool.theta[:P['candidates']], centre)
        return pose, loss, dict(info, sds_pool=pool.theta[:P['candidates']], sds_renders=pool.renders, sds_pool_s=pool_s,
                                sds_pool_size=len(pool.theta))

    def stage_for(search, trial_seed):
        def stage(centre, round_index):
            seeds = _sample_multistart_theta(P['candidates'], device, trial_seed + round_index, rc_rot, rc_trans, keep_zero=True)
            pose, loss, info = search(seeds, centre)
            return pose, loss, dict(selected_pool_rank=info.get('selected_pool_rank'), pose=pose)
        return stage

    def mtre_pose(pose):
        return _compute_mtre(RigidTransform(pose), poseA, fids)

    # Discarded warmup at the timed batch sizes (64-candidate screens, 8-candidate polish) with one-step polish rounds.
    warm_seeds = _sample_multistart_theta(P['candidates'], device, 1, 5., 5., keep_zero=True)
    sync(); tw = time.perf_counter()
    if run_reference:
        native(warm_seeds, poseA.matrix)
    hybrid(warm_seeds, poseA.matrix, rounds=[(n, 1) for n, _ in schedule])
    sds(poseA.matrix)  # spectral path at its timed shapes (FFT plans, grid_sample); discarded
    sync(); warmup_s = time.perf_counter() - tw

    rows = []
    journal = (out / 'trials.jsonl').open('x', encoding='utf-8')
    for tier_index, (tier, rlim, tlim, sr, st) in enumerate(P['tiers']):
        for init_index in range(P['inits_per_tier']):
            offset = index * 100 + tier_index * 20 + init_index
            rng = np.random.default_rng(seed_base + offset)
            perturb = np.concatenate([rng.uniform(-rlim, rlim, (1, 3)), rng.uniform(-tlim, tlim, (1, 3))], axis=1)
            perturb = torch.tensor(perturb, device=device, dtype=torch.float32)
            initial = convert(perturb[:, :3], perturb[:, 3:], parameterization='euler_angles', convention='ZYX').matrix @ poseA.matrix
            seeds = _sample_multistart_theta(P['candidates'], device, seed_base + 3000 + offset, sr, st, keep_zero=tier == 'bounded')
            wide = expanded_cloud(seeds, P['extra_candidates'], seed_base + 6000 + offset, sr, st)
            recentre_seed = seed_base + 7000 + index * 100 + tier_index * 20 + init_index * 5
            base = dict(case_id=case['id'], dataset=case['dataset'], subject=case['subject'], split=case['split'],
                        pair='+'.join(case['views']), tier=tier, init_idx=init_index + 1, initial_delta=perturb.cpu().tolist(),
                        init_mtre_mm=mtre_pose(initial), candidate_sha256=hashlib.sha256(seeds.cpu().numpy().tobytes()).hexdigest(),
                        expanded_sha256=hashlib.sha256(wide.cpu().numpy().tobytes()).hexdigest(),
                        seed_pool_min_mtre_mm=min(mtre_pose(_se3_exp(seeds[i:i + 1]) @ initial) for i in range(len(seeds))),
                        expanded_pool_min_mtre_mm=min(mtre_pose(_se3_exp(wide[i:i + 1]) @ initial) for i in range(len(wide))))
            blocks = (['native'] if run_reference else []) + ['hybrid', 'hybrid-S256', 'sds']
            random.Random(seed_base + tier_index * 20 + init_index).shuffle(blocks)
            for block in blocks:
                if device.type == 'cuda':
                    torch.cuda.reset_peak_memory_stats()
                search = native if block == 'native' else (lambda unused, centre: sds(centre)) if block == 'sds' else hybrid
                cloud = wide if block == 'hybrid-S256' else seeds
                name = {'native': 'spatial-C64', 'hybrid': 'hybrid-SH80', 'hybrid-S256': 'hybrid-S256-SH80', 'sds': 'hybrid-SDS-SH80'}[block]
                (pose, loss, info), elapsed = timed(lambda: search(cloud, initial))
                n_candidates = P['candidates'] if block == 'sds' else len(cloud)
                first = dict(base, method=name, reg_time_s=elapsed, final_edge_loss=loss, final_mtre_mm=mtre_pose(pose),
                             final_pose=pose[0].cpu().tolist(), candidates=n_candidates)
                if 'sds_pool' in info:
                    first.update(sds_renders=info['sds_renders'], sds_pool_s=info['sds_pool_s'], sds_pool_size=info['sds_pool_size'],
                                 sds_pool_min_mtre_mm=min(mtre_pose(_se3_exp(info['sds_pool'][i:i + 1]) @ initial)
                                                          for i in range(len(info['sds_pool']))))
                if 'pool' in info:
                    first.update(selected_pool_rank=info['selected_pool_rank'], screened_pool_loss=info['pool_loss'].tolist(),
                                 screened_pool_mtre_mm=[mtre_pose(_se3_exp(info['pool'][i:i + 1]) @ initial) for i in range(len(info['pool']))])
                _emit(rows, journal, first, device)
                round_search = hybrid if block == 'sds' else search  # SDS re-centres with the bounded-cloud hybrid search
                (best, best_loss, trace), extra = timed(lambda: recentred_search(stage_for(round_search, recentre_seed), (pose, loss),
                                                                                  P['recentre_rounds'], P['recentre_tol']))
                trace[0]['mtre_mm'] = first['final_mtre_mm']
                for entry in trace[1:]:
                    entry['mtre_mm'] = mtre_pose(entry.pop('pose'))
                _emit(rows, journal, dict(base, method=f'{name}-R2', reg_time_s=elapsed + extra, recentre_s=extra, final_edge_loss=best_loss,
                                          final_mtre_mm=mtre_pose(best), final_pose=best[0].cpu().tolist(), candidates=n_candidates,
                                          rounds=trace, extra_rounds_run=len(trace) - 1), device)
    journal.close()
    finite = not any('nonfinite' in r for r in rows)
    gpu = dict(name=torch.cuda.get_device_name(), uuid=str(torch.cuda.get_device_properties(0).uuid)) if device.type == 'cuda' else None
    result = dict(schema=SCHEMA, status='complete' if finite else 'nonfinite', case=case, protocol=P, code_identity=code_identity(),
                  spatial_setup_s=spatial_setup_s, fourier_setup_s=fourier_setup_s, sds_setup_s=sds_setup_s, warmup_s=warmup_s,
                  calibration=calibration,
                  reference_run=run_reference, gpu=gpu, python=platform.python_version(), torch=torch.__version__,
                  input_sha256={n: sha256_file(subj_dir / n) for n in ('volume.nii.gz', 'fiducials.pt')}, rows=rows,
                  limitations=['reference-centred synthetic starts with known relative geometry (frozen J35/LJ convention)',
                               'R2 arms continue their base arm; their time includes the base search',
                               'per-device timing only; never pool times across GPUs'])
    write_result(out, result)
    if not finite:
        raise SystemExit('Nonfinite registration outcome retained in result.json (status nonfinite)')


def _emit(rows, journal, row, device):
    import torch
    row['peak_allocated_MiB'] = torch.cuda.max_memory_allocated() / 2**20 if device.type == 'cuda' else None
    row = sanitize(row)
    rows.append(row)
    journal.write(json.dumps(row, allow_nan=False) + '\n')
    journal.flush()
    print(f"{row['case_id']} {row['tier']}{row['init_idx']} {row['method']:22s} mTRE={row['final_mtre_mm']} "
          f"loss={row['final_edge_loss']} t={row['reg_time_s']:.2f}s" + (f" NONFINITE {row['nonfinite']}" if 'nonfinite' in row else ''), flush=True)


def controller(args):
    args.output.mkdir(parents=True, exist_ok=True)
    protocol_sha = protocol(args.smoke)['sha256']
    failures = []
    for case_id in args.case_id:
        folder = args.output / (case_id if args.dataset != 'ljubljana' else f'ljubljana_{case_id}')
        if complete_result(folder, SCHEMA, protocol_sha):
            print('SKIP complete', case_id, flush=True)
            continue
        if folder.exists():
            folder.rename(folder.with_name(folder.name + f'.failed-{int(time.time())}'))
        cmd = [sys.executable, '-u', '-m', 'experiments.exp54_success_levers', '--worker', '--dataset', args.dataset,
               '--case-id', case_id, '--data-root', str(args.data_root), '--output', str(folder), '--device', args.device]
        cmd += ['--smoke'] if args.smoke else []
        cmd += ['--skip-vessel-reference'] if args.skip_vessel_reference else []
        started = time.perf_counter()
        with (args.output / f'{folder.name}.log').open('a', encoding='utf-8') as stream:
            code = subprocess.call(cmd, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, env=dict(os.environ, PYTHONUNBUFFERED='1'))
        print(case_id, 'exit', code, f'{time.perf_counter() - started:.0f}s', flush=True)
        if code:
            failures.append(case_id)
    if failures:
        raise SystemExit(f'Failed cases retained with logs: {failures}')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', choices=('deepfluoro', 'femur', 'ljubljana'), required=True)
    p.add_argument('--case-id', action='append', required=True, help='roster case id, or Ljubljana subject')
    p.add_argument('--data-root', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--skip-vessel-reference', action='store_true', help='reuse the frozen repaired-cohort DiffDRR-C64 rows')
    p.add_argument('--worker', action='store_true')
    args = p.parse_args()
    if args.worker:
        if len(args.case_id) != 1:
            raise ValueError('One case per worker')
        args.case_id = args.case_id[0]
        worker(args)
    else:
        controller(args)


if __name__ == '__main__':
    main()
