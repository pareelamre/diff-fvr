"""Experiment 52: spatial refinement budget and adaptive (successive-halving) polish.

Paired design per registration trial: one shared Fourier screen (PoU-FVR, frozen
J34 settings) produces a top-8 pool; every polish policy in
``refinement_policies.POLICIES`` refines its own prefix of that pool with the
same spatial renderer. The native spatial C64 search (frozen J34 settings) is
the reference arm. Starts, candidate clouds and seeds reuse the frozen J35
coverage roster (DeepFluoro, femur) and the frozen repaired Ljubljana cohort,
so candidate pools are byte-identical to the earlier studies.

Timing: every arm runs in the same worker process on the same GPU; the screen
time is charged to every hybrid policy. A short discarded warmup triggers all
JIT paths before timed trials.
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

ROOT = Path(__file__).resolve().parents[1]
ROSTER = ROOT / 'outputs/coverage-20261130/acquisition-v4/roster.json'
LJ_FREEZE = ROOT / 'docs/plans/2026-12-02-ljubljana-repaired-cohort-freeze.json'
SCHEMA = 'DFVR-EXP52-REFINEMENT-BUDGET-1'
SOURCES = ['experiments/exp52_refinement_budget.py', 'experiments/refinement_policies.py',
           'experiments/exp32_reviewer_rebuttal_gpu.py', 'experiments/exp33_softspot_fixes_gpu.py',
           'experiments/exp37_ljubljana_vessels.py', 'experiments/journal_protocol.py',
           'experiments/coverage.py', 'src/fvr/cone_beam_fvr.py']


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def code_identity():
    """Git provenance plus per-file hashes; the hashes stay authoritative when git is unavailable."""
    identity = dict(source_sha256={s: sha256_file(ROOT / s) for s in SOURCES})
    try:
        identity['commit'] = subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True, stderr=subprocess.STDOUT).strip()
        identity['dirty'] = subprocess.check_output(['git', '-C', str(ROOT), 'status', '--porcelain', '--', 'src', 'experiments'],
                                                    text=True, stderr=subprocess.STDOUT).strip()
    except (OSError, subprocess.CalledProcessError) as exc:
        identity['git_error'] = f'{type(exc).__name__}: {exc}'
    return identity


def sanitize(row):
    """Replace nonfinite floats (nested) with None and list the affected fields, so the row stays valid JSON."""
    bad = []

    def clean(value, path):
        if isinstance(value, float) and not math.isfinite(value):
            bad.append(path)
            return None
        if isinstance(value, list):
            return [clean(v, f'{path}[{i}]') for i, v in enumerate(value)]
        if isinstance(value, dict):
            return {k: clean(v, f'{path}.{k}' if path else k) for k, v in value.items()}
        return value

    row = clean(row, '')
    if bad:
        row['nonfinite'] = bad
    return row


def write_result(out, result):
    """Atomic result write: a crash never leaves a partial result.json behind."""
    tmp = out / 'result.json.tmp'
    with tmp.open('w', encoding='utf-8') as stream:
        json.dump(result, stream, indent=1, allow_nan=False)
    os.replace(tmp, out / 'result.json')


def complete_result(folder, schema, protocol_sha):
    """True only for a parseable, complete result of the requested schema and protocol."""
    try:
        data = json.loads((folder / 'result.json').read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return False
    return data.get('schema') == schema and data.get('status') == 'complete' and data.get('protocol', {}).get('sha256') == protocol_sha


def protocol(smoke):
    from experiments.journal_protocol import PROTOCOL
    from experiments.refinement_policies import POLICIES
    p = dict(schema=SCHEMA, candidates=PROTOCOL['candidates'], tiers=PROTOCOL['tiers'],
             inits_per_tier=PROTOCOL['inits_per_tier'], steps=dict(PROTOCOL['steps']),
             parameters=PROTOCOL['parameters'], nano_samples=PROTOCOL['nano_samples'],
             canonical_poses=PROTOCOL['canonical_poses'], height=PROTOCOL['height'],
             screen_pool=8, policies={k: dict(v) for k, v in POLICIES.items()}, success_mm=2.0,
             ljubljana=dict(scale=10, micro_batch=4, grid_blocks=[4, 4, 4], block_res=64))
    if smoke:
        p.update(candidates=8, inits_per_tier=1, tiers=PROTOCOL['tiers'][:1], height=64, nano_samples=100,
                 steps=dict(PROTOCOL['steps'], spatial=3, screen=3))
        p['policies'] = {k: dict(v, schedule=[(n, max(1, s // 10)) for n, s in v['schedule']]) for k, v in POLICIES.items()}
        p['ljubljana'] = dict(p['ljubljana'], scale=20, block_res=32)
    p['sha256'] = hashlib.sha256(json.dumps(p, sort_keys=True).encode()).hexdigest()
    return p


def load_case(dataset, case_id):
    if dataset == 'ljubljana':
        freeze = json.loads(LJ_FREEZE.read_text())
        if case_id not in freeze['subjects']:
            raise ValueError('Subject outside frozen Ljubljana roster')
        return dict(id=f'ljubljana_{case_id}', dataset='ljubljana', subject=case_id, views=['frontal', 'lateral'],
                    split=freeze['roles'][case_id])
    cases = {c['id']: c for c in json.loads(ROSTER.read_text())['cases']}
    case = cases.get(case_id)
    if case is None or case['dataset'] != dataset:
        raise ValueError('Case outside frozen coverage roster')
    return case


def worker(args):
    import numpy as np
    import torch
    from diffdrr.data import read
    from diffdrr.pose import RigidTransform, convert
    from experiments.coverage import case_seed
    from experiments.exp32_reviewer_rebuttal_gpu import (_compute_mtre, _diff_pose_to_nano_rt, _load_deepfluoro_view,
        _optimize_multistart_microbatched, _sample_multistart_theta, _se3_exp)
    from experiments.exp33_softspot_fixes_gpu import _calibrate_nanodrr_pair, _optimize_multistart_topk
    from experiments.learning_protocol import verify_development_inputs
    from experiments.refinement_policies import budgeted_polish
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
        del dA, dB  # NanoDRR is the spatial renderer; DiffDRR only supplied calibration/geometry.
        if device.type == 'cuda':
            torch.cuda.empty_cache()

    lr_main = dict(lr_rot=params['lr_rotation'], lr_trans=params['lr_translation'])
    lr_pol = dict(lr_rot=params['polish_lr_rotation'], lr_trans=params['polish_lr_translation'])
    index = int(case['subject'].removeprefix('subject'))
    run_reference = not (lj and args.skip_vessel_reference)

    def arms(seeds, initial, initialB):
        spat = lambda dT: spatial(dT, initial, initialB)
        spec = lambda dT: (pou._forward_from_lattice(dT @ initial, latA), pou._forward_from_lattice(dT @ initialB, latB))
        def reference():
            if lj:
                return _optimize_multistart_microbatched(spat, seeds, xA, xB, P['steps']['spatial'], micro_batch=micro, **lr_main)
            return _optimize_multistart_topk(spat, seeds, xA, xB, P['steps']['spatial'], **lr_main)
        def screen():
            return _optimize_multistart_topk(spec, seeds, xA, xB, P['steps']['screen'], top_k=P['screen_pool'], **lr_main)
        def polish(pool, policy):
            return budgeted_polish(spat, pool[:policy['survivors']], xA, xB, policy['schedule'], micro_batch=micro, **lr_pol)
        return reference, screen, polish

    def timed(fn):
        sync(); start = time.perf_counter(); value = fn(); sync()
        return value, time.perf_counter() - start

    def mtre(theta, initial):
        return _compute_mtre(RigidTransform(_se3_exp(theta) @ initial), poseA, fids)

    # Discarded warmup at the timed batch sizes (all candidates, real polish pools) with one-step polish rounds.
    warm_seeds = _sample_multistart_theta(P['candidates'], device, 1, 5., 5., keep_zero=True)
    reference, screen, polish = arms(warm_seeds, poseA.matrix, poseA.matrix @ relative)
    sync(); tw = time.perf_counter()
    if run_reference:
        reference()
    warm_pool, _ = screen()
    for name, policy in P['policies'].items():
        polish(warm_pool, dict(policy, schedule=[(n, 1) for n, _ in policy['schedule']]))
    sync(); warmup_s = time.perf_counter() - tw

    rows = []
    journal = (out / 'trials.jsonl').open('x', encoding='utf-8')
    for tier_index, (tier, rlim, tlim, sr, st) in enumerate(P['tiers']):
        for init_index in range(P['inits_per_tier']):
            rng = np.random.default_rng(seed_base + index * 100 + tier_index * 20 + init_index)
            perturb = np.concatenate([rng.uniform(-rlim, rlim, (1, 3)), rng.uniform(-tlim, tlim, (1, 3))], axis=1)
            perturb = torch.tensor(perturb, device=device, dtype=torch.float32)
            initial = convert(perturb[:, :3], perturb[:, 3:], parameterization='euler_angles', convention='ZYX').matrix @ poseA.matrix
            initialB = initial @ relative
            seeds = _sample_multistart_theta(P['candidates'], device, seed_base + 3000 + index * 100 + tier_index * 20 + init_index,
                                             sr, st, keep_zero=tier == 'bounded')
            reference, screen, polish = arms(seeds, initial, initialB)
            base = dict(case_id=case['id'], dataset=case['dataset'], subject=case['subject'], split=case['split'],
                        pair='+'.join(case['views']), tier=tier, init_idx=init_index + 1,
                        initial_delta=perturb.cpu().tolist(), init_mtre_mm=_compute_mtre(RigidTransform(initial), poseA, fids),
                        candidate_sha256=hashlib.sha256(seeds.cpu().numpy().tobytes()).hexdigest(),
                        seed_pool_min_mtre_mm=min(mtre(seeds[i:i + 1], initial) for i in range(len(seeds))))
            order = ['reference', 'hybrid'] if run_reference else ['hybrid']
            random.Random(seed_base + tier_index * 20 + init_index).shuffle(order)
            for block in order:
                if device.type == 'cuda':
                    torch.cuda.reset_peak_memory_stats()
                if block == 'reference':
                    (theta, loss), elapsed = timed(reference)
                    row = dict(base, method='spatial-C64', reg_time_s=elapsed, final_edge_loss=float(loss[0]),
                               final_mtre_mm=mtre(theta[:1], initial), spatial_candidate_steps=P['candidates'] * P['steps']['spatial'],
                               final_pose=(_se3_exp(theta[:1]) @ initial)[0].cpu().tolist())
                    _emit(rows, journal, row, device)
                    continue
                (pool, pool_loss), screen_s = timed(screen)
                pool_mtre = [mtre(pool[i:i + 1], initial) for i in range(len(pool))]
                names = list(P['policies'])
                random.Random(seed_base + 7 + tier_index * 20 + init_index).shuffle(names)
                for name in names:
                    policy = P['policies'][name]
                    result, polish_s = timed(lambda: polish(pool, policy))
                    row = dict(base, method=f'hybrid-{name}', reg_time_s=screen_s + polish_s, screen_s=screen_s, polish_s=polish_s,
                               final_edge_loss=float(result.losses[0]), final_mtre_mm=mtre(result.theta[:1], initial),
                               final_pose=(_se3_exp(result.theta[:1]) @ initial)[0].cpu().tolist(),
                               spatial_candidate_steps=result.candidate_steps, selected_pool_rank=result.ids[0],
                               screened_pool_mtre_mm=pool_mtre[:policy['survivors']],
                               screened_pool_loss=pool_loss[:policy['survivors']].tolist(),
                               rounds=[dict(kept=r['kept'], steps=r['steps'], survivor_ids=r['survivor_ids'],
                                            end_losses=r['end_losses']) for r in result.rounds])
                    _emit(rows, journal, row, device)
    journal.close()
    finite = not any('nonfinite' in r for r in rows)
    gpu = dict(name=torch.cuda.get_device_name(), uuid=str(torch.cuda.get_device_properties(0).uuid)) if device.type == 'cuda' else None
    result = dict(schema=SCHEMA, status='complete' if finite else 'nonfinite', case=case, protocol=P, code_identity=code_identity(),
                  spatial_setup_s=spatial_setup_s, fourier_setup_s=fourier_setup_s, warmup_s=warmup_s, calibration=calibration,
                  reference_run=run_reference, gpu=gpu, python=platform.python_version(), torch=torch.__version__,
                  input_sha256={n: sha256_file(subj_dir / n) for n in ('volume.nii.gz', 'fiducials.pt')}, rows=rows,
                  limitations=['reference-centred synthetic starts with known relative geometry (frozen J35/LJ convention)',
                               'short discarded warmup instead of a full discarded optimization',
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
    print(f"{row['case_id']} {row['tier']}{row['init_idx']} {row['method']:16s} mTRE={row['final_mtre_mm']} t={row['reg_time_s']:.2f}s"
          + (f" NONFINITE {row['nonfinite']}" if 'nonfinite' in row else ''), flush=True)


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
        cmd = [sys.executable, '-u', '-m', 'experiments.exp52_refinement_budget', '--worker', '--dataset', args.dataset,
               '--case-id', case_id, '--data-root', str(args.data_root), '--output', str(folder), '--device', args.device]
        if args.smoke:
            cmd.append('--smoke')
        if args.skip_vessel_reference:
            cmd.append('--skip-vessel-reference')
        log = args.output / f'{folder.name}.log'
        started = time.perf_counter()
        with log.open('a', encoding='utf-8') as stream:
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
    p.add_argument('--skip-vessel-reference', action='store_true',
                   help='reuse frozen repaired-cohort DiffDRR-C64 rows instead of re-running 11-minute vessel references')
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
