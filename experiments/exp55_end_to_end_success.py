"""Experiment 55: success levers for the end-to-end (learned initializer -> refinement) pipeline.

Starts from the XVR predictions recorded by exp53 (the same three 500-update
initializers, same views, same wide-tier candidate clouds and seeds), so no
checkpoint is needed here: predictions are deterministic, and their measured
inference time is carried over from exp53. Single-view registration as in
exp53. Paired arms per (view, initializer), in one worker process:

  * spatial-C64          native 64-candidate wide-tier search (exp53 reference, re-timed on this device)
  * hybrid-SH80          Fourier screen of the wide cloud (35 steps, top 8) + K8-SH80
  * hybrid-SH80-R2       the same + up to two re-centred rounds (success_search.recentred_search)
  * hybrid-G1024-SH80    two-stage global Fourier screen: the wide cloud plus 960 candidates from a
                         20 deg / 100 mm box (sized to contain every recorded exp53 prediction error),
                         15 steps keep 64, then 35 steps keep 8, then K8-SH80
  * hybrid-G1024-SH80-R2
  * hybrid-SDS-SH80      spectral decoupled search (spectral_search.spectral_pool): a 9^3 rotation grid
                         (+-20 deg, 5 deg steps) x 9 depths (+-100 mm, 25 mm steps) rendered forward-only by
                         PoU-FVR at H/2, lateral translation solved by FFT gradient correlation through the
                         measured image Jacobian, 256 distinct candidates translation-polished and scored
                         exactly; its best 64 replace the random cloud ahead of the same screen and K8-SH80
  * hybrid-SDS-SH80-R2

Evaluation-only fields per view, computed after every arm of that view: the
registration loss at the reference pose and an oracle polish started at the
reference pose (shows the single-view precision floor). Reference poses never
enter a search, a selection or a stopping decision.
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

from experiments.exp52_refinement_budget import complete_result, sanitize, sha256_file, write_result

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = 'DFVR-EXP55-END-TO-END-SUCCESS-1'
INPUTS = ROOT / 'outputs/refinement-budget-20261205/colab-end-to-end/exp55-inputs.json'
SOURCES = ['experiments/exp55_end_to_end_success.py', 'experiments/success_search.py', 'experiments/refinement_policies.py',
           'experiments/spectral_search.py',
           'experiments/exp32_reviewer_rebuttal_gpu.py', 'experiments/exp33_softspot_fixes_gpu.py',
           'experiments/journal_protocol.py', 'src/fvr/cone_beam_fvr.py']


def code_identity():
    identity = dict(source_sha256={s: sha256_file(ROOT / s) for s in SOURCES})
    try:
        identity['commit'] = subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True, stderr=subprocess.STDOUT).strip()
    except (OSError, subprocess.CalledProcessError) as exc:
        identity['git_error'] = f'{type(exc).__name__}: {exc}'
    return identity


def make_inputs(results, out):
    """Freeze the exp53 predictions (per dataset: ordered views; per view and initializer: pose and timing)."""
    frozen = {}
    for path in results:
        data = json.loads(path.read_text(encoding='utf-8'))
        if data.get('schema') != 'DFVR-EXP53-END-TO-END-1' or data.get('status') != 'complete':
            raise ValueError(f'Not a complete exp53 result: {path}')
        predictions = {}
        for row in data['rows']:
            if row['method'] != 'spatial-C64':
                continue
            key = f"{row['view']}/{row['initializer']}"
            if key in predictions:
                raise ValueError(f'Duplicate exp53 prediction {key}')
            predictions[key] = {k: row[k] for k in ('initial_pose', 'inference_s', 'init_mtre_mm', 'checkpoint_sha256', 'candidate_sha256',
                                                   'final_mtre_mm', 'reg_time_s')}
        if len(predictions) != 3 * len(data['views']):
            raise ValueError(f"Expected three predictions per view in {path}")
        frozen[data['dataset']] = dict(views=data['views'], exp53_result_sha256=sha256_file(path), initializers=data['initializers'],
                                       gpu=data['gpu'], predictions=predictions)
    out.write_text(json.dumps(frozen, indent=1, sort_keys=True), encoding='utf-8')
    print(out, sha256_file(out))


def protocol(smoke):
    from experiments.journal_protocol import PROTOCOL
    from experiments.refinement_policies import POLICIES
    p = dict(schema=SCHEMA, inputs_sha256=sha256_file(INPUTS), candidates=PROTOCOL['candidates'], wide_tier=PROTOCOL['tiers'][1],
             recentre_tier=PROTOCOL['tiers'][0], steps=dict(PROTOCOL['steps']), parameters=PROTOCOL['parameters'],
             nano_samples=PROTOCOL['nano_samples'], canonical_poses=PROTOCOL['canonical_poses'], height=PROTOCOL['height'],
             screen_pool=8, screen_chunk=64, polish=dict(name='K8-SH80', **POLICIES['K8-SH80']), recentre_rounds=2, recentre_tol=1e-3,
             global_extra=960, global_rotation_deg=20.0, global_translation_mm=100.0, global_steps=15, global_keep=64,
             oracle_polish_steps=40, success_mm=2.0,
             sds=dict(rotation_deg=20.0, step_deg=5.0, depths_mm=[float(d) for d in range(-100, 101, 25)], peaks=3, keep=256,
                      height_div=2, chunk=64, delta_mm=10.0, rot_tol_deg=5.0, trans_tol_mm=10.0, translation_iters=1))
    if smoke:
        p.update(candidates=8, height=64, nano_samples=100, screen_chunk=8, global_extra=8, global_keep=8, oracle_polish_steps=2,
                 steps=dict(PROTOCOL['steps'], spatial=3, screen=3), global_steps=2)
        p['sds'] = dict(p['sds'], rotation_deg=5.0, depths_mm=[-25.0, 0.0, 25.0], keep=16, chunk=16)
        p['polish'] = dict(p['polish'], schedule=[(n, max(1, s // 10)) for n, s in p['polish']['schedule']])
    p['sha256'] = hashlib.sha256(json.dumps(p, sort_keys=True).encode()).hexdigest()
    return p


def worker(args):
    import torch
    from diffdrr.data import read
    from diffdrr.pose import RigidTransform, convert
    from experiments.exp32_reviewer_rebuttal_gpu import (_biplanar_edge_loss, _compute_mtre, _diff_pose_to_nano_rt,
        _load_deepfluoro_view, _sample_multistart_theta, _se3_exp)
    from experiments.exp33_softspot_fixes_gpu import _calibrate_nanodrr_pair, _optimize_multistart_topk
    from experiments.learning_protocol import verify_development_inputs
    from experiments.refinement_policies import budgeted_polish
    from experiments.spectral_search import rotation_grid, spectral_pool
    from experiments.success_search import expanded_cloud, recentred_search, screen_chunked
    from src.fvr.cone_beam_fvr import PerspectiveSlabFVR

    P = protocol(args.smoke)
    frozen = json.loads(INPUTS.read_text(encoding='utf-8'))[args.dataset]
    subject_name, views = args.case_id.split('@')
    views = views.split('+')
    if subject_name != 'subject01' or not set(views) <= set(frozen['views']):
        raise ValueError('Views must come from the frozen exp53 view list of subject01')
    device = torch.device(args.device)
    if device.type == 'cpu' and not args.smoke:
        raise ValueError('Full protocol requires CUDA')
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    folder = args.data_root / args.dataset / 'subject01'
    verify_development_inputs(args.data_root, args.dataset, 'subject01', views)
    torch.manual_seed(20261205)

    def sync():
        if device.type == 'cuda':
            torch.cuda.synchronize()

    def timed(fn):
        sync(); start = time.perf_counter(); value = fn(); sync()
        return value, time.perf_counter() - start

    params = P['parameters']
    H = P['height']
    backend = 'auto' if device.type == 'cuda' else 'torch'
    _, _, _, wide_rot, wide_trans = P['wide_tier']
    _, _, _, rc_rot, rc_trans = P['recentre_tier']
    lr_main = dict(lr_rot=params['lr_rotation'], lr_trans=params['lr_translation'])
    lr_pol = dict(lr_rot=params['polish_lr_rotation'], lr_trans=params['polish_lr_translation'])
    schedule, survivors = P['polish']['schedule'], P['polish']['survivors']
    subject = read(str(folder / 'volume.nii.gz'), orientation='AP')
    fids = torch.load(folder / 'fiducials.pt', weights_only=True, map_location='cpu').float().to(device)
    fixed = torch.tensor(P['canonical_poses'], device=device, dtype=torch.float32)
    canonical = convert(fixed[:, :3], fixed[:, 3:], parameterization='euler_angles', convention='ZYX')

    rows, setups = [], []
    journal = (out / 'trials.jsonl').open('x', encoding='utf-8')
    warmup_s = None
    for view in views:
        view_index = frozen['views'].index(view)  # seeds follow the exp53 full-list position, not this job's subset
        sync(); t0 = time.perf_counter()
        gt, x, drr, intr = _load_deepfluoro_view(subject, str(folder), view, H=H, device=device)
        nano_subject, unused, nano, unused_b, iso, ncc = _calibrate_nanodrr_pair(
            str(folder / 'volume.nii.gz'), drr, RigidTransform(canonical.matrix[:1]), intr,
            drr, RigidTransform(canonical.matrix[1:]), intr, device, min_ncc=params['calibration_min_ncc'])
        del unused, unused_b
        sync(); spatial_setup_s = time.perf_counter() - t0; t0 = time.perf_counter()
        pou = PerspectiveSlabFVR.from_diffdrr_subject(subject, grid_blocks=tuple(params['screen_grid']), block_res=params['block_res'],
                                                      pad_mult=params['padding'], use_triton=device.type == 'cuda').to(device)
        if device.type == 'cuda':
            pou.to_precision(torch.bfloat16)
        lattice = pou.cache_diffdrr_geometry(drr, H)
        del drr
        sync(); fourier_setup_s = time.perf_counter() - t0; t0 = time.perf_counter()
        H_s = H // P['sds']['height_div']  # SDS search resolution: same loader, same preprocessing, its own lattice
        unused_gt, x_s, drr_s, unused_intr = _load_deepfluoro_view(subject, str(folder), view, H=H_s, device=device)
        lattice_s = pou.cache_diffdrr_geometry(drr_s, H_s)
        del drr_s, unused_gt, unused_intr
        sync(); sds_setup_s = time.perf_counter() - t0
        setups.append(dict(view=view, spatial_setup_s=spatial_setup_s, fourier_setup_s=fourier_setup_s, sds_setup_s=sds_setup_s,
                           calibration_ncc=float(ncc)))

        def renderers(centre):
            def spat(dT):
                image = nano(nano_subject, _diff_pose_to_nano_rt(dT @ centre, iso), n_samples=P['nano_samples'], backend=backend)
                return image, image

            def spec(dT):
                image = pou._forward_from_lattice(dT @ centre, lattice)
                return image, image
            return spat, spec

        def native(seeds, centre):
            spat, _ = renderers(centre)
            theta, loss = _optimize_multistart_topk(spat, seeds, x, x, P['steps']['spatial'], **lr_main)
            return _se3_exp(theta[:1]) @ centre, float(loss[0]), {}

        def screen(spec, seeds, steps, keep):
            return screen_chunked(lambda chunk, k: _optimize_multistart_topk(spec, chunk, x, x, steps, top_k=k, **lr_main),
                                  seeds, top_k=keep, chunk=P['screen_chunk'])

        def hybrid(seeds, centre, rounds=schedule, global_stage=False):
            spat, spec = renderers(centre)
            if global_stage:
                seeds, _ = screen(spec, seeds, P['global_steps'], P['global_keep'])
            pool, pool_loss = screen(spec, seeds, P['steps']['screen'], P['screen_pool'])
            result = budgeted_polish(spat, pool[:survivors], x, x, rounds, **lr_pol)
            return (_se3_exp(result.theta[:1]) @ centre, float(result.losses[0]),
                    dict(selected_pool_rank=result.ids[0], pool=pool[:survivors], pool_loss=pool_loss[:survivors]))

        sds_grid = rotation_grid(P['sds']['rotation_deg'], P['sds']['step_deg'], device=device)

        def sds(centre):
            def render_s(theta):
                return (pou._forward_from_lattice(_se3_exp(theta) @ centre, lattice_s),)
            S = P['sds']
            sync(); ts = time.perf_counter()
            pool = spectral_pool(render_s, (x_s,), lambda ims: _biplanar_edge_loss(ims[0], ims[0], x_s, x_s), sds_grid, S['depths_mm'],
                                 peaks=S['peaks'], keep=S['keep'], chunk=S['chunk'], delta_mm=S['delta_mm'],
                                 rot_tol=math.radians(S['rot_tol_deg']), trans_tol_mm=S['trans_tol_mm'], translation_iters=S['translation_iters'])
            sync(); pool_s = time.perf_counter() - ts
            pose, loss, info = hybrid(pool.theta[:P['candidates']], centre)
            return pose, loss, dict(info, sds_pool=pool.theta[:P['candidates']], sds_renders=pool.renders, sds_pool_s=pool_s,
                                    sds_pool_size=len(pool.theta))

        def stage_for(search, seed):
            def stage(centre, round_index):
                seeds = _sample_multistart_theta(P['candidates'], device, seed + round_index, rc_rot, rc_trans, keep_zero=True)
                pose, loss, info = search(seeds, centre)
                return pose, loss, dict(selected_pool_rank=info.get('selected_pool_rank'), pose=pose)
            return stage

        def mtre_pose(pose):
            return _compute_mtre(RigidTransform(pose), gt, fids)

        if warmup_s is None:  # discarded warmup at the timed batch sizes, centred on the synthetic canonical pose
            warm = _sample_multistart_theta(P['candidates'], device, 1, 5., 5., keep_zero=True)
            sync(); tw = time.perf_counter()
            native(warm, canonical.matrix[:1])
            hybrid(warm, canonical.matrix[:1], rounds=[(n, 1) for n, _ in schedule])
            sds(canonical.matrix[:1])  # spectral path at its timed shapes (FFT plans, grid_sample)
            sync(); warmup_s = time.perf_counter() - tw

        names = sorted(frozen['initializers'])
        random.Random(55000 + view_index).shuffle(names)
        for name in names:
            pred = frozen['predictions'][f'{view}/{name}']
            initial = torch.tensor([pred['initial_pose']], device=device, dtype=torch.float32)
            seeds = _sample_multistart_theta(P['candidates'], device, 53000 + view_index * 10 + 1, wide_rot, wide_trans, keep_zero=True)
            if hashlib.sha256(seeds.cpu().numpy().tobytes()).hexdigest() != pred['candidate_sha256'] and not args.smoke:
                raise ValueError(f'Wide cloud differs from exp53 for {view}/{name}')
            cloud = expanded_cloud(seeds, P['global_extra'], 55000 + view_index * 10 + 1, P['global_rotation_deg'], P['global_translation_mm'])
            init_mtre = mtre_pose(initial)
            if abs(init_mtre - pred['init_mtre_mm']) > 1e-3 and not args.smoke:
                raise ValueError(f'Recorded prediction does not reproduce exp53 start for {view}/{name}')
            base = dict(dataset=args.dataset, subject='subject01', view=view, view_index=view_index, initializer=name,
                        checkpoint_sha256=pred['checkpoint_sha256'], inference_s=pred['inference_s'], initial_pose=pred['initial_pose'],
                        init_mtre_mm=init_mtre, candidate_sha256=pred['candidate_sha256'],
                        global_cloud_sha256=hashlib.sha256(cloud.cpu().numpy().tobytes()).hexdigest(),
                        seed_pool_min_mtre_mm=min(mtre_pose(_se3_exp(seeds[i:i + 1]) @ initial) for i in range(len(seeds))),
                        global_pool_min_mtre_mm=min(mtre_pose(_se3_exp(cloud[i:i + 1]) @ initial) for i in range(len(cloud))))
            recentre_seed = 57000 + view_index * 10
            blocks = ['native', 'hybrid', 'global', 'sds']
            random.Random(f'{view_index}/{name}').shuffle(blocks)
            for block in blocks:
                if device.type == 'cuda':
                    torch.cuda.reset_peak_memory_stats()
                if block == 'native':
                    (pose, loss, info), elapsed = timed(lambda: native(seeds, initial))
                    _emit(rows, journal, dict(base, method='spatial-C64', reg_time_s=elapsed, final_edge_loss=loss, final_mtre_mm=mtre_pose(pose),
                                              final_pose=pose[0].cpu().tolist(), candidates=len(seeds)), device)
                    continue
                use_global = block == 'global'
                label = {'hybrid': 'hybrid-SH80', 'global': 'hybrid-G1024-SH80', 'sds': 'hybrid-SDS-SH80'}[block]
                if block == 'sds':
                    (pose, loss, info), elapsed = timed(lambda: sds(initial))
                    extra_fields = dict(candidates=P['candidates'], sds_renders=info['sds_renders'], sds_pool_s=info['sds_pool_s'],
                                        sds_pool_size=info['sds_pool_size'],
                                        sds_pool_min_mtre_mm=min(mtre_pose(_se3_exp(info['sds_pool'][i:i + 1]) @ initial)
                                                                 for i in range(len(info['sds_pool']))))
                else:
                    search = (lambda s, c: hybrid(s, c, global_stage=True)) if use_global else hybrid
                    (pose, loss, info), elapsed = timed(lambda: search(cloud if use_global else seeds, initial))
                    extra_fields = dict(candidates=len(cloud if use_global else seeds))
                _emit(rows, journal, dict(base, method=label, reg_time_s=elapsed, final_edge_loss=loss, final_mtre_mm=mtre_pose(pose),
                                          final_pose=pose[0].cpu().tolist(), **extra_fields,
                                          selected_pool_rank=info['selected_pool_rank'], screened_pool_loss=info['pool_loss'].tolist(),
                                          screened_pool_mtre_mm=[mtre_pose(_se3_exp(info['pool'][i:i + 1]) @ initial) for i in range(len(info['pool']))]),
                      device)
                (best, best_loss, trace), extra = timed(lambda: recentred_search(stage_for(hybrid, recentre_seed), (pose, loss),
                                                                                  P['recentre_rounds'], P['recentre_tol']))
                trace[0]['mtre_mm'] = mtre_pose(pose)
                for entry in trace[1:]:
                    entry['mtre_mm'] = mtre_pose(entry.pop('pose'))
                _emit(rows, journal, dict(base, method=f'{label}-R2', reg_time_s=elapsed + extra, recentre_s=extra, final_edge_loss=best_loss,
                                          final_mtre_mm=mtre_pose(best), final_pose=best[0].cpu().tolist(),
                                          candidates=extra_fields['candidates'], rounds=trace, extra_rounds_run=len(trace) - 1), device)
        # Evaluation only, after every arm of this view: loss at the reference pose and an oracle polish from it.
        spat_gt, _ = renderers(gt.matrix)
        with torch.no_grad():
            image, _ = spat_gt(torch.eye(4, device=device)[None])
            reference_loss = float(_biplanar_edge_loss(image, image, x, x)[0])
        theta, oracle_loss = _optimize_multistart_topk(spat_gt, torch.zeros(1, 6, device=device), x, x, P['oracle_polish_steps'], **lr_pol)
        setups[-1].update(reference_loss=reference_loss, oracle_polish_loss=float(oracle_loss[0]),
                          oracle_polish_mtre_mm=mtre_pose(_se3_exp(theta[:1]) @ gt.matrix))
        del pou, lattice, lattice_s, nano, nano_subject
        if device.type == 'cuda':
            torch.cuda.empty_cache()
    journal.close()
    finite = not any('nonfinite' in r for r in rows)
    gpu = dict(name=torch.cuda.get_device_name(), uuid=str(torch.cuda.get_device_properties(0).uuid)) if device.type == 'cuda' else None
    result = dict(schema=SCHEMA, status='complete' if finite else 'nonfinite', dataset=args.dataset, views=views, protocol=P,
                  code_identity=code_identity(), view_setup=sanitize(dict(v=setups))['v'], warmup_s=warmup_s, gpu=gpu,
                  python=platform.python_version(), torch=torch.__version__,
                  input_sha256={n: sha256_file(folder / n) for n in ('volume.nii.gz', 'fiducials.pt')}, rows=rows,
                  limitations=['predictions and their inference time are carried over from exp53 (Colab T4)',
                               'two exposed development CTs; views are not independent patients',
                               'R2 arms continue their base arm; their time includes the base search',
                               'reference loss and oracle polish are evaluation-only diagnostics'])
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
    print(f"{row['dataset']} {row['view']} {row['initializer']:10s} {row['method']:20s} init={row['init_mtre_mm']:.1f} "
          f"mTRE={row['final_mtre_mm']} loss={row['final_edge_loss']} t={row['reg_time_s']:.2f}s"
          + (f" NONFINITE {row['nonfinite']}" if 'nonfinite' in row else ''), flush=True)


def controller(args):
    args.output.mkdir(parents=True, exist_ok=True)
    protocol_sha = protocol(args.smoke)['sha256']
    failures = []
    for case_id in args.case_id:
        folder = args.output / case_id.replace('@', '_').replace('+', '-')
        if complete_result(folder, SCHEMA, protocol_sha):
            print('SKIP complete', case_id, flush=True)
            continue
        if folder.exists():
            folder.rename(folder.with_name(folder.name + f'.failed-{int(time.time())}'))
        cmd = [sys.executable, '-u', '-m', 'experiments.exp55_end_to_end_success', '--worker', '--dataset', args.dataset,
               '--case-id', case_id, '--data-root', str(args.data_root), '--output', str(folder), '--device', args.device]
        cmd += ['--smoke'] if args.smoke else []
        started = time.perf_counter()
        with (args.output / f'{folder.name}.log').open('a', encoding='utf-8') as stream:
            code = subprocess.call(cmd, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, env=dict(os.environ, PYTHONUNBUFFERED='1'))
        print(case_id, 'exit', code, f'{time.perf_counter() - started:.0f}s', flush=True)
        if code:
            failures.append(case_id)
    if failures:
        raise SystemExit(f'Failed jobs retained with logs: {failures}')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--make-inputs', type=Path, nargs='+', help='exp53 result.json files to freeze into the exp55 input file')
    p.add_argument('--dataset', choices=('deepfluoro', 'femur'))
    p.add_argument('--case-id', action='append', help="'subject01@<view>+<view>...' (views from the exp53 list)")
    p.add_argument('--data-root', type=Path)
    p.add_argument('--output', type=Path)
    p.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--skip-vessel-reference', action='store_true', help='accepted for launcher compatibility; no vessels here')
    p.add_argument('--worker', action='store_true')
    args = p.parse_args()
    if args.make_inputs:
        make_inputs(args.make_inputs, INPUTS)
        return
    if not (args.dataset and args.case_id and args.data_root and args.output):
        p.error('--dataset, --case-id, --data-root and --output are required')
    if args.worker:
        if len(args.case_id) != 1:
            raise ValueError('One job per worker')
        args.case_id = args.case_id[0]
        worker(args)
    else:
        controller(args)


if __name__ == '__main__':
    main()
