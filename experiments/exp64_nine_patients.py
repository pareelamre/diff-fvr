"""Experiment 64: the single-view XVR -> refinement pipeline on the nine remaining bone patients.

Plan: docs/plans/2026-12-07-exp64-nine-patient-extension.md. Patients DeepFluoro subject02-06 and femur subject02-05;
views and input identities frozen in the exp64 roster before any run. Per patient, on one GPU:

  train      two 500-update XVR initializers with subject01's unchanged recipe (native cached and Fourier2: the exp50
             worker through the exp51 allocator wrapper, cold compile caches), back to back, order counterbalanced
  register   for every rostered view, each initializer's prediction (exp53's inference path), then two arms per start,
             paired in one process and in seeded order:
               * xvr-pyramid      pinned XVR Register native pyramid (the traditional refinement)
               * fourier-pyramid  exp55 spectral search + Fourier screen, then the same pyramid; charged the search time
  aggregate  the preregistered endpoints and decision rules over the nine patients

Reference poses are used only for mTRE, never for a search, a selection or a stopping decision.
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

from experiments.aggregate_exp52_53 import median, sign_test_p
from experiments.allocator_training_protocol import ALLOCATOR, CACHES, PLAN as COMPARISON_PLAN
from experiments.exp52_refinement_budget import sanitize, sha256_file, write_result
from experiments.learning_protocol import CATALOG_LF_SHA256, EXP64_ROSTER, json_safe, write_new

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = 'DFVR-EXP64-NINE-PATIENTS-1'
ROSTER_SCHEMA = 'DFVR-EXP64-ROSTER-1'
ROSTER = ROOT / EXP64_ROSTER
CATALOG = ROOT / 'outputs/coverage-20261130/acquisition-v4/catalog.json'
PLAN = 'docs/plans/2026-12-07-exp64-nine-patient-extension.md'
HF_REPO = 'eigenvivek/xvr-data'
HF_REVISION = '7a46053ffba5cd3e10779b27cb0d010d0c06178b'
VIEW_RULE = 'femur: every acquired view; deepfluoro: every fifth acquired view in sorted order (no development views)'
PATIENTS = tuple([('deepfluoro', f'subject0{i}') for i in range(2, 7)] + [('femur', f'subject0{i}') for i in range(2, 6)])
KERNELS = {'a': PATIENTS[:5] + (('femur', 'subject05'),), 'b': PATIENTS[5:8]}
INITIALIZERS = {'native': 'cached', 'fourier': 'fourier2'}  # exp64 initializer -> exp50 training arm
ARMS = ('xvr-pyramid', 'fourier-pyramid')
SUCCESS_MM = 2.0
START_TOL_MM = 0.01
MARGIN = 0.10
BOOTSTRAP, BOOTSTRAP_SEED = 10000, 64
FEMUR_ALPHA, FEMUR_MIN_PATIENTS = 0.05, 3
# 2000 (exp65): exp64's slowest whole training job was 556 s at 500 updates, about 2230 s at 2000; 6000 s leaves 2.7x.
TRAIN_TIMEOUT_S = {32: 600, 110: 600, 500: 1800, 2000: 6000}
SOURCES = ['experiments/exp64_nine_patients.py', 'experiments/exp61_staged_pipeline.py', 'experiments/exp55_end_to_end_success.py',
           'experiments/spectral_search.py', 'experiments/success_search.py', 'experiments/exp32_reviewer_rebuttal_gpu.py',
           'experiments/exp33_softspot_fixes_gpu.py', 'experiments/exp43_native_registration.py', 'experiments/validation_protocol.py',
           'experiments/learning_protocol.py', 'experiments/exp36_xvr_learning.py', 'experiments/journal_protocol.py',
           'experiments/exp50_fourier_training_speed.py', 'experiments/exp51_fourier_training_comparison.py',
           'experiments/allocator_training_protocol.py', 'experiments/fourier_frequency_inputs.py', 'src/fvr/cone_beam_fvr.py', EXP64_ROSTER]


# ---------------------------------------------------------------------------------------------------- roster

def select_views(dataset, available):
    views = sorted(available)
    if not views or len(set(views)) != len(views):
        raise ValueError('Acquired views must be distinct and non-empty')
    return views if dataset == 'femur' else views[::5]


def acquired_views(paths, dataset, subject):
    prefix = f'{dataset}/{subject}/xrays/'

    def stems(ext):
        return {p[len(prefix):-len(ext)] for p in paths if p.startswith(prefix) and p.endswith(ext) and '/' not in p[len(prefix):]}
    images, poses = stems('.dcm'), stems('.pt')
    if images != poses:
        raise ValueError(f'{dataset}/{subject}: acquired images and poses differ')
    return sorted(images)


def load_catalog():
    raw = CATALOG.read_bytes()
    if hashlib.sha256(raw.replace(b'\r\n', b'\n')).hexdigest() != CATALOG_LF_SHA256:
        raise ValueError('exp64 requires the pinned acquisition catalog')
    catalog = json.loads(raw)
    if (catalog['repo'], catalog['revision']) != (HF_REPO, HF_REVISION):
        raise ValueError('Catalog repository or revision differs from the plan')
    return {e['path']: e for e in catalog['files']}


def build_roster(entries, warps, masks):
    """``warps``: sha256 of each verified warp file; ``masks``: path, size and LFS sha256 of each label mask."""
    patients = {}
    for dataset, subject in PATIENTS:
        key = f'{dataset}/{subject}'
        patients[key] = dict(dataset=dataset, subject=subject, views=select_views(dataset, acquired_views(entries, dataset, subject)),
                             warp_size=entries[f'{key}/warp.txt']['size'], warp_sha256=warps[key], mask=masks[key])
    return dict(schema=ROSTER_SCHEMA, plan=PLAN, catalog_lf_sha256=CATALOG_LF_SHA256, hf_repo=HF_REPO, hf_revision=HF_REVISION,
                view_rule=VIEW_RULE, patients=patients)


def check_roster(roster, entries):
    def digest(value):
        return isinstance(value, str) and len(value) == 64 and all(c in '0123456789abcdef' for c in value)
    header = dict(schema=ROSTER_SCHEMA, plan=PLAN, catalog_lf_sha256=CATALOG_LF_SHA256, hf_repo=HF_REPO, hf_revision=HF_REVISION, view_rule=VIEW_RULE)
    if {k: roster.get(k) for k in header} != header:
        raise ValueError('Roster header differs from the plan')
    if set(roster.get('patients', {})) != {f'{d}/{s}' for d, s in PATIENTS}:
        raise ValueError('Roster patients differ from the plan')
    for dataset, subject in PATIENTS:
        key = f'{dataset}/{subject}'
        p = roster['patients'][key]
        if (p.get('dataset'), p.get('subject')) != (dataset, subject):
            raise ValueError(f'{key}: roster entry names another patient')
        if p.get('views') != select_views(dataset, acquired_views(entries, dataset, subject)):
            raise ValueError(f'{key}: views differ from the frozen rule')
        if p.get('warp_size') != entries[f'{key}/warp.txt']['size'] or not digest(p.get('warp_sha256')):
            raise ValueError(f'{key}: warp identity malformed')
        mask = p.get('mask') or {}
        if mask.get('path') != f'{key}/mask.nii.gz' or not digest(mask.get('sha256')) or not isinstance(mask.get('size'), int) \
                or not 0 < mask['size'] <= 8 * 1024 * 1024:
            raise ValueError(f'{key}: mask identity malformed')
    return roster


def make_roster(args):
    """Freeze the roster once: views from the catalog, warp bytes verified against it, mask hashes from LFS metadata."""
    from huggingface_hub import HfApi, hf_hub_download
    from experiments.prepare_coverage import verify_entry
    entries = load_catalog()
    paths = [f'{d}/{s}/mask.nii.gz' for d, s in PATIENTS]
    infos = {i.path: i for i in HfApi().get_paths_info(HF_REPO, paths, repo_type='dataset', revision=HF_REVISION, expand=True, token=False)}
    masks, warps = {}, {}
    for dataset, subject in PATIENTS:
        key = f'{dataset}/{subject}'
        info = infos.get(f'{key}/mask.nii.gz')
        if info is None or info.lfs is None:
            raise ValueError(f'{key}: mask missing from {HF_REPO}@{HF_REVISION}')
        masks[key] = dict(path=info.path, size=int(info.size), sha256=info.lfs.sha256)
        entry = entries[f'{key}/warp.txt']
        warp = Path(hf_hub_download(HF_REPO, entry['path'], repo_type='dataset', revision=HF_REVISION, token=False, cache_dir=args.cache))
        verify_entry(entry, warp)
        warps[key] = sha256_file(warp)
    roster = check_roster(build_roster(entries, warps, masks), entries)
    with ROSTER.open('x', encoding='utf-8', newline='\n') as handle:
        handle.write(json.dumps(roster, indent=1, sort_keys=True) + '\n')
    print(ROSTER, {k: len(v['views']) for k, v in roster['patients'].items()})


# ---------------------------------------------------------------------------------------------------- training

def training_order(index):
    """Counterbalanced: native first on a kernel's 1st, 3rd, ... patient, Fourier first on the others."""
    return ('cached', 'fourier2') if index % 2 == 0 else ('fourier2', 'cached')


def training_command(job, folder, receipt, paths):
    from experiments.exp50_fourier_training_speed import BUDGETS
    from experiments.fourier_training_speed import POSE_ARMS
    if job['steps'] not in TRAIN_TIMEOUT_S or job['arm'] not in (*INITIALIZERS.values(), *POSE_ARMS):
        raise ValueError('Training job outside the plan')
    command = [sys.executable, '-u', '-m', 'experiments.exp51_fourier_training_comparison', '--wrapped-worker',
               '--environment-receipt', str(receipt), '--worker', '--dataset', job['dataset'], '--subject', job['subject'],
               '--arm', job['arm'], '--repeat', '0', '--phase', BUDGETS[job['steps']][0], '--steps', str(job['steps']),
               '--output', str(folder), '--private-root', str(paths['private_root']), '--archive-sha', paths['archive_sha']]
    for key in ('data_root', 'upstream', 'foundation', 'warp'):
        command += ['--' + key.replace('_', '-'), str(paths[key])]
    return command


def validate_training(value, journal, environment, environment_end, job, pid, cache_paths=None):
    """The checks of the 500-update comparison (exp51 ``validate``), bound to this patient instead of subject01, for the
    job's budget (exp50 ``BUDGETS``: phase and schedule length).
    ``cache_paths``: the cold cache directory the controller made for each cache variable, when known."""
    from experiments.exp50_fourier_training_speed import BUDGETS, SCHEMA as WORKER_SCHEMA, SEED
    from experiments.fourier_training_speed import POSE_ARMS, render_counts
    from experiments.learning_protocol import FOUNDATION_SHA256, subject_identity
    from experiments.training_inputs import EXPECTED, check_agreement
    steps, arm = job['steps'], job['arm']
    phase, schedule = BUDGETS[steps]
    pose_only = arm in POSE_ARMS
    expected = dict(schema=WORKER_SCHEMA, seed=SEED, status='complete', dataset=job['dataset'], subject=job['subject'], arm=arm, repeat=0,
                    phase=phase, steps=steps, foundation_sha256=FOUNDATION_SHA256,
                    warp_sha256=subject_identity(job['dataset'], job['subject'])['warp_sha256'])
    differs = sorted(k for k, v in expected.items() if value.get(k) != v)
    if differs:
        raise ValueError(f'Training worker identity or status differs: {differs}')
    if journal != value['rows'] or [r['step'] for r in journal] != list(range(1, steps + 1)) \
            or value['counts'] != dict(render_counts(arm, steps), model=steps):
        raise ValueError('Training journal or update counts differ')
    if value['warmup_optimizer_steps'] != [1.0] or not (pose_only or value['image_to_pose_probe']['connected']):
        raise ValueError('Warmup or gradient path differs')
    if any(value.get(k) is not True for k in ('finite', 'kept_positive', 'parameters_changed')):
        raise ValueError('Unusable trained model')
    recipe = dict(batch_size=16, n_total_itrs=schedule, n_warmup_itrs=10, n_grad_accum_itrs=1, n_samples=500, lr=.001,
                  weight_ncc=0. if pose_only else 1., weight_geo=.01, weight_dice=0., weight_haus=0.)
    if any(value['config'].get(k) != v for k, v in recipe.items()) or value['config'].get('geodesic_only', False) is not pose_only:
        raise ValueError('Training recipe differs from subject01')
    if arm == 'fourier2' and value.get('fourier_config') != dict(blocks=[2] * 3, block_res=64, pad_mult=2, spectra_real_imag_dtype='torch.float32'):
        raise ValueError('Fourier configuration differs')
    if value.get('input_renderer') != EXPECTED.get(arm):
        raise ValueError('Training-image renderer differs')
    if arm in EXPECTED:
        check_agreement(arm, value.get('input_agreement'), value['validation_visible'])
    for row in journal:
        if not all(math.isfinite(v) for v in row['metrics'].values()) or not row['seconds'] > 0 \
                or not (pose_only or math.isfinite(row['image_loss_gradient_norm'])):
            raise ValueError('Nonfinite measured update')
        if pose_only:
            m = row['metrics']  # the loss is the mean over kept samples, the logged distance over all of them
            weighted, whole = m['loss'] * m['kept'], recipe['weight_geo'] * m['dgeo']  # equal, or less by the blank samples' part
            if row['image_loss_gradient_norm'] is not None or m['mncc'] != 0 \
                    or not 0 <= weighted <= whole * (1 + 1e-4) or (m['kept'] == 1 and weighted < whole * (1 - 1e-4)):
                raise ValueError('Pose-only update used an image term')
        if arm == 'fourier2' and (row['backend'] != dict(triton_slice=1, triton_warp=1, torch_slice=0, torch_warp=0)
                                  or row['backward'] != dict(triton_slice_backward=1, triton_warp_backward=1)):
            raise ValueError('Fourier backend fallback or missing backward')
        if arm == 'pose-fourier' and (row['backend'] != dict(triton_slice=1, triton_warp=1, torch_slice=0, torch_warp=0) or any(row['backward'].values())):
            raise ValueError('Fourier training images fell back or were differentiated')
        if arm in ('cached', 'pose', 'pose-nanodrr') and (any(row['backend'].values()) or any(row['backward'].values())):
            raise ValueError('An arm without Fourier rendering invoked a Fourier backend')
    if value['imports_start']['diffdrr_files'] != value['imports_end']['diffdrr_files'] \
            or value['diffdrr_source'] != value['imports_start']['diffdrr_files']:
        raise ValueError('Installed DiffDRR source drift')
    env = environment.get('environment', {})
    if environment.get('pid') != pid or environment_end.get('pid') != pid or environment.get('allocator') != ALLOCATOR \
            or env.get('PYTORCH_CUDA_ALLOC_CONF') != ALLOCATOR or env.get('PYTORCH_ALLOC_CONF') not in (None, '', ALLOCATOR) \
            or env.get('CUDA_VISIBLE_DEVICES') != '0' \
            or environment_end.get('effective_allocator') != dict(backend='native', expandable_segments_observed=True):
        raise ValueError('Allocator or process receipt differs')
    empty = hashlib.sha256(b'{}').hexdigest()
    caches = environment.get('cache_initial', {})
    if set(caches) != set(CACHES) or any(c['files'] or c['sha256'] != empty for c in caches.values())             or (cache_paths is not None and any(caches[k]['path'] != cache_paths[k] for k in CACHES)):
        raise ValueError('Compilation caches were not cold or not the dedicated ones')


def train(args, order=None, repro_mode='warn'):
    """The networks of one patient, back to back on GPU0: both initializers in counterbalanced order, or the arms in ``order``."""
    from experiments.learning_protocol import subject_identity
    subject_identity(args.dataset, args.subject)
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    roots = [p.resolve() for p in (args.output, args.private_root, args.cache_root)]
    if any(a.is_relative_to(b) or b.is_relative_to(a) for i, a in enumerate(roots) for b in roots[i + 1:]):
        raise ValueError('Evidence, private and cache roots must be disjoint')
    paths = dict(data_root=args.data_root, upstream=args.upstream, foundation=args.foundation, warp=args.warp,
                 private_root=args.private_root, archive_sha=args.archive_sha)
    protocol_sha = sha256_file(ROOT / COMPARISON_PLAN)
    order = order or training_order(args.index)
    jobs = []
    for arm in order:
        job = dict(dataset=args.dataset, subject=args.subject, arm=arm, steps=args.steps)
        name = f"{args.steps}-{args.dataset}-{args.subject}-{arm}"
        folder, receipt = out / name, out / f'{name}-environment.json'
        env = dict(os.environ, PYTHONPATH=str(ROOT), PYTORCH_CUDA_ALLOC_CONF=ALLOCATOR, DFVR_COMPARISON_PROTOCOL_SHA256=protocol_sha,
                   DFVR_REPRO_MODE=repro_mode, CUDA_VISIBLE_DEVICES='0')
        env.pop('PYTORCH_ALLOC_CONF', None)
        record = dict(job, name=name, status='failed')
        try:
            for key in CACHES:
                cache = args.cache_root / name / key
                cache.mkdir(parents=True, exist_ok=False)
                env[key] = str(cache.resolve())
            command = training_command(job, folder, receipt, paths)
            with (out / f'{name}.log').open('x') as log:
                started = time.perf_counter()
                proc = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
                try:
                    code = proc.wait(timeout=TRAIN_TIMEOUT_S[args.steps])
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
                    raise TimeoutError(f'{name} exceeded {TRAIN_TIMEOUT_S[args.steps]} s')
                record.update(returncode=code, whole_job_s=time.perf_counter() - started)
            value = json.loads((folder / 'summary.json').read_bytes())
            record['worker_error'] = value.get('error')
            journal = [json.loads(line) for line in (folder / 'training.jsonl').read_bytes().splitlines()]
            environment = json.loads(receipt.read_bytes())
            end = receipt.with_name(receipt.stem + '-end.json')
            validate_training(value, journal, environment, json.loads(end.read_bytes()) if end.exists() else {}, job, proc.pid,
                              cache_paths={k: env[k] for k in CACHES})
            if code != 0:
                raise ValueError(f'Training worker exited {code}')
            checkpoint = args.private_root / name / 'checkpoint.pt'
            if sha256_file(checkpoint) != value['checkpoint_sha256']:
                raise ValueError('Checkpoint differs from its training summary')
            record.update(status='complete', checkpoint=str(checkpoint), checkpoint_sha256=value['checkpoint_sha256'], gpu_uuid=value['gpu_uuid'],
                          setup_s=value['setup_s'], training_loop_s=value['training_loop_s'],
                          training_s=value['setup_s'] + value['training_loop_s'], steady_step_s=value['steady_step_s'],
                          synthetic_median_mm=value['synthetic_median_mm'], acquired=value['acquired'])
        except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
            record['error'] = f'{type(exc).__name__}: {exc}'
        jobs.append(record)
        print('TRAIN', name, record['status'], record.get('error') or '', flush=True)
    complete = all(j['status'] == 'complete' for j in jobs)
    if complete and len({j['gpu_uuid'] for j in jobs}) != 1:
        complete = False
        jobs.append(dict(status='failed', error='Initializers of one patient trained on different GPUs'))
    result = dict(schema=SCHEMA, kind='training', status='complete' if complete else 'failed', dataset=args.dataset, subject=args.subject,
                  index=args.index, steps=args.steps, order=list(order), jobs=jobs, archive_sha256=args.archive_sha)
    write_new(out / 'training.json', json_safe(result))
    if not complete:
        raise SystemExit('Training incomplete; every attempt retained in training.json')


# ---------------------------------------------------------------------------------------------------- registration

def arm_settings(recipe):
    from experiments.exp61_staged_pipeline import arm_settings as exp61_settings
    settings = exp61_settings(recipe)
    return {arm: settings[arm] for arm in ARMS}


def arm_order(dataset, subject, view, initializer):
    order = list(ARMS)
    random.Random(f'64/{dataset}/{subject}/{view}/{initializer}').shuffle(order)
    return order


def initializer_order(dataset, subject, view, initializers=INITIALIZERS):
    order = list(initializers)
    random.Random(f'64/{dataset}/{subject}/{view}').shuffle(order)
    return order


def protocol(dataset, subject, smoke):
    from experiments.exp55_end_to_end_success import protocol as exp55_protocol
    from experiments.exp61_staged_pipeline import CAMERA
    from experiments.learning_protocol import XVR_REVISION, subject_identity
    from experiments.validation_protocol import registration_recipe
    recipe = registration_recipe(dataset, 'native', subject)
    if smoke:
        recipe = dict(recipe, n_itrs=[min(n, 5) for n in recipe['n_itrs']])
    search = exp55_protocol(smoke)
    pinned = subject_identity(dataset, subject)
    p = dict(schema=SCHEMA, dataset=dataset, subject=subject, roster_sha256=sha256_file(ROSTER), recipe=recipe, arms=arm_settings(recipe),
             camera=CAMERA, start_tol_mm=START_TOL_MM, mask_sha256=pinned['mask_sha256'], warp_sha256=pinned['warp_sha256'],
             xvr_revision=XVR_REVISION, success_mm=SUCCESS_MM, smoke=smoke,
             search=dict(exp55_protocol_sha256=search['sha256'], sds=search['sds'], candidates=search['candidates'],
                         screen_steps=search['steps']['screen'], screen_pool=search['screen_pool'], screen_chunk=search['screen_chunk'],
                         height=search['height'], selection='lowest Fourier screen loss'))
    p['sha256'] = hashlib.sha256(json.dumps(p, sort_keys=True).encode()).hexdigest()
    return p, search


def checkpoints(training, dataset, subject, smoke, steps=500, initializers=INITIALIZERS):
    steps = 32 if smoke else steps
    if training.get('schema') != SCHEMA or training.get('kind') != 'training' or training.get('status') != 'complete' \
            or (training.get('dataset'), training.get('subject'), training.get('steps')) != (dataset, subject, steps):
        raise ValueError('Training record is not a complete run for this patient and budget')
    names = {arm: name for name, arm in initializers.items()}
    found = {}
    for job in training['jobs']:
        name = names.get(job['arm'])
        if name is None:
            raise ValueError(f"Training record has the unexpected arm {job['arm']}")
        if name in found or job['status'] != 'complete':
            raise ValueError(f'Training record has a duplicate or failed {name} job')
        found[name] = dict(path=Path(job['checkpoint']), sha256=job['checkpoint_sha256'], training_s=job['training_s'])
    if set(found) != set(initializers):
        raise ValueError('Training record lacks an initializer')
    return found


def mask_labels(path):
    import nibabel as nib
    import numpy as np
    return {int(v) for v in np.unique(np.asanyarray(nib.load(str(path)).dataobj))}


def check_native_start(requested, effective, atol=1e-4, rtol=1e-5):
    """exp43's start guard (same atol and rtol), with rtol taken on the translation's length instead of on each component.

    XVR's Pose keeps a start as ZXY Euler angles and R^T t and rebuilds t' = R'(R^T t), so float32 rounding in R (~1e-7)
    reaches ~1e-4 mm per component at |t| ~ 800 mm; the elementwise rule stopped Kaggle attempt 2 on such a start (femur
    subject02, view 07: 1.2e-4 mm on its 1.3 mm component). The allowance is exp43's, not a float32 bound: 8.4e-3 mm per
    translation component at 827 mm, far below the 2 mm success threshold. Takes torch tensors or numpy arrays of shape
    (..., 4, 4); a non-finite entry in either matrix fails.
    """
    if not bool((abs(requested) < math.inf).all() and (abs(effective) < math.inf).all()):
        raise ValueError('Effective native initializer is not finite')
    diff = abs(effective - requested)
    t = effective[..., :3, 3]
    length = (t * t).sum(-1) ** 0.5
    if not bool((diff[..., :3, :3] <= atol + rtol * abs(effective[..., :3, :3])).all()
                and (diff[..., :3, 3] <= atol + rtol * length[..., None]).all() and (diff[..., 3, :] <= atol).all()):
        raise ValueError('Effective native initializer differs from the frozen learned matrix')


def code_identity():
    identity = dict(source_sha256={s: sha256_file(ROOT / s) for s in SOURCES})
    try:
        identity['commit'] = subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True, stderr=subprocess.STDOUT).strip()
    except (OSError, subprocess.CalledProcessError) as exc:
        identity['git_error'] = f'{type(exc).__name__}: {exc}'
    return identity


def register(args, initializers=INITIALIZERS):
    import torch
    from diffdrr.data import read
    from diffdrr.pose import RigidTransform, convert
    from experiments.exp32_reviewer_rebuttal_gpu import _biplanar_edge_loss, _compute_mtre, _load_deepfluoro_view, _se3_exp
    from experiments.exp33_softspot_fixes_gpu import _optimize_multistart_topk
    from experiments.exp36_xvr_learning import PROFILES, compute_mtre_batch
    from experiments.exp61_staged_pipeline import CAMERA, charged_time
    from experiments.learning_protocol import (subject_identity, use_upstream, verify_development_inputs, verify_mask,
                                               verify_upstream_modules, verify_warp)
    from experiments.spectral_search import rotation_grid, spectral_pool
    from experiments.success_search import screen_chunked
    from experiments.validation_protocol import read_network_xray
    from src.fvr.cone_beam_fvr import PerspectiveSlabFVR

    P, S55 = protocol(args.dataset, args.subject, args.smoke)
    pinned = subject_identity(args.dataset, args.subject)
    views = args.views.split(',') if args.views else pinned['views']
    if not views or len(set(views)) != len(views) or not set(views) <= set(pinned['views']):
        raise ValueError('Views must be distinct rostered views')
    budget = 32 if args.smoke else args.steps  # smoke runs train 32 updates whatever the budget
    models = checkpoints(json.loads(args.training.read_text(encoding='utf-8')), args.dataset, args.subject, args.smoke, steps=args.steps,
                         initializers=initializers)
    folder = args.data_root / args.dataset / args.subject
    volume = folder / 'volume.nii.gz'
    verify_development_inputs(args.data_root, args.dataset, args.subject, views)
    verify_mask(args.mask, args.dataset, volume, args.subject)
    verify_warp(args.warp, args.dataset, args.subject)
    missing = set(P['recipe']['labels']) - mask_labels(args.mask)
    if missing:
        raise ValueError(f'Mask lacks bone labels {sorted(missing)}')
    identity = use_upstream(args.upstream)
    from xvr.io import read_xray
    from xvr.model.inference import _correct_pose, predict_pose
    from xvr.model.network import load_model
    from xvr.register.register import Register
    verify_upstream_modules(identity)
    device = torch.device('cuda')
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(20261207)
    profile = PROFILES[args.dataset]

    def sync():
        torch.cuda.synchronize()

    def timed(fn):
        sync(); start = time.perf_counter(); value = fn(); sync()
        return value, time.perf_counter() - start

    for name, spec in models.items():
        if sha256_file(spec['path']) != spec['sha256']:
            raise ValueError(f'{name} checkpoint differs from its training record')
        spec['model'], spec['config'] = load_model(str(spec['path']))  # this run's own verified checkpoint

    class SavedPose:
        orientation = CAMERA['orientation']
        reverse_x_axis = CAMERA['reverse_x_axis']
        matrix = view = None

        def __call__(self, ctx):
            if ctx.filename.stem != self.view:
                raise ValueError('Saved start requested for another image')
            return RigidTransform(self.matrix.detach().clone())

    source = SavedPose()
    probe = {}

    def instrument(reg):
        setup_stage, run_multiscale = reg._setup_stage, reg._run_multiscale

        def setup(drr, pose, stage, patience, equalize):
            optimizer, scheduler, transform = setup_stage(drr, pose, stage, patience, equalize)
            probe['shapes'].append([int(drr.detector.height), int(drr.detector.width)])
            probe['steps'].append(0)
            optimizer.register_step_post_hook(lambda *unused: probe['steps'].__setitem__(-1, probe['steps'][-1] + 1))
            return optimizer, scheduler, transform

        def optimize(drr, pose, gt, equalize, crop):
            check_native_start(source.matrix, pose().matrix)
            return run_multiscale(drr, pose, gt, equalize, crop)
        reg._setup_stage, reg._run_multiscale = setup, optimize
        return reg

    s = P['arms']['xvr-pyramid']
    pyramid, register_s = timed(lambda: instrument(Register(
        initializer=source, imagepath=str(volume), labelpath=str(args.mask), labels=P['recipe']['labels'], scales=s['scales'],
        n_itrs=s['n_itrs'], patience=s['patience'], lr_rot=s['lr_rot'], lr_xyz=s['lr_xyz'], device='cuda')))
    call_kw = {k: P['recipe'][k] for k in ('crop', 'linearize', 'subtract_background', 'equalize')}
    stored_linear = not P['recipe']['linearize']

    def register_from(start, view):
        source.matrix, source.view = start, view
        probe.update(shapes=[], steps=[])
        result = pyramid(str(folder / 'xrays' / f'{view}.dcm'), **call_kw)
        return result, dict(shapes=list(probe['shapes']), steps=list(probe['steps']))

    subject, fourier_s = timed(lambda: read(str(volume), orientation='AP'))
    params = S55['parameters']
    H, H_s = S55['height'], S55['height'] // S55['sds']['height_div']

    def build_pou():
        module = PerspectiveSlabFVR.from_diffdrr_subject(subject, grid_blocks=tuple(params['screen_grid']), block_res=params['block_res'],
                                                         pad_mult=params['padding'], use_triton=True).to(device)
        module.to_precision(torch.bfloat16)
        return module
    pou, pou_s = timed(build_pou)
    fourier_s += pou_s
    sds_grid = rotation_grid(S55['sds']['rotation_deg'], S55['sds']['step_deg'], device=device)
    lr_main = dict(lr_rot=params['lr_rotation'], lr_trans=params['lr_translation'])
    fids = torch.load(folder / 'fiducials.pt', weights_only=True, map_location='cpu').float().to(device)
    fixed = torch.tensor(S55['canonical_poses'], device=device, dtype=torch.float32)
    canonical = convert(fixed[:, :3], fixed[:, 3:], parameterization='euler_angles', convention='ZYX').matrix[:1]

    rows, view_setup = [], []
    journal = (out / 'trials.jsonl').open('x', encoding='utf-8')
    warmup_s = None
    for view in views:
        def prepare():
            gt, x, drr, unused_intr = _load_deepfluoro_view(subject, str(folder), view, H=H, device=device, already_linearized=stored_linear)
            lattice = pou.cache_diffdrr_geometry(drr, H)
            unused_gt, x_s, drr_s, unused_intr = _load_deepfluoro_view(subject, str(folder), view, H=H_s, device=device,
                                                                       already_linearized=stored_linear)
            lattice_s = pou.cache_diffdrr_geometry(drr_s, H_s)
            return gt, x, lattice, x_s, lattice_s
        (gt, x, lattice, x_s, lattice_s), view_s = timed(prepare)
        view_setup.append(dict(view=view, fourier_view_s=view_s))
        truth = torch.load(folder / 'xrays' / f'{view}.pt', weights_only=True, map_location='cpu')['pose'].float().to(device)
        truth = RigidTransform(truth[None] if truth.ndim == 2 else truth)
        image, xintr = read_network_xray(read_xray, folder / 'xrays' / f'{view}.dcm', args.dataset, args.subject, profile['crop'])

        def mtre(matrix):  # evaluation only
            return float(compute_mtre_batch(RigidTransform(matrix), truth, fids).item())

        def infer(name):
            spec = models[name]
            with torch.no_grad():
                pred = predict_pose(spec['model'], spec['config'], image.cpu(), **xintr)
                return _correct_pose(pred, str(args.warp), str(volume), invert=False)

        def fourier_search(centre):
            def render_s(theta):
                return (pou._forward_from_lattice(_se3_exp(theta) @ centre, lattice_s),)

            def spec(dT):
                rendered = pou._forward_from_lattice(dT @ centre, lattice)
                return rendered, rendered
            D = S55['sds']
            pool = spectral_pool(render_s, (x_s,), lambda ims: _biplanar_edge_loss(ims[0], ims[0], x_s, x_s), sds_grid, D['depths_mm'],
                                 peaks=D['peaks'], keep=D['keep'], chunk=D['chunk'], delta_mm=D['delta_mm'],
                                 rot_tol=math.radians(D['rot_tol_deg']), trans_tol_mm=D['trans_tol_mm'],
                                 translation_iters=D['translation_iters'])
            theta, loss = screen_chunked(lambda chunk, k: _optimize_multistart_topk(spec, chunk, x, x, S55['steps']['screen'], top_k=k,
                                                                                    **lr_main),
                                         pool.theta[:S55['candidates']], top_k=S55['screen_pool'], chunk=S55['screen_chunk'])
            return _se3_exp(theta[:1]) @ centre, float(loss[0]), dict(pool_size=len(pool.theta), screened=theta)

        if warmup_s is None:  # discarded warmup of every timed path, at the synthetic canonical pose
            sync(); tw = time.perf_counter()
            fourier_search(canonical)
            register_from(canonical, view)
            for name in models:
                infer(name)
            sync(); warmup_s = time.perf_counter() - tw

        for name in initializer_order(args.dataset, args.subject, view, initializers):
            prediction, inference_s = timed(lambda: infer(name))
            initial = prediction.matrix.detach().float().to(device)
            if tuple(initial.shape) != (1, 4, 4):
                raise RuntimeError(f'Unexpected prediction shape {tuple(initial.shape)}')
            init_mtre = mtre(initial)
            inference_mtre = _compute_mtre(RigidTransform(initial), gt, fids)  # exp53's measure of the same start
            if not (math.isfinite(init_mtre) and math.isfinite(inference_mtre)) or abs(init_mtre - inference_mtre) > START_TOL_MM:
                raise ValueError(f'Start mTRE differs between the inference and registration frames: {inference_mtre} vs {init_mtre}')
            base = dict(dataset=args.dataset, subject=args.subject, view=view, initializer=name, checkpoint_sha256=models[name]['sha256'],
                        inference_s=inference_s, initial_pose=initial[0].cpu().tolist(), init_mtre_mm=init_mtre)
            search, start_rows = None, []
            for arm in arm_order(args.dataset, args.subject, view, name):
                torch.cuda.reset_peak_memory_stats()
                if arm == 'fourier-pyramid':
                    (pose, loss, info), search_s = timed(lambda: fourier_search(initial))
                    screened = [mtre(_se3_exp(info['screened'][i:i + 1]) @ initial) for i in range(len(info['screened']))]
                    search = dict(pose=pose, search_s=search_s, search_loss=loss, search_mtre_mm=mtre(pose),
                                  sds_pool_size=info['pool_size'], screened_min_mtre_mm=min(screened))
                start = search['pose'] if arm == 'fourier-pyramid' else initial
                (result, trace), reg_s = timed(lambda: register_from(start, view))
                log = result.log
                if log is not None and not trace['shapes']:  # XVR skips optimization (log None) when the start renders blank
                    raise RuntimeError(f'Stage telemetry missing for {view}/{name}/{arm}')
                row = dict(base, method=arm, start_mtre_mm=mtre(start), final_mtre_mm=mtre(result.final_pose.matrix), register_s=reg_s,
                           reg_time_s=charged_time(arm, reg_s, search['search_s'] if arm == 'fourier-pyramid' else None),
                           blank_start=log is None, final_loss=float(log.losses[-1]) if log else None, iterations=sum(trace['steps']),
                           steps_per_stage=trace['steps'], stage_shapes=trace['shapes'],
                           final_pose=result.final_pose.matrix[0].detach().cpu().tolist(),
                           peak_allocated_MiB=torch.cuda.max_memory_allocated() / 2**20)
                if arm == 'fourier-pyramid':
                    row.update({k: v for k, v in search.items() if k != 'pose'}, search_pose=search['pose'][0].cpu().tolist())
                row = sanitize(row)
                rows.append(row)
                start_rows.append(row)
                journal.write(json.dumps(row, allow_nan=False) + '\n')
                journal.flush()
                print(f"{args.dataset}/{args.subject} {view} {name:8s} {arm:16s} init={init_mtre:.1f} start={row['start_mtre_mm']:.1f} "
                      f"mTRE={row['final_mtre_mm']} t={row['reg_time_s']:.2f}s", flush=True)
            if [r['method'] for r in start_rows] != arm_order(args.dataset, args.subject, view, name):
                raise RuntimeError(f'Missing arm for {view}/{name}')
        del x, lattice, x_s, lattice_s
        torch.cuda.empty_cache()
    journal.close()
    finite = not any('nonfinite' in r for r in rows)
    result = dict(schema=SCHEMA, kind='registration', status='complete' if finite else 'nonfinite', dataset=args.dataset,
                  subject=args.subject, views=views, training_steps=budget,
                  protocol=P, code_identity=code_identity(), xvr_identity=dict(commit=identity['commit']),
                  checkpoints={n: m['sha256'] for n, m in models.items()},
                  setup=dict(register_s=register_s, fourier_s=fourier_s, view=view_setup), warmup_s=warmup_s,
                  gpu=dict(name=torch.cuda.get_device_name(), uuid=str(torch.cuda.get_device_properties(0).uuid)),
                  python=platform.python_version(), torch=torch.__version__,
                  input_sha256={n: sha256_file(folder / n) for n in ('volume.nii.gz', 'fiducials.pt')} | dict(mask=sha256_file(args.mask),
                                                                                                         warp=sha256_file(args.warp)),
                  rows=rows,
                  limitations=[f'{budget}-update initializers with subject01\'s recipe, not the published XVR training schedule',
                               'views of one patient are not independent; the patient is the unit of the bootstrap',
                               'the Fourier arm shares one search per start and is charged its full time'])
    write_result(out, result)
    if not finite:
        raise SystemExit('Nonfinite registration outcome retained in result.json (status nonfinite)')


# ---------------------------------------------------------------------------------------------------- aggregation

def ok(row):
    return row['final_mtre_mm'] is not None and row['final_mtre_mm'] < SUCCESS_MM


def pipeline_total(rows, training_s, setup, fourier):
    """Training + Register setup (+ Fourier setup per CT and per view) + per-view inference and refinement."""
    total = training_s + setup['register_s'] + sum(r['inference_s'] + r['reg_time_s'] for r in rows)
    if fourier:
        total += setup['fourier_s'] + sum(setup['fourier_view_s'])
    return total


def index_rows(rows):
    index = {}
    for r in rows:
        key = (r['dataset'], r['subject'], r['view'], r['initializer'], r['method'])
        if key in index:
            raise ValueError(f'Duplicate row {key}')
        index[key] = r
    return index


def check_complete(index, patients):
    if {k[:2] for k in index} != set(patients):
        raise ValueError('Rows do not cover exactly the expected patients')
    for d, s, v in {k[:3] for k in index}:
        for init in INITIALIZERS:
            for arm in ARMS:
                if (d, s, v, init, arm) not in index:
                    raise ValueError(f'Incomplete start {d}/{s}/{v}/{init}: {arm} missing')


def patient_bootstrap(per_patient, resamples=BOOTSTRAP, seed=BOOTSTRAP_SEED):
    """95% percentile interval of the pooled success-rate difference (b - a), resampling patients with replacement.
    ``per_patient``: (starts, successes a, successes b) per patient."""
    rng = random.Random(seed)
    k = len(per_patient)
    diffs = []
    for _ in range(resamples):
        draw = [per_patient[rng.randrange(k)] for _ in range(k)]
        diffs.append(sum(d[2] - d[1] for d in draw) / sum(d[0] for d in draw))
    diffs.sort()
    return [diffs[int(0.025 * resamples)], diffs[int(0.975 * resamples) - 1]]


def paired(index, patients, a, b):
    """``b`` against ``a``; each is a list of (initializer, arm) cells pooled over starts. Gains are starts ``b`` rescues."""
    starts = sorted({k[:3] for k in index if k[:2] in patients})
    keys = [(*v, i_a, i_b) for v in starts for (i_a, i_b) in zip(a, b)]
    gained = sum(ok(index[(*k[:3], *k[4])]) and not ok(index[(*k[:3], *k[3])]) for k in keys)
    lost = sum(ok(index[(*k[:3], *k[3])]) and not ok(index[(*k[:3], *k[4])]) for k in keys)
    per_patient, better = [], 0
    for p in patients:
        mine = [k for k in keys if k[:2] == p]
        sa = sum(ok(index[(*k[:3], *k[3])]) for k in mine)
        sb = sum(ok(index[(*k[:3], *k[4])]) for k in mine)
        per_patient.append((len(mine), sa, sb))
        better += sb > sa
    return dict(n=len(keys), success_a=sum(t[1] for t in per_patient), success_b=sum(t[2] for t in per_patient), gained=gained, lost=lost,
                sign_test_p=sign_test_p(gained, lost), patients=len(patients), patients_better=better,
                bootstrap_95=patient_bootstrap(per_patient))


def group(index, patients, training, setup):
    native, fourier = ('native', 'xvr-pyramid'), ('fourier', 'xvr-pyramid')
    pipeline = paired(index, patients, [native], [fourier])

    def rows_of(p, cell):
        return [r for k, r in index.items() if k[:2] == p and (k[3], k[4]) == cell]
    time_ratios = [pipeline_total(rows_of(p, native), training[p]['native'], setup[p], fourier=False)
                   / pipeline_total(rows_of(p, fourier), training[p]['fourier'], setup[p], fourier=False) for p in patients]
    training_ratios = [training[p]['native'] / training[p]['fourier'] for p in patients]
    pipeline['time_ratio'] = dict(median=median(time_ratios), min=min(time_ratios), max=max(time_ratios))
    refinement = paired(index, patients, [(i, 'xvr-pyramid') for i in INITIALIZERS], [(i, 'fourier-pyramid') for i in INITIALIZERS])
    speed = [index[(*k[:4], 'xvr-pyramid')]['reg_time_s'] / index[k]['reg_time_s'] for k in index
             if k[:2] in patients and k[4] == 'fourier-pyramid' and index[k]['reg_time_s']]
    refinement['median_time_ratio'] = median(speed)
    cells = []
    for init in INITIALIZERS:
        for arm in ARMS:
            rs = [r for k, r in index.items() if k[:2] in patients and (k[3], k[4]) == (init, arm)]
            cells.append(dict(initializer=init, arm=arm, n=len(rs), success=sum(ok(r) for r in rs),
                              median_final_mtre_mm=median([r['final_mtre_mm'] for r in rs if r['final_mtre_mm'] is not None]),
                              median_start_mtre_mm=median([r['init_mtre_mm'] for r in rs]),
                              median_time_s=median([r['reg_time_s'] for r in rs])))
    return dict(patients=len(patients), views=len({k[:3] for k in index if k[:2] in patients}), pipeline=pipeline,
                training_ratio=dict(median=median(training_ratios), min=min(training_ratios), max=max(training_ratios)),
                refinement=refinement, cells=cells)


def decide(pooled_pipeline, femur_refinement):
    """The plan's two decision rules. Femur: fourier-pyramid beats xvr-pyramid (more gains than losses, sign-test p < alpha)
    and has more successes in at least FEMUR_MIN_PATIENTS of the four femur patients."""
    f = femur_refinement
    return dict(matched_success=pooled_pipeline['bootstrap_95'][0] > -MARGIN,
                femur_refinement_gain=f['sign_test_p'] < FEMUR_ALPHA and f['gained'] > f['lost'] and f['patients_better'] >= FEMUR_MIN_PATIENTS)


def analyse(rows, training, setup, patients=PATIENTS):
    index = index_rows(rows)
    patients = tuple(patients)
    if {k[:2] for k in index} != set(patients):
        raise ValueError('Rows do not cover exactly the nine rostered patients')
    check_complete(index, patients)
    out = {d: group(index, tuple(p for p in patients if p[0] == d), training, setup) for d in ('deepfluoro', 'femur')}
    out['pooled'] = group(index, patients, training, setup)
    out['decision'] = dict(decide(out['pooled']['pipeline'], out['femur']['refinement']),
                           rule=dict(margin=MARGIN, bootstrap=BOOTSTRAP, bootstrap_seed=BOOTSTRAP_SEED, femur_alpha=FEMUR_ALPHA,
                                     femur_min_patients=FEMUR_MIN_PATIENTS))
    out['per_patient'] = []
    for p in patients:
        e = dict(dataset=p[0], subject=p[1], views=len({k[2] for k in index if k[:2] == p}), training_s=training[p])
        for init in INITIALIZERS:
            for arm in ARMS:
                e[f'{init}/{arm}'] = sum(ok(r) for k, r in index.items() if k[:2] == p and (k[3], k[4]) == (init, arm))
        out['per_patient'].append(e)
    return out


def with_subject01(rows, exp61_rows):
    """Secondary 11-patient success comparisons: exp61's subject01 rows for the native and first Fourier initializer."""
    rename = {'native': 'native', 'fourier-R1': 'fourier'}
    extra = [dict(r, initializer=rename[r['initializer']]) for r in exp61_rows if r['initializer'] in rename and r['method'] in ARMS]
    index = index_rows(rows + extra)
    patients = PATIENTS + (('deepfluoro', 'subject01'), ('femur', 'subject01'))
    check_complete(index, patients)
    out = {}
    for name, members in (('deepfluoro', [p for p in patients if p[0] == 'deepfluoro']), ('femur', [p for p in patients if p[0] == 'femur']),
                          ('pooled', list(patients))):
        out[name] = dict(pipeline=paired(index, tuple(members), [('native', 'xvr-pyramid')], [('fourier', 'xvr-pyramid')]),
                         refinement=paired(index, tuple(members), [(i, 'xvr-pyramid') for i in INITIALIZERS],
                                           [(i, 'fourier-pyramid') for i in INITIALIZERS]))
    return out


def finite(value, positive=False):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and (value > 0 or not positive)


def check_rows(result, key, initializers=INITIALIZERS):
    """Rows cover exactly the rostered views x initializers x arms, with finite outcomes and positive finite times, and both
    arms of a start ran the protocol's pyramid (same stage count and stage shapes)."""
    rows = result['rows']
    cells = [(r['view'], r['initializer'], r['method']) for r in rows]
    if len(cells) != len(set(cells)) or set(cells) != {(v, i, a) for v in result['views'] for i in initializers for a in ARMS} \
            or any((r['dataset'], r['subject']) != key for r in rows):
        raise ValueError('rows do not cover exactly the rostered views, initializers and arms')
    stages = len(result['protocol']['arms']['xvr-pyramid']['scales'])
    by_cell = dict(zip(cells, rows))
    for (view, init, arm), r in by_cell.items():
        if 'nonfinite' in r or not all(finite(r[k]) for k in ('init_mtre_mm', 'start_mtre_mm', 'final_mtre_mm')) \
                or not all(finite(r[k], positive=True) for k in ('inference_s', 'reg_time_s')):
            raise ValueError(f'{view}/{init}/{arm}: nonfinite outcome or nonpositive time')
        other = by_cell[(view, init, ARMS[1 - ARMS.index(arm)])]
        if not r['blank_start'] and (len(r['stage_shapes']) != stages or (not other['blank_start'] and other['stage_shapes'] != r['stage_shapes'])):
            raise ValueError(f'{view}/{init}/{arm}: pyramid stages differ from the protocol or from the paired arm')


def load_patient(folder, steps=500, initializers=INITIALIZERS):
    """One patient's training and registration, checked at the analysis boundary. Returns the patient, its rows, training
    times, setup times and ``meta`` (the registration protocol and the executed source archive and exp64 source digests)."""
    training = json.loads((folder / 'training' / 'training.json').read_text(encoding='utf-8'))
    result = json.loads((folder / 'register' / 'result.json').read_text(encoding='utf-8'))
    key = (result['dataset'], result['subject'])
    if training.get('status') != 'complete' or training.get('steps') != steps or (training['dataset'], training['subject']) != key:
        raise ValueError(f'{folder}: training is not a complete {steps}-update run for {key}')
    if result.get('schema') != SCHEMA or result.get('status') != 'complete' or result['protocol']['smoke']:
        raise ValueError(f'{folder}: registration is not a complete full-budget run')
    if result.get('training_steps', 500) != steps:  # the exp64 results predate the field; they are 500-update runs
        raise ValueError(f'{folder}: registration records initializers of another training budget')
    from experiments.learning_protocol import subject_identity
    if result['views'] != subject_identity(*key)['views']:
        raise ValueError(f'{folder}: registered views differ from the roster')
    journal = [json.loads(line) for line in (folder / 'register' / 'trials.jsonl').read_text(encoding='utf-8').splitlines() if line.strip()]
    if journal != result['rows']:
        raise ValueError(f'{folder}: result rows differ from the trial journal')
    try:
        check_rows(result, key, initializers)
    except ValueError as exc:
        raise ValueError(f'{folder}: {exc}') from exc
    names = {arm: name for name, arm in initializers.items()}
    jobs = [j for j in training['jobs'] if j.get('arm') in names]
    shas = {names[j['arm']]: j['checkpoint_sha256'] for j in jobs}
    if result['checkpoints'] != shas or any(r['checkpoint_sha256'] != shas[r['initializer']] for r in result['rows']):
        raise ValueError(f'{folder}: registration used checkpoints other than this training run')
    if {str(j.get('gpu_uuid')).removeprefix('GPU-') for j in jobs} != {str(result['gpu']['uuid']).removeprefix('GPU-')}:
        raise ValueError(f'{folder}: training and registration ran on different GPUs')
    times = {names[j['arm']]: j['training_s'] for j in jobs}
    setup = dict(register_s=result['setup']['register_s'], fourier_s=result['setup']['fourier_s'],
                 fourier_view_s=[v['fourier_view_s'] for v in result['setup']['view']])
    if not all(finite(v, positive=True) for v in (*times.values(), setup['register_s'], setup['fourier_s'], *setup['fourier_view_s'])):
        raise ValueError(f'{folder}: nonfinite or nonpositive training or setup time')
    meta = dict(protocol=result['protocol'], archive_sha256=training.get('archive_sha256'),
                exp64_sha256=result.get('code_identity', {}).get('source_sha256', {}).get('experiments/exp64_nine_patients.py'))
    return key, result['rows'], times, setup, meta


def check_protocols(protocols):
    """Every patient ran the full-budget protocol with the committed roster, its own pins and its own recipe. Within an anatomy
    everything else but the subject and the digest is identical; the search settings are identical for all patients."""
    from experiments.learning_protocol import subject_identity
    from experiments.validation_protocol import registration_recipe
    roster = hashlib.sha256(ROSTER.read_bytes().replace(b'\r\n', b'\n')).hexdigest()
    own, shared = ('subject', 'mask_sha256', 'warp_sha256', 'recipe', 'sha256'), {}
    for (dataset, subject), p in sorted(protocols.items()):
        pinned = subject_identity(dataset, subject)
        if p['smoke'] is not False or p['roster_sha256'] != roster or (p['dataset'], p['subject']) != (dataset, subject) \
                or (p['mask_sha256'], p['warp_sha256']) != (pinned['mask_sha256'], pinned['warp_sha256']):
            raise ValueError(f'{dataset}/{subject}: protocol is not the full-budget run with the committed roster and its pins')
        if p['recipe'] != registration_recipe(dataset, 'native', subject):
            raise ValueError(f'{dataset}/{subject}: registered with another recipe, including its X-ray intensity steps')
        common = {k: v for k, v in p.items() if k not in own}
        if shared.setdefault(dataset, common) != common:
            raise ValueError(f'{dataset}/{subject}: protocol differs from the other {dataset} patients')
    if len({json.dumps(p['search'], sort_keys=True) for p in protocols.values()}) > 1:
        raise ValueError('Search settings differ between patients')


def subject01_rows(results):
    """exp61's subject01 rows for the secondary table, from complete full-budget exp61 results whose lanes together cover
    the frozen exp55 view list of each anatomy, each view once."""
    from experiments.exp61_staged_pipeline import INPUTS, SCHEMA as EXP61_SCHEMA
    frozen = json.loads(INPUTS.read_text(encoding='utf-8'))
    covered, rows = {'deepfluoro': [], 'femur': []}, []
    for r in results:
        if r.get('schema') != EXP61_SCHEMA or r.get('status') != 'complete' or r['protocol'].get('smoke') is not False \
                or r.get('dataset') not in covered \
                or any((x['dataset'], x['subject'], x['view'] in r['views']) != (r['dataset'], 'subject01', True) for x in r['rows']):
            raise ValueError('subject01 input is not a complete full-budget exp61 result')
        covered[r['dataset']] += r['views']
        rows += r['rows']
    for dataset, views in covered.items():
        if sorted(views) != sorted(frozen[dataset]['views']):
            raise ValueError(f'subject01 {dataset} results do not cover the frozen exp55 views exactly once')
    return rows


def fmt(value, digits=2):
    return '—' if value is None else f'{value:.{digits}f}'


def report(out):
    label = dict(deepfluoro='DeepFluoro pelvis', femur='Femur', pooled='Pooled')
    lines = ['# exp64: the single-view pipeline on the nine remaining bone patients', '',
             'Success = final mTRE < 2 mm. Gains/losses are paired starts with exact two-sided sign tests; intervals resample '
             'patients (10,000 resamples, seed 64). Plan: `docs/plans/2026-12-07-exp64-nine-patient-extension.md`.', '']
    for name in ('deepfluoro', 'femur', 'pooled'):
        g = out[name]
        pipe, ref = g['pipeline'], g['refinement']
        lines += [f"## {label[name]} ({g['patients']} patients, {g['views']} views)", '',
                  '| Comparison | Starts | Baseline success | New success | Gained/lost (p) | Patients better | Success difference, 95% interval |',
                  '| --- | ---: | ---: | ---: | ---: | ---: | --- |',
                  f"| Whole pipeline: Fourier XVR vs native XVR, both + XVR pyramid | {pipe['n']} | {pipe['success_a']} | {pipe['success_b']} | "
                  f"{pipe['gained']}/{pipe['lost']} ({pipe['sign_test_p']:.3g}) | {pipe['patients_better']}/{pipe['patients']} | "
                  f"{pipe['bootstrap_95'][0]:+.3f} to {pipe['bootstrap_95'][1]:+.3f} |",
                  f"| Refinement: Fourier search + pyramid vs pyramid (both initializers) | {ref['n']} | {ref['success_a']} | {ref['success_b']} | "
                  f"{ref['gained']}/{ref['lost']} ({ref['sign_test_p']:.3g}) | {ref['patients_better']}/{ref['patients']} | "
                  f"{ref['bootstrap_95'][0]:+.3f} to {ref['bootstrap_95'][1]:+.3f} |", '',
                  f"Training speedup (native / Fourier, per patient): median {fmt(g['training_ratio']['median'])}x "
                  f"(range {fmt(g['training_ratio']['min'])}-{fmt(g['training_ratio']['max'])}). Whole-pipeline speedup: median "
                  f"{fmt(pipe['time_ratio']['median'])}x (range {fmt(pipe['time_ratio']['min'])}-{fmt(pipe['time_ratio']['max'])}). "
                  f"Refinement time ratio (pyramid / Fourier search + pyramid, per start): median {fmt(ref['median_time_ratio'])}.", '',
                  '| Initializer | Arm | Starts | Success | Median start mTRE (mm) | Median final mTRE (mm) | Median time (s) |',
                  '| --- | --- | ---: | ---: | ---: | ---: | ---: |']
        lines += [f"| {c['initializer']} | {c['arm']} | {c['n']} | {c['success']} | {fmt(c['median_start_mtre_mm'])} | "
                  f"{fmt(c['median_final_mtre_mm'])} | {fmt(c['median_time_s'])} |" for c in g['cells']]
        lines.append('')
    lines += ['## Per patient', '', '| Patient | Views | Training native / Fourier (s) | ' + ' | '.join(f'{i}/{a}' for i in INITIALIZERS for a in ARMS)
              + ' | Source archive |', '| --- | ---: | --- |' + ' ---: |' * 4 + ' --- |']
    for p in out['per_patient']:
        lines.append(f"| {p['dataset']}/{p['subject']} | {p['views']} | {fmt(p['training_s']['native'], 0)} / {fmt(p['training_s']['fourier'], 0)} | "
                     + ' | '.join(str(p[f'{i}/{a}']) for i in INITIALIZERS for a in ARMS) + f" | {str(p.get('archive_sha256'))[:12]} |")
    d = out['decision']
    lines += ['', '## Preregistered decisions', '',
              f"- Matched success (pooled interval lower end above -{d['rule']['margin']:.2f}): **{'yes' if d['matched_success'] else 'no'}**.",
              f"- Femur refinement gain (fourier-pyramid has more gains than losses with sign-test p < {d['rule']['femur_alpha']}, and more "
              f"successes in at least {d['rule']['femur_min_patients']} of 4 femur patients): **{'yes' if d['femur_refinement_gain'] else 'no'}**.",
              '', 'Both tests count paired starts as independent, but the two initializers of a view share its image and the views of a '
              'patient share its anatomy and models; the percentile bootstrap resamples only nine patients. The p-values and intervals '
              'are therefore optimistic; the patients-better count is the patient-level check.']
    if 'with_subject01' in out:
        lines += ['', '## Secondary: all 11 patients (adds subject01 from exp61, first Fourier initializer)', '',
                  '| Group | Comparison | Starts | Baseline | New | Gained/lost (p) | Patients better | 95% interval |', '| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |']
        for name, g in out['with_subject01'].items():
            for what, v in (('Whole pipeline', g['pipeline']), ('Refinement', g['refinement'])):
                lines.append(f"| {label[name]} | {what} | {v['n']} | {v['success_a']} | {v['success_b']} | {v['gained']}/{v['lost']} "
                             f"({v['sign_test_p']:.3g}) | {v['patients_better']}/{v['patients']} | {v['bootstrap_95'][0]:+.3f} to {v['bootstrap_95'][1]:+.3f} |")
    return '\n'.join(lines) + '\n'


def aggregate(args):
    check_roster(json.loads(ROSTER.read_text(encoding='utf-8')), load_catalog())
    rows, training, setup, protocols, sources = [], {}, {}, {}, {}
    for folder in args.results:
        key, r, t, s, meta = load_patient(folder, args.steps)
        if key in training:
            raise ValueError(f'Patient {key} given twice')
        rows += r
        training[key], setup[key], protocols[key] = t, s, meta['protocol']
        sources[key] = dict(archive_sha256=meta['archive_sha256'], exp64_sha256=meta['exp64_sha256'])
    check_protocols(protocols)
    out = analyse(rows, training, setup)
    if args.steps != 500:  # the 500-update summary keeps its recorded layout
        out['training_steps'] = args.steps
    for p in out['per_patient']:
        p.update(sources[(p['dataset'], p['subject'])])
    if args.subject01:
        exp61 = [json.loads((folder / 'result.json').read_text(encoding='utf-8')) for folder in args.subject01]
        out['with_subject01'] = with_subject01(rows, subject01_rows(exp61))
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / 'summary.json').write_text(json.dumps(json_safe(out), indent=1), encoding='utf-8')
    (args.out / 'report.md').write_text(report(out), encoding='utf-8')
    print(args.out / 'report.md')


def add_train_arguments(t):
    for name in ('data-root', 'upstream', 'foundation', 'warp', 'output', 'private-root', 'cache-root'):
        t.add_argument('--' + name, type=Path, required=True)
    t.add_argument('--dataset', choices=('deepfluoro', 'femur'), required=True)
    t.add_argument('--subject', required=True)
    t.add_argument('--index', type=int, required=True, help="patient's position in its kernel (sets the training order)")
    t.add_argument('--steps', type=int, choices=sorted(TRAIN_TIMEOUT_S), required=True)
    t.add_argument('--archive-sha', required=True)


def add_register_arguments(g):
    for name in ('data-root', 'mask', 'warp', 'upstream', 'training', 'output'):
        g.add_argument('--' + name, type=Path, required=True)
    g.add_argument('--dataset', choices=('deepfluoro', 'femur'), required=True)
    g.add_argument('--subject', required=True)
    g.add_argument('--views', help='comma-separated subset of the rostered views (smoke runs)')
    g.add_argument('--smoke', action='store_true')
    g.add_argument('--steps', type=int, choices=(500, 2000), default=500, help='training budget of the initializers (2000: exp65)')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)
    r = sub.add_parser('roster')
    r.add_argument('--cache', type=Path, required=True, help='download cache for the warp files')
    add_train_arguments(sub.add_parser('train'))
    add_register_arguments(sub.add_parser('register'))
    a = sub.add_parser('aggregate')
    a.add_argument('--results', type=Path, nargs='+', required=True, help='patient folders, each with training/ and register/')
    a.add_argument('--subject01', type=Path, nargs='*', help='exp61 result folders for the secondary 11-patient table')
    a.add_argument('--out', type=Path, required=True)
    a.add_argument('--steps', type=int, choices=(500, 2000), default=500, help='training budget of the initializers (2000: exp65)')
    args = p.parse_args()
    dict(roster=make_roster, train=train, register=register, aggregate=aggregate)[args.command](args)


if __name__ == '__main__':
    main()
