"""Frozen contracts for the remaining development-only validation."""
import copy
import hashlib
import json
import math
from pathlib import Path

from experiments.learning_protocol import DEVELOPMENT_VIEWS

ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT / 'docs/evidence/2026-12-03-native500-starts.json'
FREEZE = ROOT / 'docs/plans/2026-12-03-validation-freeze.json'
SOURCE_ARCHIVE = '5f72f1bb5569f56923c200a69b884a5db7db83ce9d073aa50612127942f81446'
BUNDLE_SHA256 = '6e4aa6c9df5e76527d7a9e3a571fee300ef8e70ddbe1b6190be9f0cc2d474f69'
ARMS = ('native_ncc_geo', 'native_full_mask')
MODES = ('native', 'fixed-pyramid')
FD_STEPS = ((.00025, .025), (.0005, .05), (.001, .1), (.002, .2), (.004, .4))
PERTURBATIONS = (([.0698, -.0524, .0349], [10., -15., 8.]),
                 ([.3, -.25, .17], [40., -50., 20.]),
                 ([1.05, -.8, .5], [100., -150., 80.]))


def canonical_sha(value):
    raw = json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    return hashlib.sha256(raw).hexdigest()


def registration_recipe(dataset, mode, subject):
    """XVR's registration settings. Femur subject04's X-rays are stored linearized and get no intensity steps, as in XVR's
    experiments/scripts/femur/register/finetuned.sh at the pinned revision."""
    if dataset not in DEVELOPMENT_VIEWS or mode not in MODES:
        raise ValueError('Only declared development datasets and pyramid modes are allowed')
    femur = dataset == 'femur'
    raw = (dataset, subject) != ('femur', 'subject04')
    scales = [16, 8, 4] if femur else [24, 12, 6]
    return dict(scales=scales if mode == 'native' else [scales[-1]]*3,
                n_itrs=[500, 250, 100] if femur else [500]*3, patience=[10]*3,
                labels=[1, 2, 3, 4] if femur else [1, 2, 3, 4, 7],
                crop=20 if femur else 100, linearize=raw,
                equalize=femur and raw, subtract_background=femur and raw)


def read_network_xray(read_xray, path, dataset, subject, crop):
    """The acquired X-ray as XVR's network gets it, read with XVR's ``read_xray``, and its intrinsics. XVR equalizes only
    inside its registration, not here."""
    recipe = registration_recipe(dataset, 'native', subject)
    image, intrinsics, _ = read_xray(path, crop=crop, subtract_background=recipe['subtract_background'], linearize=recipe['linearize'])
    if not float(image.max()) > float(image.min()):
        raise ValueError(f'{path}: blank after preprocessing')
    return image, intrinsics


def attempt_roster(pilot=False):
    rows = []
    for dataset, views in DEVELOPMENT_VIEWS.items():
        for arm in ARMS:
            for view in views:
                if pilot and (arm != ARMS[0] or view != views[0]):
                    continue
                for mode in MODES:
                    rows.append(dict(id=f'{dataset}-{arm}-{view}-{mode}', dataset=dataset,
                                     initializer_arm=arm, view=view, mode=mode))
    return rows


def select_initial_pose(rows, view):
    if not isinstance(rows, list) or any(not isinstance(r, dict) for r in rows):
        raise ValueError('Learned starts must be a list of records')
    found = [r for r in rows if r.get('view') == view]
    if len(found) != 1:
        raise ValueError('Learned start must match exactly one declared view')
    value = found[0].get('initial_matrix')
    if not isinstance(value, list) or len(value) != 1 or len(value[0]) != 4:
        raise ValueError('Expected one 4x4 initial matrix')
    m = value[0]
    if any(not isinstance(row, list) or len(row) != 4 for row in m):
        raise ValueError('Expected one 4x4 initial matrix')
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v)
           for row in m for v in row):
        raise ValueError('Initial matrix must contain finite real numbers')
    if any(abs(a-b) > 1e-5 for a,b in zip(m[3], [0, 0, 0, 1])):
        raise ValueError('Invalid homogeneous row')
    for i in range(3):
        for j in range(3):
            if abs(sum(m[i][k]*m[j][k] for k in range(3)) - (i == j)) > 1e-3:
                raise ValueError('Initial rotation is not orthonormal')
    det = (m[0][0]*(m[1][1]*m[2][2]-m[1][2]*m[2][1])
           - m[0][1]*(m[1][0]*m[2][2]-m[1][2]*m[2][0])
           + m[0][2]*(m[1][0]*m[2][1]-m[1][1]*m[2][0]))
    if abs(det-1) > 1e-3:
        raise ValueError('Initial rotation is not proper')
    return copy.deepcopy(value)


def load_starts():
    try:
        return _load_starts()
    except (KeyError, TypeError, AttributeError, IndexError, json.JSONDecodeError) as exc:
        raise ValueError('Malformed frozen input metadata') from exc


def _load_starts():
    if BUNDLE.stat().st_size > 128*1024 or FREEZE.stat().st_size > 128*1024:
        raise ValueError('Frozen input metadata exceeds size bound')
    bundle = json.loads(BUNDLE.read_text(encoding='utf-8'))
    freeze = json.loads(FREEZE.read_text(encoding='utf-8'))
    if (canonical_sha(bundle) != BUNDLE_SHA256
            or canonical_sha(bundle) != freeze['initializations_canonical_sha256']
            or bundle['source_archive_sha256'] != SOURCE_ARCHIVE
            or set(bundle['datasets']) != set(DEVELOPMENT_VIEWS)):
        raise ValueError('Frozen learned-start identity differs')
    for dataset, views in DEVELOPMENT_VIEWS.items():
        arms = bundle['datasets'][dataset]
        if set(arms) != set(ARMS):
            raise ValueError('Incomplete initializer-arm roster')
        for rows in arms.values():
            if len(rows) != len(views) or {r['view'] for r in rows} != set(views):
                raise ValueError('Incomplete acquired-view roster')
            for view in views:
                select_initial_pose(rows, view)
    return bundle, freeze


def prepared_commands(rows):
    """Only reuse data/environment paths, never execute a prepared old command."""
    if not isinstance(rows, list) or len(rows) != 2:
        raise ValueError('Exactly two prepared development datasets are required')
    commands = {}
    allowed = {'--dataset','--data-root','--upstream','--mask','--output','--steps'}
    try:
        for row in rows:
            ds = row['stage']
            cmd = row['result']['command']
            if ds not in DEVELOPMENT_VIEWS or ds in commands or not isinstance(cmd, list):
                raise ValueError('Prepared dataset identity differs')
            if len(cmd) < 3 or cmd[1:3] != ['-m','experiments.exp39_qualified_pipeline']:
                raise ValueError('Unexpected prepared command')
            tail = cmd[3:]
            if len(tail) % 2:
                raise ValueError('Prepared flags require values')
            flags = tail[::2]
            if set(flags) != allowed or len(flags) != len(allowed):
                raise ValueError('Missing, duplicate or unknown prepared flags')
            values = dict(zip(flags,tail[1::2]))
            if values['--dataset'] != ds or any(not isinstance(v,str) or not v or v.startswith('--')
                                               for v in values.values()):
                raise ValueError('Malformed prepared command values')
            commands[ds] = (cmd[0],values)
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValueError('Malformed prepared command record') from exc
    if set(commands) != set(DEVELOPMENT_VIEWS):
        raise ValueError('Missing prepared dataset')
    return commands


def derivative_roster():
    return [dict(renderer=renderer,range_index=i,contrast=c)
            for renderer in ('spatial500','pou-2-triton','pou-2-torch','pou-4-triton','pou-4-torch')
            for i in range(3) for c in (1.,5.,10.)]


def capture_probe(identity, evaluate):
    try:
        return dict(identity,**evaluate())
    except Exception as exc:  # aqg: top-level boundary - preserve each independent probe
        return dict(identity,status='failed',error=f'{type(exc).__name__}: {exc}')


def continuation_ids(pilot, decision, identity):
    """An explicit continuation record is mandatory; pilot failures remain visible."""
    try:
        ids = [r['id'] for r in pilot['attempts']]
        wanted = {r['id'] for r in attempt_roster(True)}
        approved = decision['approved_attempts']
        remaining = {r['id'] for r in attempt_roster()}-wanted
        if (len(ids) != len(wanted) or set(ids) != wanted
                or any(r['status'] not in ('complete','failed','interrupted') for r in pilot['attempts'])
                or decision['identity'] != identity
                or decision['pilot_terminal_sha256'] != canonical_sha(pilot)
                or not isinstance(approved,list) or len(approved) != len(set(approved))
                or not set(approved) <= remaining):
            raise ValueError('Continuation requires a matching terminal pilot and declared remaining IDs')
        return approved
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValueError('Malformed continuation decision') from exc


def validate_result(job, result, *, derivatives=False):
    try:
        schema = 'DFVR-DERIVATIVE-CONTROL-1' if derivatives else 'DFVR-NATIVE-REGISTRATION-1'
        if result['schema'] != schema or result['dataset'] != job['dataset'] or result['status'] != 'complete':
            raise ValueError('Worker result schema, dataset or completion differs')
        if derivatives:
            rows=result['rows']
            keys=lambda rs:[(r['renderer'],r['range_index'],r['contrast']) for r in rs]
            if (len(rows)!=45 or sorted(keys(rows))!=sorted(keys(derivative_roster()))
                    or any(r['status']!='complete' or len(r['sweep'])!=5 for r in rows)):
                raise ValueError('Derivative probe roster is incomplete')
            for row in rows:
                if any(not isinstance(row['alignment'][k],(int,float)) or not math.isfinite(row['alignment'][k])
                       for k in ('rotation_cosine','translation_cosine')):
                    raise ValueError('Degenerate derivative alignment')
        else:
            if any(result[k]!=job[k] for k in ('initializer_arm','view','mode')):
                raise ValueError('Native result belongs to another attempt')
            if result['recipe'] != registration_recipe(job['dataset'],job['mode'],'subject01'):
                raise ValueError('Native recipe differs')
            select_initial_pose([dict(view=job['view'],initial_matrix=result['final_matrix'])],job['view'])
            if any(not isinstance(result[k],(int,float)) or not math.isfinite(result[k]) or result[k]<0
                   for k in ('initial_mtre_mm','final_mtre_mm','total_registration_s')):
                raise ValueError('Invalid native metric')
            stages=result['iterations_per_stage']
            if len(stages)!=3 or sum(stages)!=result['iterations'] or any(v<0 for v in stages):
                raise ValueError('Native stage accounting differs')
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValueError('Malformed worker result') from exc


def derivative_sweep(render, base, target, loss, steps=FD_STEPS):
    import numpy as np
    from src.fvr.xvr_learning import verify_pose_derivatives
    previous = None
    rows = []
    for er, et in steps:
        if not (math.isfinite(er) and math.isfinite(et) and er > 0 and et > 0):
            raise ValueError('FD steps must be positive finite values')
        row = verify_pose_derivatives(render, base, target, loss, eps_rot=er, eps_trans=et)
        fd = np.asarray(row['grad_finite_diff'])
        row.update(eps_rotation_rad=er, eps_translation_mm=et,
                   self_fd_pass=row['cosine_similarity'] >= .99 and row['max_relative_error'] <= .25,
                   fd_relative_change_from_previous=None if previous is None else
                   float(np.linalg.norm(fd-previous)/max(np.linalg.norm(fd), 1e-12)))
        rows.append(row)
        previous = fd
    return rows
