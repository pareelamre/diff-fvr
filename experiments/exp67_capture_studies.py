"""Experiment 67: learned starts on every evaluated view, and the capture limit (docs/plans/2026-12-19-exp67-capture-studies.md).

Three studies run the unchanged Fourier-first search and spatial search with exp66's bone worker and the vessel worker:

  * views         91 biplanar pairs, one per exp65 view, started from exp65's two archived XVR predictions of that view
  * range         the 11 exp66 bone pairs, perturbed up to 0.60 rad / 60 mm per component
  * vessel-range  Ljubljana subject02-10, the same tiers

`spatial-C64-matched` is `spatial-C64` with a candidate box widened to the starting errors. Only successes are compared:
two cases share one host, so no time is reported. `DFVR_EXP67=<study>` selects the study in the workers, and
`DFVR_EXP67_ROSTER=<file>` another list of pairs and starts for `views` (exp71's repeat of one patient).
"""
import argparse
from contextlib import contextmanager
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = 'DFVR-EXP67-1'
PLAN = 'docs/plans/2026-12-19-exp67-capture-studies.md'
ROSTER = 'docs/plans/2026-12-19-exp67-roster.json'
HYBRID, SPATIAL, MATCHED = 'hybrid-SDS-SH80', 'spatial-C64', 'spatial-C64-matched'
SPATIAL_ARMS = (SPATIAL, MATCHED)  # one search, two candidate boxes
SUCCESS_MM = 2.0
VESSELS = tuple(f'subject{i:02}' for i in range(2, 11))
TIERS = [('far', 0.30, 30.0), ('far-45', 0.45, 45.0), ('far-60', 0.60, 60.0)]  # limit per component, rad and mm
TIER_BOXES = {'far': (22.0, 34.0), 'far-45': (30.0, 49.0), 'far-60': (39.0, 64.0)}  # candidate box, deg and mm
SWEEP = dict(seed_offset=10000, tier_base=3)  # `far` is the capture sweep's fourth tier: same seeds, same starts
STUDIES = {
    'views': dict(arms=(HYBRID, SPATIAL, MATCHED), inits=1, timeout_s=1200,
                  boxes={MATCHED: {'native': (16.0, 100.0), 'fourier': (16.0, 100.0)}}),
    'range': dict(arms=(HYBRID, MATCHED), inits=4, timeout_s=3600, boxes={MATCHED: TIER_BOXES}, **SWEEP),
    'vessel-range': dict(arms=(HYBRID, MATCHED), inits=2, timeout_s=5400, boxes={MATCHED: TIER_BOXES},
                         arm_tiers={MATCHED: ('far',)}, **SWEEP)}
INIT_BINS_MM = (0, 20, 40, 60, 100, math.inf)


def text_digest(name):
    """Digest with LF line ends, as the payload archive stores text."""
    return hashlib.sha256((ROOT / name).read_bytes().replace(b'\r\n', b'\n')).hexdigest()


def roster_path():
    return os.environ.get('DFVR_EXP67_ROSTER') or ROSTER


def active_study():
    study = os.environ.get('DFVR_EXP67') or None
    if study is not None and study not in STUDIES:
        raise ValueError(f'Unknown exp67 study {study!r}')
    return study


@contextmanager
def use_environment(name, value):
    previous = os.environ.get(name)
    os.environ[name] = value
    try:
        yield
    finally:
        if previous is None:
            del os.environ[name]
        else:
            os.environ[name] = previous


def use_study(study):
    return use_environment('DFVR_EXP67', study)


def use_roster(path):
    return use_environment('DFVR_EXP67_ROSTER', path)


def configure(P, study):
    """exp54's protocol with one study's tiers and candidate boxes; everything else is unchanged."""
    s, (_, _, _, wide_deg, wide_mm) = STUDIES[study], P['tiers'][1]
    if study == 'views':  # the starts come from the roster, so the perturbation limits are unused
        tiers = [(name, 0.0, 0.0, wide_deg, wide_mm) for name in ('native', 'fourier')]
    else:
        tiers = [(*tier, wide_deg, wide_mm) for tier in TIERS]
    config = dict(study=study, tiers=tiers, inits_per_tier=s['inits'], boxes=s['boxes'], arm_tiers=s.get('arm_tiers', {}),
                  seed_offset=s.get('seed_offset', 0), tier_base=s.get('tier_base', 0), plan_sha256=text_digest(PLAN),
                  roster_sha256=text_digest(roster_path()))
    return dict(P, tiers=tiers, inits_per_tier=s['inits'], exp67=config,
                sha256=hashlib.sha256((P['sha256'] + json.dumps(config, sort_keys=True)).encode()).hexdigest())


def seed_offset(subject, tier_index, init_index, config):
    """exp54's seed formula, continued over the sweep's tiers."""
    return (int(subject.removeprefix('subject')) * 100 + (tier_index + config['tier_base']) * 20 + init_index + config['seed_offset'])


def arm_starts(P, arm, smoke=False):
    """The starts of one arm, in order; the smoke run takes the first."""
    allowed = P.get('exp67', {}).get('arm_tiers', {}).get(arm)
    starts = [(tier[0], i + 1) for tier in P['tiers'] for i in range(P['inits_per_tier']) if allowed is None or tier[0] in allowed]
    return starts[:1] if smoke else starts


def candidate_box(P, arm, tier):
    """(degrees, mm, whether candidate 0 is the start itself) for the spatial search."""
    box = P.get('exp67', {}).get('boxes', {}).get(arm, {}).get(tier)
    if box is not None:
        return (*box, True)
    if arm == MATCHED:
        raise ValueError(f'No matched box for tier {tier}')
    return next((t[3], t[4], tier == 'bounded') for t in P['tiers'] if t[0] == tier)


def roster():
    return json.loads((ROOT / roster_path()).read_text(encoding='utf-8'))


def study_cases(study):
    if study == 'views':
        return [c['id'] for c in roster()['cases']]
    if study == 'vessel-range':
        return list(VESSELS)
    from experiments.exp66_bone_pipeline import cases
    return cases()


def view_case(case_id):
    """One pair of the `views` study in the shape of a coverage-roster case, and its two archived starts."""
    case = next((c for c in roster()['cases'] if c['id'] == case_id), None)
    if case is None:
        raise ValueError(f'{case_id}: not in the exp67 roster')
    return {k: v for k, v in case.items() if k != 'starts'}, case['starts']


# Roster ---------------------------------------------------------------------------------------------------------------

def separation(a, b):
    return math.degrees(math.acos(max(-1.0, min(1.0, sum(x * y for x, y in zip(a, b))))))


def partner(first, axes, dataset, excluded=()):
    """The second view of a pair, from the optical axes alone: on femur the largest separation from `first`, on
    DeepFluoro the separation nearest to two thirds of the specimen's largest one. Ties go to the lower view name."""
    usable = sorted(v for v in axes if v not in excluded)
    angles = {v: separation(axes[first], axes[v]) for v in usable if v != first}
    angles = {v: x for v, x in angles.items() if x >= 1.0}  # as coverage.select_pairs
    if dataset == 'femur':
        chosen = min(angles, key=lambda v: (-round(angles[v], 10), v))
        return chosen, angles[chosen], 'largest_separation_from_first_view'
    target = max(separation(axes[a], axes[b]) for a, b in itertools.combinations(usable, 2)) * (2 / 3)
    chosen = min(angles, key=lambda v: (round(abs(angles[v] - target), 10), v))
    return chosen, angles[chosen], 'nearest_two_thirds_of_specimen_maximum'


def reference_update(error):
    """The update (3 rotations in degrees, 3 translations in mm) the spatial search would need: _se3_exp(update) = `error`,
    where `error` @ start = reference. Like _se3_exp it takes the translation directly."""
    import numpy as np
    R = np.asarray(error, float)[:3, :3]
    angle = math.acos(max(-1.0, min(1.0, (np.trace(R) - 1) / 2)))
    scale = angle / (2 * math.sin(angle)) if angle > 1e-9 else 0.5
    rotation = [math.degrees(scale * (R[i, j] - R[j, i])) for i, j in ((2, 1), (0, 2), (1, 0))]
    return rotation + [float(x) for x in np.asarray(error, float)[:3, 3]]


def build_roster(camera_root, archives):
    """Pairs from camera metadata and starts from exp65's archived registrations; no exp67 outcome exists yet."""
    from zipfile import ZipFile
    import numpy as np
    from experiments.coverage import case_seed, digest, load_camera
    inventory = {(i['dataset'], i['subject']): i for i in json.loads(
        (ROOT / 'outputs/coverage-20261130/acquisition-v4/roster.json').read_text(encoding='utf-8'))['inventory']}
    starts, sources = {}, {}
    for path in archives:
        sources[path.parent.name + '/' + path.name] = digest(path)
        with ZipFile(path) as z:
            for name in sorted(z.namelist()):
                if not (name.startswith('full/') and name.endswith('/register/trials.jsonl')):
                    continue
                for line in z.read(name).decode('utf-8').splitlines():
                    r = json.loads(line)
                    if r['method'] != 'xvr-pyramid':
                        continue
                    entry = starts.setdefault((r['dataset'], r['subject'], r['view']), {})
                    if r['initializer'] in entry:
                        raise ValueError(f'{name}: repeated prediction')
                    entry[r['initializer']] = dict(
                        view=r['view'], initial_pose=r['initial_pose'], init_mtre_mm=r['init_mtre_mm'], checkpoint_sha256=r['checkpoint_sha256'],
                        xvr_single_view_mtre_mm=r['final_mtre_mm'])
    axes, out = {}, []
    for (dataset, subject, view), entry in sorted(starts.items()):
        if set(entry) != {'native', 'fourier'}:
            raise ValueError(f'{dataset}/{subject}/{view}: needs both predictions')
        key = f'{dataset}/{subject}'
        if key not in axes:
            axes[key] = {p.stem: load_camera(p)['axis'] for p in sorted((camera_root / key / 'xrays').glob('*.pt'))}
        reference = np.array(load_camera(camera_root / key / 'xrays' / f'{view}.pt')['pose'], float).reshape(4, 4)
        for start in entry.values():  # only for reporting whether a candidate box contains the reference
            start['reference_update'] = reference_update(reference @ np.linalg.inv(np.array(start['initial_pose'], float).reshape(4, 4)))
        second, angle, rule = partner(view, axes[key], dataset, inventory[(dataset, subject)].get('excluded_views') or ())
        pair = [view, second]
        out.append(dict(id=f"{dataset}_{subject}_{'-'.join(pair)}", dataset=dataset, subject=subject, views=pair, angle_deg=angle,
                        rule=rule, seed=case_seed(dataset, subject, pair), starts=entry))
    return dict(schema='DFVR-EXP67-ROSTER-1', sources=sources, axes=axes, cases=out)


# Execution ------------------------------------------------------------------------------------------------------------

def study_protocol(study):
    """The executed protocol and the identity its workers must record."""
    with use_study(study):
        if study == 'vessel-range':
            from experiments.vessel_pipeline_run import protocol_identity, registration_protocol
            P = registration_protocol()
        else:
            from experiments.exp66_bone_pipeline import exp54_protocol, protocol_identity
            P = exp54_protocol()
        return P, protocol_identity(P)


def expected_delta(study, case, P, tier, init):
    """What a worker must record for one start: the perturbation drawn from its seed, or for `views` the archived pose."""
    import numpy as np
    from experiments.coverage import case_seed
    if study == 'views':
        return np.array(view_case(case['id'])[1][tier]['initial_pose'], np.float32).reshape(1, 4, 4).tolist()
    index, (_, rot, trans, _, _) = next((i, t) for i, t in enumerate(P['tiers']) if t[0] == tier)
    base = case['seed'] if study == 'range' else case_seed('ljubljana', case['subject'], ['frontal', 'lateral'])
    rng = np.random.default_rng(base + seed_offset(case['subject'], index, init - 1, P['exp67']))
    return np.concatenate([rng.uniform(-rot, rot, (1, 3)), rng.uniform(-trans, trans, (1, 3))], axis=1).tolist()


def load_study_case(study, case_id):
    if study == 'views':
        return view_case(case_id)[0]
    if study == 'vessel-range':
        return dict(id=f'ljubljana_{case_id}', dataset='ljubljana', subject=case_id)
    from experiments.exp52_refinement_budget import load_case
    return load_case(case_id.split('_', 1)[0], case_id)


def start_update(study, case, tier, delta):
    """reference_update of one start."""
    if study == 'views':
        return view_case(case['id'])[1][tier]['reference_update']
    import numpy as np
    import torch
    from diffdrr.pose import convert
    d = torch.tensor(delta, dtype=torch.float64)
    moved = convert(d[:, :3], d[:, 3:], parameterization='euler_angles', convention='ZYX').matrix[0].numpy()  # start @ reference^-1
    return reference_update(np.linalg.inv(moved))


def planned_counts():
    """Planned starts per study, dataset and arm: the denominator if an arm timed out or crashed."""
    out = {}
    for study, s in STUDIES.items():
        P, _ = study_protocol(study)
        for case_id in study_cases(study):
            counts = out.setdefault(study, {}).setdefault(load_study_case(study, case_id)['dataset'], dict.fromkeys(s['arms'], 0))
            for arm in s['arms']:
                counts[arm] += len(arm_starts(P, arm))
    return out


def finite(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) and x >= 0


def validate_case(study, case_id, results, source_sha, smoke=False):
    """All arms of one case: planned starts, one protocol, source, GPU and input set, and the same starting poses.
    Returns one row per start. A start that raised stays as a failure."""
    P, expected = study_protocol(study)
    case, arms = load_study_case(study, case_id), STUDIES[study]['arms']
    if set(results) != set(arms):
        raise ValueError(f'{case_id}: arms differ from the plan')
    first, starts = results[arms[0]], {}
    for arm in arms:
        v = results[arm]
        if v['arm'] != arm or v['protocol_sha256'] != expected or bool(v.get('smoke')) != smoke:
            raise ValueError(f'{case_id} {arm}: not a result of this protocol and mode')
        if not source_sha or v['source_archive_sha256'] != source_sha:
            raise ValueError(f'{case_id} {arm}: executed source differs from the launch')
        if (v['case']['id'] if 'case' in v else f"ljubljana_{v['subject']}") != case['id']:
            raise ValueError(f'{case_id} {arm}: result names another case')
        for key in ('input_sha256', 'gpu_uuid', 'software'):
            if not v.get(key) or v[key] != first[key]:
                raise ValueError(f'{case_id} {arm}: {key} differs between arms')
        if [(r['tier'], r['init_idx']) for r in v['rows']] != arm_starts(P, arm, smoke):
            raise ValueError(f'{case_id} {arm}: starts differ from the plan')
        for r in v['rows']:
            key = (r['tier'], r['init_idx'])
            if not ((r['status'] == 'complete' and finite(r['final_mtre_mm'])) or (r['status'] == 'failed' and r['final_mtre_mm'] is None)):
                raise ValueError(f'{case_id} {arm} {key}: malformed outcome')
            if r['candidate_box'] != (list(candidate_box(P, arm, key[0])) if arm in SPATIAL_ARMS else None):
                raise ValueError(f'{case_id} {arm} {key}: candidates drawn from another box')
            init = r['init_mtre_mm'] if 'init_mtre_mm' in r else r['initial_mtre_mm']
            row = starts.setdefault(key, dict(study=study, case_id=case['id'], dataset=case['dataset'], subject=case['subject'], tier=key[0],
                                              init_idx=key[1], init_mtre_mm=init, initial_delta=r['initial_delta'], arms={}))
            if r['initial_delta'] != row['initial_delta'] or init != row['init_mtre_mm']:
                raise ValueError(f'{case_id} {key}: arms started from different poses')
            row['arms'][arm] = dict(status=r['status'], mtre_mm=r['final_mtre_mm'], error=r.get('error'),
                                    success=r['status'] == 'complete' and r['final_mtre_mm'] < SUCCESS_MM)
    for (tier, init), row in starts.items():
        if row['initial_delta'] != expected_delta(study, case, P, tier, init):
            raise ValueError(f'{case_id} {tier} {init}: start differs from its seed or archived pose')
        update = [abs(x) for x in start_update(study, case, tier, row['initial_delta'])]
        for arm in set(row['arms']) & set(SPATIAL_ARMS):
            deg, mm, _ = candidate_box(P, arm, tier)
            row['arms'][arm]['reference_in_box'] = max(update[:3]) <= deg and max(update[3:]) <= mm
        if study == 'views':
            archived = view_case(case_id)[1][tier]
            if not math.isclose(row['init_mtre_mm'], archived['init_mtre_mm'], rel_tol=0, abs_tol=0.02):
                raise ValueError(f'{case_id} {tier}: start differs from the archived prediction')
            row['xvr_single_view_mtre_mm'] = archived['xvr_single_view_mtre_mm']
    return [starts[k] for k in arm_starts(P, HYBRID, smoke)]


def run(a):
    """One case: each arm in its own process on the lane's GPU, then validation. Compilation caches are kept per lane."""
    import subprocess
    from experiments.allocator_training_protocol import CACHES
    from experiments.process_resources import run_profiled
    source_sha = os.environ.get('DFVR_SOURCE_SHA256')
    if not source_sha:
        raise ValueError('DFVR_SOURCE_SHA256 must name the executed source archive')
    if a.case_id not in study_cases(a.study):
        raise ValueError(f'{a.case_id}: outside the {a.study} study')
    expected = study_protocol(a.study)[1]
    folder = a.output / a.study / a.case_id
    folder.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(ROOT), str(ROOT / 'src')]), CUDA_VISIBLE_DEVICES=str(a.gpu_index),
               DFVR_EXP67=a.study)
    for key in CACHES:
        (a.cache_root / key).mkdir(parents=True, exist_ok=True)
        env[key] = str(a.cache_root / key)
    worker = (['experiments.vessel_pipeline_run', 'worker', '--subject'] if a.study == 'vessel-range'
              else ['experiments.exp66_bone_pipeline', 'worker', '--case-id'])
    results, attempts = {}, []
    for arm in STUDIES[a.study]['arms']:
        attempt, result = dict(arm=arm, status='failed'), folder / arm / 'result.json'
        cmd = [sys.executable, '-u', '-m', *worker, a.case_id, '--arm', arm, '--data-root', str(a.data_root), '--output', str(folder / arm)]
        try:
            with (folder / f'{arm}.log').open('x', encoding='utf-8') as log:
                telemetry = run_profiled(cmd + (['--smoke'] if a.smoke else []), folder / f'{arm}-resources.json', gpu_required=True,
                                         gpu_index=a.gpu_index, stdout=log, env=env, result_path=result, protocol_sha256=expected,
                                         timeout_s=STUDIES[a.study]['timeout_s'], max_gap_s=60.0)  # no timing claim needs dense samples
            attempt['telemetry'] = telemetry
            if telemetry['status'] != 'ok' or telemetry['returncode'] != 0:
                raise ValueError(f"worker ended with {telemetry['status']}, code {telemetry['returncode']}")
            if telemetry['result_sha256'] != hashlib.sha256(result.read_bytes()).hexdigest():
                raise ValueError('result differs from the profiled one')
            results[arm] = json.loads(result.read_text(encoding='utf-8'))
            attempt['status'] = 'complete'
        except (OSError, ValueError, KeyError, RuntimeError, subprocess.SubprocessError) as exc:
            attempt['error'] = f'{type(exc).__name__}: {exc}'
        attempts.append(attempt)
    record = dict(schema=SCHEMA, study=a.study, case_id=a.case_id, smoke=a.smoke, attempts=attempts, status='incomplete')
    if len(results) == len(STUDIES[a.study]['arms']):
        try:
            rows = validate_case(a.study, a.case_id, results, source_sha, a.smoke)
            raised = [v['error'] for r in rows for v in r['arms'].values() if v['status'] != 'complete']
            record.update(status='complete', starts=len(rows), raised=raised)
        except (ValueError, KeyError, TypeError) as exc:
            record.update(status='invalid', error=f'{type(exc).__name__}: {exc}')
    (folder / 'complete.json').write_text(json.dumps(record, indent=1), encoding='utf-8')
    print('EXP67_CASE', a.study, a.case_id, record['status'], record.get('raised'), flush=True)
    if record['status'] != 'complete' or (a.smoke and record['raised']):
        raise SystemExit(f'{a.case_id}: incomplete, or a smoke start raised; logs retained')


# Summary --------------------------------------------------------------------------------------------------------------

def load_results(root, source_sha):
    """Every planned case under one launch's results folder, re-validated from the raw worker results."""
    rows, missing = [], []
    for folder in sorted(p.parent for p in root.glob('full/*/*/complete.json')):
        record = json.loads((folder / 'complete.json').read_text(encoding='utf-8'))
        study, case_id = record['study'], record['case_id']
        if record['status'] != 'complete' or record['smoke']:
            missing.append(dict(study=study, case_id=case_id, status=record['status'], error=record.get('error'),
                                arms={t['arm']: t.get('error', t['status']) for t in record['attempts']}))
            continue
        results = {arm: json.loads((folder / arm / 'result.json').read_text(encoding='utf-8')) for arm in STUDIES[study]['arms']}
        rows += validate_case(study, case_id, results, source_sha)
    return rows, missing


def bootstrap(rows, value, draws=10000, seed=67):
    """Percentile interval of the mean of value(row), resampling specimens."""
    import numpy as np
    groups = {}
    for r in rows:
        groups.setdefault((r['dataset'], r['subject']), []).append(value(r))
    sums = np.array([sum(g) for g in groups.values()], float)
    sizes = np.array([len(g) for g in groups.values()], float)
    pick = np.random.default_rng(seed).integers(0, len(sums), (draws, len(sums)))
    return [float(x) for x in np.percentile(sums[pick].sum(1) / sizes[pick].sum(1), (2.5, 97.5))]


def describe(rows):
    """Successes per arm, the hybrid's paired gains and losses, and success by initial mTRE."""
    def outcomes(r):
        done = {arm: v['success'] for arm, v in r['arms'].items()}
        if 'xvr_single_view_mtre_mm' in r:
            done['xvr-single-view'] = r['xvr_single_view_mtre_mm'] < SUCCESS_MM
        return done
    table = [(r, outcomes(r)) for r in rows]
    out = dict(n=len(rows), specimens=len({(r['dataset'], r['subject']) for r in rows}), arms={})
    for arm in (HYBRID, SPATIAL, MATCHED, 'xvr-single-view'):
        paired = [(r, o) for r, o in table if arm in o]
        if not paired:
            continue
        entry = dict(n=len(paired), success=sum(o[arm] for _, o in paired),
                     interval=bootstrap([dict(r, ok=o[arm]) for r, o in paired], lambda r: r['ok']))
        if arm != HYBRID:
            entry.update(hybrid_success=sum(o[HYBRID] for _, o in paired), hybrid_gained=sum(o[HYBRID] and not o[arm] for _, o in paired),
                         hybrid_lost=sum(o[arm] and not o[HYBRID] for _, o in paired),
                         difference_interval=bootstrap([dict(r, d=o[HYBRID] - o[arm]) for r, o in paired], lambda r: r['d']))
        entry['by_init_mtre'] = [dict(from_mm=lo, to_mm=None if hi == math.inf else hi, n=len(part), success=sum(part))
                                 for lo, hi in zip(INIT_BINS_MM, INIT_BINS_MM[1:])
                                 for part in [[o[arm] for r, o in paired if lo <= r['init_mtre_mm'] < hi]]]
        if arm in SPATIAL_ARMS:
            inside = [(r['arms'][arm]['reference_in_box'], o[arm]) for r, o in paired]
            entry['reference_in_box'] = dict(n=sum(b for b, _ in inside), success=sum(ok for b, ok in inside if b),
                                             success_outside=sum(ok for b, ok in inside if not b))
        out['arms'][arm] = entry
    return out


def summarise(rows, sweep=None):
    """`sweep`: {(case id, init): success} of the capture sweep's Fourier-first arm on the far tier."""
    out = {}
    for study in STUDIES:
        chosen = [r for r in rows if r['study'] == study]
        if not chosen:
            continue
        split = {}
        for dataset in sorted({r['dataset'] for r in chosen}):
            part = [r for r in chosen if r['dataset'] == dataset]
            split[dataset] = dict(all=describe(part), **{t: describe([r for r in part if r['tier'] == t])
                                                         for t in dict.fromkeys(r['tier'] for r in part)})
            unseen = [r for r in part if study != 'views' and not (r['tier'] == 'far' and r['init_idx'] <= 2)]
            if unseen:  # without the starts whose outcome the sweep had already shown
                split[dataset]['new_starts'] = describe(unseen)
        out[study] = split
        if sweep and study != 'views':
            repeated = [(r['arms'][HYBRID]['success'], sweep[(r['case_id'], r['init_idx'])]) for r in chosen
                        if r['tier'] == 'far' and (r['case_id'], r['init_idx']) in sweep]
            out[study]['sweep_repeat'] = dict(n=len(repeated), agree=sum(a == b for a, b in repeated))
    return out


def read_sweep(archives):
    """The far-tier Fourier-first outcomes of the capture sweep's archives, with the starts they ran from."""
    from zipfile import ZipFile
    outcome, deltas = {}, {}
    for path in archives:
        with ZipFile(path) as z:
            for name in z.namelist():
                if not name.endswith(f'{HYBRID}/result.json') or 'smoke' in name:
                    continue
                v = json.loads(z.read(name))
                case_id = v['case']['id'] if 'case' in v else f"ljubljana_{v['subject']}"
                for r in v['rows']:
                    if r['tier'] == 'far':
                        outcome[(case_id, r['init_idx'])] = r['status'] == 'complete' and r['final_mtre_mm'] < SUCCESS_MM
                        deltas[(case_id, r['init_idx'])] = r['initial_delta']
    return outcome, deltas


def aggregate(a):
    rows, missing = [], []
    for root in a.results:  # one folder per launch: unpacked results with launch-status.json
        status = json.loads((root / 'launch-status.json').read_text(encoding='utf-8'))
        found, absent = load_results(root, status['archive_sha256'])
        rows, missing = rows + found, missing + absent
    keys = [(r['study'], r['case_id'], r['tier'], r['init_idx']) for r in rows]
    if len(set(keys)) != len(keys):
        raise ValueError('A start appears in two launches')
    outcome, deltas = read_sweep(a.sweep) if a.sweep else ({}, {})
    for r in rows:
        if r['tier'] == 'far' and deltas.get((r['case_id'], r['init_idx']), r['initial_delta']) != r['initial_delta']:
            raise ValueError(f"{r['case_id']}: far start {r['init_idx']} is not the sweep's")
    done = {(r['study'], r['case_id']) for r in rows} | {(m['study'], m['case_id']) for m in missing}
    for study in STUDIES:
        for case_id in study_cases(study):
            if (study, load_study_case(study, case_id)['id']) not in done and (study, case_id) not in done:
                missing.append(dict(study=study, case_id=case_id, status='not_run'))
    out = dict(schema=SCHEMA + '-SUMMARY', plan_sha256=text_digest(PLAN), roster_sha256=text_digest(roster_path()), missing=missing,
               planned=planned_counts(), summary=summarise(rows, outcome), rows=rows)
    with a.out.open('x', encoding='utf-8') as f:
        json.dump(out, f, indent=1, allow_nan=False)
    for study, split in out['summary'].items():
        for dataset, tiers in split.items():
            for tier, d in tiers.items() if dataset != 'sweep_repeat' else ():
                print(study, dataset, tier, {arm: f"{v['success']}/{v['n']}" for arm, v in d['arms'].items()})
        print(study, 'sweep repeat', split.get('sweep_repeat'))
    print('missing cases', len(missing))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)
    b = sub.add_parser('roster')
    b.add_argument('--camera-root', type=Path, required=True)
    b.add_argument('--archives', type=Path, nargs='+', required=True, help="exp65's result archives")
    r = sub.add_parser('run')
    r.add_argument('--study', choices=tuple(STUDIES), required=True)
    r.add_argument('--case-id', required=True)
    r.add_argument('--data-root', type=Path, required=True)
    r.add_argument('--output', type=Path, required=True)
    r.add_argument('--cache-root', type=Path, required=True, help='compilation caches of this lane')
    r.add_argument('--gpu-index', type=int, required=True)
    r.add_argument('--smoke', action='store_true')
    g = sub.add_parser('aggregate')
    g.add_argument('--results', type=Path, nargs='+', required=True)
    g.add_argument('--sweep', type=Path, nargs='*', help="the capture sweep's bone and vessel archives")
    g.add_argument('--out', type=Path, required=True)
    a = p.parse_args(argv)
    if a.command == 'roster':
        with (ROOT / ROSTER).open('x', encoding='utf-8', newline='\n') as f:
            json.dump(build_roster(a.camera_root, a.archives), f, indent=1, allow_nan=False)
    else:
        dict(run=run, aggregate=aggregate)[a.command](a)


if __name__ == '__main__':
    main()
