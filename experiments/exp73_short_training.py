"""Experiment 73, step 1: can the wide Fourier-first search do without patient training? (docs/plans/2026-12-26-exp73-short-training.md)

Every pair is searched with exp72's 35-degree grid from starts that saw no patient training: XVR's public network (`public`, femur) and
the middle of XVR's training range (`standard`, no network).

  pairs      freeze the pairs of the two patients that exp67 left out
  run        one patient: its starts, then every pair in its own process
  aggregate  the plan's stop rule
"""
import argparse
import json
import os
from pathlib import Path
from statistics import median
import zipfile

from experiments import exp67_capture_studies as exp67, exp72_learning_ideas as exp72

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = 'DFVR-EXP73-SHORT-TRAINING-1'
PLAN = 'docs/plans/2026-12-26-exp73-short-training.md'
PAIRS = 'docs/plans/2026-12-26-exp73-pairs.json'
EXP55 = 'outputs/refinement-budget-20261205/colab-end-to-end/exp55-inputs.json'
MODULE = 'experiments.exp73_short_training'
ADDED = (('deepfluoro', 'subject01'), ('femur', 'subject01'))
PATIENTS = ADDED + exp72.PATIENTS
STANDARD = {'femur': {'standard-105': 105.0, 'standard-172': 172.5, 'standard-240': 240.0}, 'deepfluoro': {'standard': 180.0}}
# The plan's stop rule.
N_FEMUR, FEMUR_ENOUGH, N_PELVIS, PELVIS_ENOUGH = 40, 36, 77, 74


# ------------------------------------------------------------------------------------------ pairs and starts

def freeze_pairs(camera_root):
    """One pair per X-ray that exp55 froze for each subject01, without the flagged ones, with exp67's rule for the second view."""
    from experiments.coverage import case_seed, load_camera
    frozen, cases = exp72.read_json(ROOT / EXP55), []
    for dataset, subject in ADDED:
        excluded = exp72.excluded_views(dataset, subject)
        axes = {p.stem: load_camera(p)['axis'] for p in sorted((camera_root / dataset / subject / 'xrays').glob('*.pt'))}
        for view in (v for v in frozen[dataset]['views'] if v not in excluded):
            second, angle, rule = exp67.partner(view, axes, dataset, excluded)
            cases.append(dict(id=f'{dataset}_{subject}_{view}-{second}', dataset=dataset, subject=subject, views=[view, second], angle_deg=angle, rule=rule,
                              seed=case_seed(dataset, subject, [view, second])))
    return dict(schema='DFVR-EXP73-PAIRS-1', cases=cases)


def pairs(patient=None):
    """All pairs, or those of one patient: exp67's 91 and the frozen ones."""
    archived = [{k: v for k, v in c.items() if k != 'starts'} for c in exp72.read_json(ROOT / exp67.ROSTER)['cases']]
    return [c for c in archived + exp72.read_json(ROOT / PAIRS)['cases'] if patient in (None, (c['dataset'], c['subject']))]


def start_names(dataset):
    return (['public'] if dataset == 'femur' else []) + list(STANDARD[dataset])


def standard_pose(profile, alpha):
    """The middle of XVR's training range, turned to ``alpha`` degrees, in the convention of XVR's pose sampler."""
    import torch
    from diffdrr.pose import convert

    def middle(*names):
        return torch.tensor([[(profile[f'{n}min'] + profile[f'{n}max']) / 2 for n in names]])
    return convert(torch.cat([torch.tensor([[alpha]]), middle('beta', 'gamma')], 1), middle('tx', 'ty', 'tz'),
                   parameterization='euler_angles', convention='ZXY', degrees=True)


def fixed_starts(patient, angles, views):
    """Starts without a network, placed like XVR's training poses: at the CT's center, without the alignment of the network's output."""
    import torch
    center, found = patient.module.make_translation(torch.tensor(patient.volume.volume.get_center(), dtype=torch.float32)[None]), {}
    for name, alpha in angles.items():
        pose = standard_pose(patient.profile, alpha).compose(center).cuda().matrix
        found[name] = {v: dict(pose=pose.detach().cpu().reshape(4, 4).tolist(), mtre_mm=patient.error(pose.detach(), v)) for v in views}
    return found


def add_updates(patient, found):
    """Adds to every start what the search would have to find, for the report only."""
    import numpy as np
    import torch
    for poses in found.values():
        for view, start in poses.items():
            reference = torch.load(patient.folder / 'xrays' / f'{view}.pt', weights_only=True, map_location='cpu')['pose'].double().numpy().reshape(4, 4)
            start['update'] = exp67.reference_update(reference @ np.linalg.inv(np.array(start['pose'], float)))


def starts(args):
    """The starts of one patient, as the roster that exp66's worker reads. The X-rays' reference poses only measure the starts."""
    from experiments.learning_protocol import verify_development_inputs
    from experiments.native_density_cache import density_patch
    patient, cases = exp72.Patient(args), pairs(tuple(args.case_id.split('-')))
    views, found = sorted({c['views'][0] for c in cases}), {}
    verify_development_inputs(args.data_root, patient.dataset, patient.subject, views)
    if 'public' in start_names(patient.dataset):
        with density_patch(patient.module, patient.density):
            exp72.seed_all()
            found['public'] = patient.predict(patient.trainer(0), views)
    found.update(fixed_starts(patient, STANDARD[patient.dataset], views))
    add_updates(patient, found)
    exp72.write(args.output / 'roster.json', roster(cases, found))


def roster(cases, found, names=None):
    """``found``: {start name: {view: dict(pose, mtre_mm, update)}}; the update is what the search would have to find, for the report only."""
    def start(name, view):
        s = found[name][view]
        return dict(view=view, initial_pose=s['pose'], init_mtre_mm=s['mtre_mm'], checkpoint_sha256=None, xvr_single_view_mtre_mm=None, reference_update=s['update'])
    return dict(schema='DFVR-EXP73-ROSTER-1', cases=[dict(c, starts={n: start(n, c['views'][0]) for n in names or start_names(c['dataset'])}) for c in cases])


# ------------------------------------------------------------------------------------------ search and one task of the kernel

def widened(P, names):
    """exp66's running protocol with one start per name and exp72's rotation grid."""
    return exp72.customise(dict(P, sds=dict(P['sds'], rotation_deg=exp72.WIDE_DEG)), tiers=names, label='exp73')


def search(args):
    from experiments import exp66_bone_pipeline as exp66
    protocol = exp66.exp54_protocol
    os.environ.update(DFVR_EXP67='views', DFVR_EXP67_ROSTER=str(args.roster.resolve()))
    exp66.exp54_protocol = lambda: widened(protocol(), start_names(args.case_id.split('_')[0]))
    exp66.worker(argparse.Namespace(case_id=args.case_id, arm=exp67.HYBRID, data_root=args.data_root, output=args.output, smoke=False))


def run(args):
    """A smoke run is the whole chain on the patient's first pair."""
    folder, home = args.output / args.study / args.case_id, args.data_root.parent
    folder.mkdir(parents=True, exist_ok=False)
    shared, private = home / 'exp73-shared', home / 'exp73-private' / f"{'smoke' if args.smoke else 'full'}-{args.case_id}"
    if args.smoke:
        exp72.fetch_shared(shared)
    whole = argparse.Namespace(**{**vars(args), 'smoke': False})
    codes = dict(starts=exp72.child(whole, 'starts', folder / 'starts', '--case-id', args.case_id, '--shared', shared, '--private', private, module=MODULE))
    if not codes['starts']:
        cases = pairs(tuple(args.case_id.split('-')))
        for case in cases[:1] if args.smoke else cases:
            codes[case['id']] = exp72.child(whole, 'search', folder / 'search' / case['id'], '--case-id', case['id'], '--roster', folder / 'starts' / 'roster.json', module=MODULE)
    exp72.write(folder / 'complete.json', dict(schema=SCHEMA, patient=args.case_id, smoke=args.smoke, codes=codes))
    print('EXP73_TASK', args.case_id, {k: v for k, v in codes.items() if v} or 'ok', flush=True)
    if any(codes.values()):
        raise SystemExit(f'{args.case_id}: a step failed; logs retained')


# ------------------------------------------------------------------------------------------ analysis

def standard_row(rows):
    """The result that counts without a network: the lowest image loss among the standard starts. The reference pose has no part in it."""
    complete = [r for name, r in rows.items() if name.startswith('standard') and r['status'] == 'complete']
    return min(complete, key=lambda r: r['final_edge_loss']) if complete else None


def judge(results):
    """``results``: {pair id: {start name: row}}, every planned pair and start exactly once."""
    planned = {c['id']: c for c in pairs()}
    if set(results) != set(planned) or any(set(results[i]) != set(start_names(c['dataset'])) for i, c in planned.items()):
        raise ValueError('Results differ from the planned pairs and starts; a lost case must be repeated or explained first')
    solved = {i: dict(standard=exp72.ok(standard_row(rows)), any_standard=any(exp72.ok(r) for n, r in rows.items() if n.startswith('standard')),
                      **({'public': exp72.ok(rows['public'])} if 'public' in rows else {})) for i, rows in results.items()}

    def count(ids):
        ids = list(ids)
        return dict(n=len(ids), **{k: sum(solved[i][k] for i in ids) for k in (solved[ids[0]] if ids else ())})
    patient = {i: (c['dataset'], c['subject']) for i, c in planned.items()}
    femur = count(i for i, p in patient.items() if p[0] == 'femur' and p != exp72.BORDERLINE)
    pelvis = count(i for i, p in patient.items() if p[0] == 'deepfluoro')
    if (femur['n'], pelvis['n']) != (N_FEMUR, N_PELVIS):
        raise ValueError('The pairs differ from the plan')
    return dict(stop=max(femur['public'], femur['standard']) >= FEMUR_ENOUGH, pelvis_needs_no_network=pelvis['standard'] >= PELVIS_ENOUGH, femur=femur, pelvis=pelvis,
                borderline=count(i for i, p in patient.items() if p == exp72.BORDERLINE), patients={'/'.join(p): count(i for i in patient if patient[i] == p) for p in PATIENTS})


def expected_protocol(dataset):
    """What every worker must record: the archived search with the wide grid. The roster's digest differs per patient."""
    from experiments import exp66_bone_pipeline as exp66
    with exp67.use_study('views'):
        return comparable(widened(exp66.exp54_protocol(), start_names(dataset)))


def comparable(P):
    P = json.loads(json.dumps(P))
    P['exp67'].pop('roster_sha256')
    return {k: v for k, v in P.items() if k != 'sha256'}


def turn(start):
    """The largest rotation about one axis (degrees) from a start to the reference, as the search grid counts it."""
    return max(map(abs, start['reference_update'][:3]))


def outside_grid(rosters, wanted):
    """Pairs whose reference lies outside the grid of every standard start."""
    return sum(min(turn(s) for n, s in starts.items() if n.startswith('standard')) > exp72.WIDE_DEG for case, starts in rosters.items() if wanted(case))


def aggregate(args):
    import numpy as np
    results, rosters, protocols = {}, {}, {d: expected_protocol(d) for d in STANDARD}
    with zipfile.ZipFile(args.results) as z:
        for name in z.namelist():
            if name.startswith('full/') and name.endswith('/starts/roster.json'):
                rosters.update({c['id']: c['starts'] for c in json.loads(z.read(name))['cases']})
            elif name.startswith('full/') and name.endswith('/result.json'):
                result = json.loads(z.read(name))
                case, rows = result['case']['id'], {r['tier']: r for r in result['rows']}
                if case in results or len(rows) != len(result['rows']) or result['arm'] != exp67.HYBRID or comparable(result['protocol']) != protocols[result['case']['dataset']]:
                    raise ValueError(f'{case}: repeated rows or another search')
                results[case] = rows
    out = dict(schema=SCHEMA, plan=PLAN, **judge(results))
    if any(not np.allclose(np.array(r['initial_delta']).reshape(4, 4), rosters[case][name]['initial_pose'], rtol=0, atol=1e-3) for case, rows in results.items() for name, r in rows.items()):
        raise ValueError('A search did not begin at its start')
    seconds = [sum(r['stage_times'].values()) for rows in results.values() for r in rows.values() if r['status'] == 'complete']
    out.update(failed_starts=sum(r['status'] != 'complete' for rows in results.values() for r in rows.values()), search_s=median(seconds),
               outside_grid=dict(femur=outside_grid(rosters, lambda c: c.startswith('femur') and not c.startswith('_'.join(exp72.BORDERLINE))), pelvis=outside_grid(rosters, lambda c: c.startswith('deepfluoro'))),
               rows={case: {name: dict(start_mm=r['init_mtre_mm'], turn_deg=turn(rosters[case][name]), final_mm=r['final_mtre_mm'], loss=r.get('final_edge_loss')) for name, r in rows.items()}
                     for case, rows in sorted(results.items())})
    exp72.write(args.out, out)
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)
    commands = dict(run=run, starts=starts, search=search)
    for name in commands:
        c = sub.add_parser(name)
        for option in ('data-root', 'output'):
            c.add_argument(f'--{option}', type=Path, required=True)
        for option in ('shared', 'private', 'roster', 'cache-root'):
            c.add_argument(f'--{option}', type=Path)
        c.add_argument('--case-id', required=True)
        c.add_argument('--study')
        c.add_argument('--smoke', action='store_true')
        c.add_argument('--gpu-index', type=int)
    for name, option in (('pairs', '--camera-root'), ('aggregate', '--results')):
        c = sub.add_parser(name)
        c.add_argument(option, type=Path, required=True)
        c.add_argument('--out', type=Path, required=True)
    args = p.parse_args(argv)
    if args.command == 'pairs':
        exp72.write(args.out, freeze_pairs(args.camera_root))
    elif args.command == 'aggregate':
        print(json.dumps({k: v for k, v in aggregate(args).items() if k not in ('rows', 'patients')}, indent=1))
    else:
        commands[args.command](args)


if __name__ == '__main__':
    main()
