"""Experiment 74, step 1: does the network taught by the search make a shorter search enough? (docs/plans/2026-12-26-exp74-search-teaches-network.md)

Three sizes of the Fourier-first search run from the poses that exp72's networks predicted. Nothing is trained.

  starts     freeze the pairs and their starts from exp72's archive and the camera data
  run        one pair: its three searches, each in its own process
  aggregate  the plan's four conditions and its second result
"""
import argparse
import json
import os
from pathlib import Path
from statistics import median
import zipfile

from experiments import exp67_capture_studies as exp67, exp72_learning_ideas as exp72

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = 'DFVR-EXP74-SHORT-SEARCH-1'
PLAN = 'docs/plans/2026-12-26-exp74-search-teaches-network.md'
STARTS = 'docs/plans/2026-12-26-exp74-starts.json'
NETWORKS = 'outputs/refinement-budget-20261205/learning-ideas/colab/starts-results.zip'
MODULE = 'experiments.exp74_short_search'
ARMS = {'taught': 'adapted', 'control': 'control'}  # name of a start: exp72's name of its network
TURNS = {'full': None, 'slim': 15.0, 'quick': 5.0}  # degrees tried about each axis; None: the archived search unchanged
SHORT = dict(candidates=8, screen_pool=2, polish=dict(name='K2-SH80', survivors=2, schedule=[(2, 40), (1, 40)], note='the best candidate gets 80 updates, as in K8-SH80'))
# The plan's conditions.
ENOUGH, GAIN, TIME, NEARLY = 49, 5, 0.5, 2
GROUPS = dict(main=54, pelvis=36, femur=18, borderline=5)


# ------------------------------------------------------------------------------------------ pairs and starts

def freeze_starts(archive, camera_root):
    """exp67's pairs of the X-rays that did not teach, with the predictions of both networks and the poses of the X-rays that did."""
    import numpy as np
    import torch
    cases = []
    with zipfile.ZipFile(archive) as z:
        networks = {p: json.loads(z.read(f"full/patient/{'-'.join(p)}/adapt/adapt.json")) for p in exp72.PATIENTS}
    for case in exp72.read_json(ROOT / exp67.ROSTER)['cases']:
        found, view = networks[case['dataset'], case['subject']], case['views'][0]
        if view in found['labels']:
            continue
        folder = camera_root / case['dataset'] / case['subject']
        reference = torch.load(folder / 'xrays' / f'{view}.pt', weights_only=True, map_location='cpu')['pose'].double().numpy().reshape(4, 4)
        fiducials = torch.load(folder / 'fiducials.pt', weights_only=True, map_location='cpu').double().numpy().reshape(-1, 3)

        def start(pose, archived=None, view=view, reference=reference, fiducials=fiducials):
            error = exp72.mtre(pose, reference, fiducials)
            if archived is not None and abs(error - archived) > 0.02:  # the worker's own limit
                raise ValueError(f'{view}: the archived prediction measures {error:.3f} mm here, {archived:.3f} mm in exp72')
            return dict(view=view, initial_pose=pose, init_mtre_mm=error, reference_update=exp67.reference_update(reference @ np.linalg.inv(np.array(pose, float))))
        order = list(ARMS) if len(cases) % 2 == 0 else list(ARMS)[::-1]  # the second one of a process is timed
        predicted = {n: found['arms'][ARMS[n]]['views'][view] for n in order}
        starts = {n: start(p['pose'], p['mtre_mm']) for n, p in predicted.items()}
        starts.update({f'registered-{v}': start(s['pose']) for v, s in sorted(found['labels'].items())})
        cases.append(dict({k: v for k, v in case.items() if k != 'starts'}, starts=starts))
    return dict(schema='DFVR-EXP74-STARTS-1', cases=cases)


def planned():
    return {c['id']: c for c in exp72.read_json(ROOT / STARTS)['cases']}


def start_names(case, search):
    """The starts of one process, in order: both networks, and with `slim` every registered X-ray after them."""
    return [n for n in case['starts'] if search == 'slim' or n in ARMS]


# ------------------------------------------------------------------------------------------ search and one task of the kernel

def sized(P, search, names):
    """exp66's running protocol with one start per name and one of the three sizes."""
    if TURNS[search] is not None:
        P = dict(P, **SHORT, sds=dict(P['sds'], rotation_deg=TURNS[search]))
    return exp72.customise(P, tiers=names, label=f'exp74 {search}')


def search(args):
    from experiments import exp66_bone_pipeline as exp66
    protocol, names = exp66.exp54_protocol, start_names(planned()[args.case_id], args.search)
    os.environ.update(DFVR_EXP67='views', DFVR_EXP67_ROSTER=STARTS)
    exp66.exp54_protocol = lambda: sized(protocol(), args.search, names)
    exp66.worker(argparse.Namespace(case_id=args.case_id, arm=exp67.HYBRID, data_root=args.data_root, output=args.output, smoke=False))


def run(args):
    """One pair. The small run before the full one is this, unshortened, on two pairs. Each search is first, second and third equally often."""
    folder = args.output / args.study / args.case_id
    folder.mkdir(parents=True, exist_ok=False)
    whole, k = argparse.Namespace(**{**vars(args), 'smoke': False}), list(planned()).index(args.case_id) % len(TURNS)
    codes = {s: exp72.child(whole, 'search', folder / s, '--case-id', args.case_id, '--search', s, module=MODULE) for s in (*list(TURNS)[k:], *list(TURNS)[:k])}
    exp72.write(folder / 'complete.json', dict(schema=SCHEMA, pair=args.case_id, smoke=args.smoke, codes=codes))
    print('EXP74_TASK', args.case_id, {k: v for k, v in codes.items() if v} or 'ok', flush=True)
    if any(codes.values()):
        raise SystemExit(f'{args.case_id}: a search failed; logs retained')


# ------------------------------------------------------------------------------------------ analysis

def seconds(row):
    return sum(row['stage_times'].values()) if row['status'] == 'complete' else None


def registered_row(rows):
    """The result that counts without a network: the lowest image loss. The reference pose has no part in it."""
    complete = [r for name, r in rows.items() if name not in ARMS and r['status'] == 'complete']
    return min(complete, key=lambda r: r['final_edge_loss']) if complete else None


def judge(results):
    """``results``: {pair: {search: {start: row}}}, every planned start exactly once."""
    cases = planned()
    if set(results) != set(cases) or any(set(results[i]) != set(TURNS) or any(set(results[i][s]) != set(start_names(c, s)) for s in TURNS) for i, c in cases.items()):
        raise ValueError('Results differ from the planned pairs and starts; a lost pair must be repeated or explained first')
    solved = {i: {**{f'{n}-{s}': exp72.ok(rows[s][n]) for n in ARMS for s in TURNS}, 'registered-slim': exp72.ok(registered_row(rows['slim'])),
                  'registered-any': any(exp72.ok(r) for n, r in rows['slim'].items() if n not in ARMS)} for i, rows in results.items()}
    patient = {i: (c['dataset'], c['subject']) for i, c in cases.items()}

    def count(wanted):
        ids = [i for i in cases if wanted(patient[i])]
        return dict(n=len(ids), **{k: sum(solved[i][k] for i in ids) for k in solved[ids[0]]})
    groups = dict(main=count(lambda p: p != exp72.BORDERLINE), pelvis=count(lambda p: p[0] == 'deepfluoro'),
                  femur=count(lambda p: p[0] == 'femur' and p != exp72.BORDERLINE), borderline=count(lambda p: p == exp72.BORDERLINE))
    if {k: g['n'] for k, g in groups.items()} != GROUPS:
        raise ValueError('The pairs differ from the plan')
    main, m = [i for i in cases if patient[i] != exp72.BORDERLINE], groups['main']

    def times(s, ids=main):  # the second start of each process: the first one includes compilation. A failed search leaves no time
        return [t for i in ids if (t := seconds(results[i][s][start_names(cases[i], s)[1]])) is not None]
    registered = [[seconds(r) for n, r in results[i]['slim'].items() if n not in ARMS] for i in main]
    registered, time = [sum(t) for t in registered if None not in t], {s: median(times(s)) for s in TURNS}
    conditions = dict(enough=m['taught-quick'] >= ENOUGH, over_control_quick=m['taught-quick'] - m['control-quick'] >= GAIN,
                      over_control_slim=m['taught-quick'] - m['control-slim'] >= GAIN, half_the_time=time['quick'] <= TIME * time['full'])
    return dict(step2=all(conditions.values()), conditions=conditions, no_network_is_as_good=m['registered-slim'] >= m['taught-quick'],
                shorter_without_teaching=[s for s in ('slim', 'quick') if m[f'control-{s}'] >= m['control-full'] - NEARLY and time[s] <= TIME * time['full']],
                seconds=time, registered_seconds=median(registered) if registered else None, timed_pairs={**{s: len(times(s)) for s in TURNS}, 'registered': len(registered)},
                seconds_by_region={d: {s: median(times(s, [i for i in main if patient[i][0] == d])) for s in TURNS} for d in ('deepfluoro', 'femur')},
                **groups, patients={'/'.join(p): count(lambda q, p=p: q == p) for p in exp72.PATIENTS})


def expected_protocol(case, search):
    """What the worker must record for one process."""
    from experiments import exp66_bone_pipeline as exp66
    with exp67.use_study('views'), exp67.use_roster(STARTS):
        return json.loads(json.dumps(sized(exp66.exp54_protocol(), search, start_names(case, search))))


def turn(start):
    """The largest rotation about one axis (degrees) from a start to the reference, as the search grid counts it."""
    return max(map(abs, start['reference_update'][:3]))


def checked(result, case, search):
    """The rows of one process, if it was the planned one."""
    import numpy as np
    where = f"{case['id']} {search}"
    if result['case'] != {k: v for k, v in case.items() if k != 'starts'} or result['arm'] != exp67.HYBRID or result['smoke'] or result['protocol'] != expected_protocol(case, search):
        raise ValueError(f'{where}: another case or search')
    if [r['tier'] for r in result['rows']] != start_names(case, search):
        raise ValueError(f'{where}: other starts or another order')
    if any(not np.allclose(np.array(r['initial_delta']).reshape(4, 4), case['starts'][r['tier']]['initial_pose'], rtol=0, atol=1e-3) for r in result['rows']):
        raise ValueError(f'{where}: a search did not begin at its start')
    return {r['tier']: r for r in result['rows']}


def aggregate(args):
    cases, results, sources, gpus = planned(), {}, set(), set()
    with zipfile.ZipFile(args.results) as z:
        for name in z.namelist():
            if name.startswith('full/') and name.endswith('/result.json'):
                result, (case, size) = json.loads(z.read(name)), name.split('/')[-3:-1]
                if size in results.setdefault(case, {}):
                    raise ValueError(f'{case} {size}: two results')
                results[case][size] = checked(result, cases[case], size)
                sources.add(result['source_archive_sha256'])
                gpus.add(result['gpu_uuid'])
    if sources != {args.source_sha256}:
        raise ValueError('The results do not come from the source archive of the receipt')
    rows = [r for searches in results.values() for found in searches.values() for r in found.values()]
    out = dict(schema=SCHEMA, plan=PLAN, **judge(results), gpus=len(gpus), source_archive_sha256=args.source_sha256, failed_starts=sum(r['status'] != 'complete' for r in rows),
               rows={i: {s: {n: dict(start_mm=r['init_mtre_mm'], turn_deg=turn(cases[i]['starts'][n]), final_mm=r['final_mtre_mm'], loss=r.get('final_edge_loss'), s=seconds(r))
                             for n, r in found.items()} for s, found in results[i].items()} for i in cases})
    exp72.write(args.out, out)
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)
    commands = dict(run=run, search=search)
    for name in commands:
        c = sub.add_parser(name)
        for option in ('data-root', 'output'):
            c.add_argument(f'--{option}', type=Path, required=True)
        c.add_argument('--case-id', required=True)
        if name == 'search':
            c.add_argument('--search', choices=tuple(TURNS), required=True)
        else:
            c.add_argument('--cache-root', type=Path, required=True)
            c.add_argument('--gpu-index', type=int, required=True)
            c.add_argument('--study', required=True)
            c.add_argument('--smoke', action='store_true')
    c = sub.add_parser('starts')
    c.add_argument('--camera-root', type=Path, required=True)
    c.add_argument('--out', type=Path, required=True)
    c = sub.add_parser('aggregate')
    c.add_argument('--results', type=Path, required=True)
    c.add_argument('--source-sha256', required=True, help='archive_sha256 of the source receipt')
    c.add_argument('--out', type=Path, required=True)
    args = p.parse_args(argv)
    if args.command == 'starts':
        frozen = freeze_starts(ROOT / NETWORKS, args.camera_root)
        with args.out.open('x', encoding='utf-8', newline='\n') as f:  # one pair per line
            f.write(f'{{"schema": {json.dumps(frozen["schema"])}, "cases": [\n' + ',\n'.join(map(json.dumps, frozen['cases'])) + '\n]}\n')
    elif args.command == 'aggregate':
        print(json.dumps({k: v for k, v in aggregate(args).items() if k not in ('rows', 'patients')}, indent=1))
    else:
        commands[args.command](args)


if __name__ == '__main__':
    main()
