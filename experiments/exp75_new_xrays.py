"""Experiment 75: does the shorter Fourier search hold on new pelvis X-rays? (docs/plans/2026-12-27-exp75-short-search-new-xrays.md)

One network per patient is trained as in exp72. exp74's `full` and `slim` searches then run from its predictions on X-rays that no
experiment has registered, and from those of XVR's public network.

  pairs      freeze the pairs from the list of unused X-rays and the camera data
  run        one task of the job: the network of a patient, or one pair with every search in its own process
  aggregate  the plan's rule
"""
import argparse
from collections import Counter
from functools import lru_cache
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
from statistics import median
import time
import zipfile

from experiments import exp67_capture_studies as exp67, exp72_learning_ideas as exp72, exp73_short_training as exp73, exp74_short_search as exp74

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = 'DFVR-EXP75-NEW-XRAYS-1'
PLAN = 'docs/plans/2026-12-27-exp75-short-search-new-xrays.md'
PAIRS = 'docs/plans/2026-12-27-exp75-pairs.json'
MODULE = 'experiments.exp75_new_xrays'
DATASET, APART = 'deepfluoro', 'subject03'  # its new X-rays all look from one direction: reported apart
PER_PATIENT, PER_APART, USES = 35, 5, 4
GROUPS = (143, 5)  # pairs of the main group and of subject03
SEED, UPDATES = 20261227, 500
STARTS, SIZES = ('trained', 'public'), ('full', 'slim')
NANODRR = 'spatial-SDS-SH80'  # exp66's control: NanoDRR in place of the Fourier renderer
RUNS = {'full': (exp67.HYBRID, 'full'), 'slim': (exp67.HYBRID, 'slim'), 'nanodrr-full': (NANODRR, 'full'), 'nanodrr-slim': (NANODRR, 'slim')}
# The plan's rule.
FARTHER_MM, LOST, ENOUGH, TIME = 0.5, 2, 124, 0.5
ANGLE_BINS = (0, 20, 25, 30, math.inf)


# ------------------------------------------------------------------------------------------ pairs

def spaced(views, count):
    return [views[round(i * (len(views) - 1) / (count - 1))] for i in range(count)]


def second_views(chosen, axes):
    """For each chosen X-ray in order the one whose direction is nearest to two thirds of the largest separation among them, each at most ``USES`` times."""
    target = max(exp67.separation(axes[a], axes[b]) for a, b in itertools.combinations(chosen, 2)) * (2 / 3)
    uses, out = Counter(), []
    for first in chosen:
        angles = {v: exp67.separation(axes[first], axes[v]) for v in chosen if v != first and uses[v] < USES}
        second = min(angles, key=lambda v: (round(abs(angles[v] - target), 10), v))
        uses[second] += 1
        out.append((first, second, angles[second], f'nearest_two_thirds_of_chosen_maximum_at_most_{USES}_uses'))
    return out


def freeze_pairs(camera_root, unused):
    """``unused``: {subject: X-rays that no experiment has registered or predicted}. Only names and camera data decide."""
    from experiments.coverage import case_seed, load_camera
    cases, nanodrr = [], []
    for subject, views in sorted(unused.items()):
        excluded = exp72.excluded_views(DATASET, subject)
        if excluded & set(views):
            raise ValueError(f'{subject}: a flagged X-ray is listed as unused')
        axes = {p.stem: load_camera(p)['axis'] for p in sorted((camera_root / DATASET / subject / 'xrays').glob('*.pt'))}
        if subject == APART:
            chosen = [(v, *exp67.partner(v, axes, DATASET, excluded)) for v in spaced(views, PER_APART)]
        else:
            chosen = second_views(spaced(views, min(PER_PATIENT, len(views))), axes)
        mine = [dict(id=f'{DATASET}_{subject}_{first}-{second}', dataset=DATASET, subject=subject, views=[first, second], angle_deg=angle, rule=rule,
                     seed=case_seed(DATASET, subject, [first, second])) for first, second, angle, rule in chosen]
        cases += mine
        if subject != APART:
            nanodrr += [mine[0]['id'], mine[len(mine) // 2]['id']]
    return dict(schema='DFVR-EXP75-PAIRS-1', unused=unused, nanodrr=nanodrr, cases=cases)


@lru_cache(maxsize=1)
def frozen():
    return exp72.read_json(ROOT / PAIRS)


def planned():
    return {c['id']: c for c in frozen()['cases']}


def start_names(case_id):
    """Both starts in the order of the processes of this pair. The second one is timed."""
    return STARTS if list(planned()).index(case_id) // 2 % 2 == 0 else STARTS[::-1]


def run_names(case_id, everything=False):
    """The searches of a pair in order. With ``start_names`` every combination of orders occurs equally often."""
    sizes = SIZES if list(planned()).index(case_id) % 2 == 0 else SIZES[::-1]
    return [*sizes, *(f'nanodrr-{s}' for s in sizes if everything or case_id in frozen()['nanodrr'])]


# ------------------------------------------------------------------------------------------ networks and starts

class NewXrays(exp72.Patient):
    """exp72's patient with the first X-ray of every frozen pair instead of the X-rays of earlier experiments."""

    def checked_views(self, data_root):
        from experiments import learning_protocol
        views = [c['views'][0] for c in planned().values() if c['subject'] == self.subject]
        learning_protocol.verify_development_inputs(data_root, self.dataset, self.subject, views)
        learning_protocol.verify_warp(self.folder / 'warp.txt', self.dataset, self.subject)
        return views


def network(args):
    """The predictions of the public network and of the one trained on this patient's CT. No X-ray takes part in the training."""
    import torch
    from experiments.native_density_cache import density_patch
    patient, found, record = NewXrays(args), {}, {}
    with density_patch(patient.module, patient.density):
        for name, updates in (('public', 0), ('trained', UPDATES)):
            exp72.seed_all(SEED)
            trainer, begun = patient.trainer(updates), time.perf_counter()
            losses = [float(trainer.step(step, None)[0]['dgeo']) for step in range(updates)]
            if not all(map(math.isfinite, losses)):
                raise ValueError(f'{args.case_id}: nonfinite training')
            record[name] = dict(updates=updates, training_s=time.perf_counter() - begun, last_dgeo_mm=median(losses[-20:]) if losses else None)
            found[name] = patient.predict(trainer, patient.views)
            print('NETWORK', args.case_id, name, record[name], 'median start error', round(median(v['mtre_mm'] for v in found[name].values()), 1), flush=True)
            del trainer
            torch.cuda.empty_cache()
    exp73.add_updates(patient, found)
    exp72.write(args.output / 'roster.json', roster([c for c in planned().values() if c['subject'] == patient.subject], found))
    exp72.write(args.output / 'network.json', dict(schema=SCHEMA, patient=args.case_id, seed=SEED, **record))


def roster(cases, found):
    """The list of pairs and starts that exp66's worker reads, every pair with its own order of the starts."""
    return dict(schema='DFVR-EXP75-ROSTER-1', cases=[exp73.roster([c], found, start_names(c['id']))['cases'][0] for c in cases])


# ------------------------------------------------------------------------------------------ search and one task of the job

def search(args):
    from experiments import exp66_bone_pipeline as exp66
    protocol, (arm, size) = exp66.exp54_protocol, RUNS[args.run]
    os.environ.update(DFVR_EXP67='views', DFVR_EXP67_ROSTER=str(args.roster.resolve()))
    exp66.exp54_protocol = lambda: exp74.sized(protocol(), size, start_names(args.case_id))
    exp66.worker(argparse.Namespace(case_id=args.case_id, arm=arm, data_root=args.data_root, output=args.output, smoke=False))


def run(args):
    """The network of a patient or one pair. The small run before the full one is not shortened, and its pair also runs with NanoDRR.
    A pair of which a process stops with an error runs once more as a whole."""
    folder, home = args.output / args.study / args.case_id, args.data_root.parent
    folder.mkdir(parents=True, exist_ok=False)
    whole, case = argparse.Namespace(**{**vars(args), 'smoke': False}), ('--case-id', args.case_id)
    if args.study == 'network':
        if args.smoke:
            exp72.fetch_shared(home / 'exp75-shared')
        private = home / 'exp75-private' / f"{'smoke' if args.smoke else 'full'}-{args.case_id}"
        attempts = [dict(network=exp72.child(whole, 'network', folder / 'network', *case, '--shared', home / 'exp75-shared', '--private', private, module=MODULE))]
    else:
        starts = args.output / 'network' / f"{DATASET}-{planned()[args.case_id]['subject']}" / 'network' / 'roster.json'

        def searches(into):
            return {r: exp72.child(whole, 'search', into / r, *case, '--run', r, '--roster', starts, module=MODULE) for r in run_names(args.case_id, args.smoke)}
        attempts = [searches(folder)]
        if any(attempts[0].values()):
            attempts.append(searches(folder / 'again'))
    exp72.write(folder / 'complete.json', dict(schema=SCHEMA, study=args.study, case_id=args.case_id, smoke=args.smoke, attempts=attempts))
    print('EXP75_TASK', args.study, args.case_id, attempts if any(attempts[0].values()) else 'ok', flush=True)
    if any(attempts[-1].values()):
        raise SystemExit(f'{args.case_id}: a step failed; logs retained')


# ------------------------------------------------------------------------------------------ analysis

def is_lost(full, slim):
    """The plan's definition: `full` solves the pair, and `slim` does not or ends more than 0.5 mm further off."""
    return exp72.ok(full) and (not exp72.ok(slim) or slim['final_mtre_mm'] - full['final_mtre_mm'] > FARTHER_MM)


def limit(lost, n, level=0.05):
    """Exact one-sided 95% upper limit of a share, by bisection."""
    low, high = 0.0, 1.0
    for _ in range(60):
        p = (low + high) / 2
        if sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(lost + 1)) > level:
            low = p
        else:
            high = p
    return high


def middle(values):
    return median(values) if values else None


def judge(results):
    """``results``: {pair: {search: dict(rows={start: row}, cold_s=seconds)}}, every planned search and start exactly once."""
    cases = planned()
    if set(results) != set(cases) or any(set(results[i]) != set(run_names(i)) or any(set(found['rows']) != set(STARTS) for found in results[i].values()) for i in cases):
        raise ValueError('Results differ from the planned pairs, searches and starts; a lost pair must be repeated or explained first')
    main = [i for i, c in cases.items() if c['subject'] != APART]
    patients = sorted({cases[i]['subject'] for i in main})
    if (len(main), len(cases) - len(main)) != GROUPS:
        raise ValueError('The limits of the rule belong to another number of pairs')

    def row(i, search, name):
        return results[i][search]['rows'][name]

    def times(searches, ids, names=STARTS):
        """Seconds of the second start of each process, for the pairs in which all of ``searches`` completed it. The first start includes compilation."""
        found = [[exp74.seconds(row(i, s, second)) for s in searches] for i in ids if (second := start_names(i)[1]) in names]
        return {s: [f[k] for f in found if None not in f] for k, s in enumerate(searches)}

    def tally(ids, name):
        full, slim = ([row(i, s, name) for i in ids] for s in SIZES)
        return dict(n=len(ids), full=sum(map(exp72.ok, full)), slim=sum(map(exp72.ok, slim)), lost=sum(map(is_lost, full, slim)),
                    only_slim=sum(exp72.ok(s) and not exp72.ok(f) for f, s in zip(full, slim, strict=True)))

    def binned(name, value, bins):
        groups = {f'{a}-{b}': [i for i in main if a <= value(i) < b] for a, b in itertools.pairwise(bins)}
        return {k: tally(ids, name) for k, ids in groups.items() if ids}

    def ends_differ(i, name):
        full, slim = (row(i, s, name)['final_mtre_mm'] for s in SIZES)
        return full != slim if None in (full, slim) else abs(full - slim) > FARTHER_MM

    def verdict(name):
        counts, timed = tally(main, name), times(SIZES, main, (name,))
        seconds = {s: middle(t) for s, t in timed.items()}
        conditions = dict(few_lost=counts['lost'] <= LOST, full_solves=counts['full'] >= ENOUGH, half_the_time=bool(timed['full']) and seconds['slim'] <= TIME * seconds['full'])
        by_patient = {p: tally([i for i in main if cases[i]['subject'] == p], name) for p in patients}
        draws = [[by_patient[p] for p in drawn] for drawn in itertools.product(patients, repeat=len(patients))]
        shares = sorted(sum(c['lost'] for c in d) / max(sum(c['full'] for c in d), 1) for d in draws)
        return dict(passed=all(conditions.values()), conditions=conditions, main=counts, lost_share_limit=limit(counts['lost'], max(counts['full'], 1)), seconds=seconds,
                    timed_pairs=len(timed['full']), patients_resampled=dict(draws=len(draws), share=shares[math.ceil(0.95 * len(shares)) - 1]),
                    apart=tally([i for i in cases if i not in main], name), patients=by_patient, by_start_mm=binned(name, lambda i: row(i, 'full', name)['init_mtre_mm'], exp67.INIT_BINS_MM),
                    by_angle_deg=binned(name, lambda i: cases[i]['angle_deg'], ANGLE_BINS), lost_pairs=sorted(i for i in main if is_lost(row(i, 'full', name), row(i, 'slim', name))),
                    ends_differ={i: [row(i, s, name)['final_mtre_mm'] for s in SIZES] for i in cases if ends_differ(i, name)})
    return dict(starts={n: verdict(n) for n in STARTS}, cold_seconds={s: cold_seconds(results, s, main) for s in SIZES}, nanodrr=compare_renderers(results, row, times))


def cold_seconds(results, search, ids):
    return middle([c for i in ids if (c := results[i][search]['cold_s']) is not None])


def compare_renderers(results, row, times):
    """Both renderers with both sizes on the pairs that ran with NanoDRR too. ``times_faster``: median over the pairs of NanoDRR's time divided by the Fourier renderer's."""
    ids, seconds, faster = frozen()['nanodrr'], {}, {}
    for size in SIZES:
        timed = times((size, f'nanodrr-{size}'), ids)
        seconds.update({r: middle(t) for r, t in timed.items()})
        faster[size] = middle([nano / fourier for fourier, nano in zip(*timed.values(), strict=True)])

    def steps(search):
        found = [r['stage_times'] for i in ids if (r := row(i, search, start_names(i)[1]))['status'] == 'complete']
        return {k: median(t[k] for t in found) for k in (found[0] if found else ())}
    return dict(n=len(ids), solved={r: {n: sum(exp72.ok(row(i, r, n)) for i in ids) for n in STARTS} for r in RUNS}, seconds=seconds, steps={r: steps(r) for r in RUNS},
                times_faster=faster, cold_seconds={r: cold_seconds(results, r, ids) for r in RUNS})


@lru_cache(maxsize=None)
def expected_protocol(search, names):
    """What the worker must record for one process, apart from the digest of the patient's list of starts."""
    from experiments import exp66_bone_pipeline as exp66
    with exp67.use_study('views'):
        return exp73.comparable(exp74.sized(exp66.exp54_protocol(), RUNS[search][1], names))


def checked(result, case, search, digest):
    """The rows of one process and the time of a cold registration, if it was the planned process. ``case`` includes the starts of this run."""
    import numpy as np
    where, names = f"{case['id']} {search}", start_names(case['id'])
    if result['case'] != {k: v for k, v in case.items() if k != 'starts'} or result['arm'] != RUNS[search][0] or result['smoke']:
        raise ValueError(f'{where}: another case or renderer')
    if exp73.comparable(result['protocol']) != expected_protocol(search, names) or result['protocol']['exp67']['roster_sha256'] != digest:
        raise ValueError(f'{where}: another search or list of starts')
    if [r['tier'] for r in result['rows']] != list(names):
        raise ValueError(f'{where}: other starts or another order')
    if any(not np.allclose(np.array(r['initial_delta']).reshape(4, 4), case['starts'][r['tier']]['initial_pose'], rtol=0, atol=1e-3) for r in result['rows']):
        raise ValueError(f'{where}: a search did not begin at its start')
    return dict(rows={r['tier']: r for r in result['rows']}, cold_s=result['pipeline_s'] - (exp74.seconds(result['rows'][1]) or 0.0))


def aggregate(args):
    cases, results, sources, gpus, digests, repeated, stopped = {}, {}, set(), {}, {}, [], {}
    with zipfile.ZipFile(args.results) as z:
        names = [n for n in z.namelist() if n.startswith('full/')]
        for name in (n for n in names if n.endswith('/network/roster.json')):
            text = z.read(name)
            for case in json.loads(text)['cases']:
                cases[case['id']], digests[case['id']] = case, hashlib.sha256(text.replace(b'\r\n', b'\n')).hexdigest()
        if {i: {k: v for k, v in c.items() if k != 'starts'} for i, c in cases.items()} != planned():
            raise ValueError('The networks ran for other pairs than the frozen ones')
        for name in (n for n in names if n.endswith('/complete.json')):
            record = json.loads(z.read(name))
            case = cases.get(record['case_id'])
            if case is None:  # the task of a network
                continue
            i, attempts = case['id'], record['attempts']
            if i in results:
                raise ValueError(f'{i}: two results')
            results[i], folder = {}, name.removesuffix('complete.json')
            if len(attempts) > 1:  # a process stopped with an error: only the second attempt counts
                folder += 'again/'
                repeated.append(i)
            for search, code in attempts[-1].items():
                if code:  # stopped again: its starts are unsolved
                    stopped.setdefault(i, []).append(search)
                    results[i][search] = dict(rows={n: dict(init_mtre_mm=case['starts'][n]['init_mtre_mm'], status='stopped', final_mtre_mm=None) for n in start_names(i)}, cold_s=None)
                    continue
                result = json.loads(z.read(f'{folder}{search}/result.json'))
                results[i][search] = checked(result, case, search, digests[i])
                sources.add(result['source_archive_sha256'])
                gpus.setdefault(i, set()).add(result['gpu_uuid'])
    if sources != {args.source_sha256}:
        raise ValueError('The results do not come from the source archive of the receipt')
    if any(len(g) != 1 for g in gpus.values()):
        raise ValueError('The searches of one pair ran on different GPUs')
    rows = [r for found in results.values() for f in found.values() for r in f['rows'].values()]
    out = dict(schema=SCHEMA, plan=PLAN, **judge(results), gpus=len(set().union(*gpus.values())), source_archive_sha256=args.source_sha256, failed_starts=sum(r['status'] != 'complete' for r in rows), repeated=repeated, stopped=stopped,
               rows={i: {s: {n: dict(start_mm=r['init_mtre_mm'], turn_deg=exp74.turn(cases[i]['starts'][n]), final_mm=r['final_mtre_mm'], s=exp74.seconds(r)) for n, r in results[i][s]['rows'].items()}
                         for s in results[i]} for i in planned()})
    exp72.write(args.out, out)
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)
    commands = dict(run=run, network=network, search=search)
    for name in commands:
        c = sub.add_parser(name)
        for option in ('data-root', 'output'):
            c.add_argument(f'--{option}', type=Path, required=True)
        for option in ('shared', 'private', 'roster', 'cache-root'):
            c.add_argument(f'--{option}', type=Path)
        c.add_argument('--case-id', required=True)
        c.add_argument('--run', choices=tuple(RUNS))
        c.add_argument('--study', choices=('network', 'pair'))
        c.add_argument('--smoke', action='store_true')
        c.add_argument('--gpu-index', type=int)
    c = sub.add_parser('pairs')
    c.add_argument('--camera-root', type=Path, required=True)
    c.add_argument('--unused', type=Path, required=True)
    c.add_argument('--out', type=Path, required=True)
    c = sub.add_parser('aggregate')
    c.add_argument('--results', type=Path, required=True)
    c.add_argument('--source-sha256', required=True, help='archive_sha256 of the source receipt')
    c.add_argument('--out', type=Path, required=True)
    args = p.parse_args(argv)
    if args.command == 'pairs':
        made = freeze_pairs(args.camera_root, exp72.read_json(args.unused))
        with args.out.open('x', encoding='utf-8', newline='\n') as f:  # one pair per line
            head = {k: v for k, v in made.items() if k != 'cases'}
            f.write(json.dumps(head)[:-1] + ', "cases": [\n' + ',\n'.join(map(json.dumps, made['cases'])) + '\n]}\n')
    elif args.command == 'aggregate':
        print(json.dumps({k: v for k, v in aggregate(args).items() if k != 'rows'}, indent=1))
    else:
        commands[args.command](args)


if __name__ == '__main__':
    main()
