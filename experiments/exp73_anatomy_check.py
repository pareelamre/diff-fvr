"""Experiment 73, check across anatomies: does the same short training start the wide Fourier-first search on femur and vessels?
(docs/plans/2026-12-26-exp73-across-anatomies.md)

One network per patient, 100 updates, then the two-view search from its prediction. Vessels also get three fixed starts without a network;
the femur's are in step 1's archive.

  run        one patient: training and starts, then every pair in its own process
  aggregate  the plan's rule
"""
import argparse
import json
import math
import os
from pathlib import Path
from statistics import median
import time
import zipfile

from experiments import exp67_capture_studies as exp67, exp72_learning_ideas as exp72, exp73_short_training as exp73

SCHEMA = 'DFVR-EXP73-ANATOMIES-1'
PLAN = 'docs/plans/2026-12-26-exp73-across-anatomies.md'
MODULE = 'experiments.exp73_anatomy_check'
VIEWS, SHORT, UPDATES, SEED = ['frontal', 'lateral'], 'short', 100, 20261227
PATIENTS = (('femur', 'subject01'), *(('ljubljana', f'subject{i:02}') for i in range(1, 11)))
FIXED = {'standard-low': -37.5, 'standard-middle': 30.0, 'standard-high': 97.5}  # step 1's femur rule on XVR's vessel range
FEMUR_NEEDED, VESSELS_NEEDED, VESSELS_GAIN = 7, 9, 3  # the plan's rule


def cases(patient=None):
    vessels = [dict(id=f'{d}_{s}', dataset=d, subject=s, views=list(VIEWS)) for d, s in PATIENTS if d == 'ljubljana']
    return [c for c in exp73.pairs(PATIENTS[0]) + vessels if patient in (None, (c['dataset'], c['subject']))]


def start_names(dataset):
    return [SHORT] + (list(FIXED) if dataset == 'ljubljana' else [])


# ------------------------------------------------------------------------------------------ training and starts

class VesselPatient(exp72.Patient):
    """A Ljubljana patient: XVR's vessel settings for the X-rays, and an alignment file that only the catalog pins."""

    def checked_views(self, data_root):
        from experiments.learning_protocol import verify_development_inputs
        from experiments.prepare_coverage import verify_entry
        verify_development_inputs(data_root, self.dataset, self.subject, VIEWS)  # also checks the catalog itself
        catalog = exp72.read_json(exp73.ROOT / 'outputs/coverage-20261130/acquisition-v4/catalog.json')['files']
        verify_entry(next(e for e in catalog if e['path'] == f'{self.dataset}/{self.subject}/warp.txt'), self.folder / 'warp.txt')
        return list(VIEWS)

    def xray(self, view):
        """As exp37 and XVR's vessel script: no crop, background subtracted. The file's camera must be the reference's."""
        import torch
        from xvr.io import read_xray
        path = self.folder / 'xrays' / f'{view}.dcm'
        image, intrinsics, flipped = read_xray(path, crop=0, subtract_background=True, linearize=True)
        camera = torch.load(path.with_suffix('.pt'), weights_only=True, map_location='cpu')['intrinsics']
        if flipped or any(abs(intrinsics[k] - float(camera[k])) > 1e-3 for k in ('sdd', 'delx', 'dely', 'x0', 'y0')):
            raise ValueError(f'{path.name}: mirrored, or another camera than the reference pose has')
        if not float(image.max()) > float(image.min()):
            raise ValueError(f'{path.name}: blank after preprocessing')
        return image, intrinsics


def image_check(patient, trainer, contrast=2.5):
    """PoU-FVR's training images against XVR's own at one batch of random training poses, with exp70's limit."""
    import torch
    from diffdrr.data import transform_hu_to_density
    from experiments.training_inputs import agreement, check_agreement
    volume, _, world2grid, center = trainer.load(None, torch.float32, torch.device('cuda'))
    pose = patient.module.get_random_pose(**trainer.pose_distribution).cuda().compose(center)
    with torch.no_grad():
        theirs, _, kept = type(trainer).render_samples(trainer, transform_hu_to_density(volume, contrast), None, world2grid, pose)
        ours, _, our_kept = patient.inputs(None, pose.matrix, contrast)
    values, visible = agreement(theirs, ours), kept.cpu().tolist()
    check_agreement('pose-fourier', values, visible)
    medians = {f'median_{k}': median(v for v, seen in zip(values[k], visible, strict=True) if seen) for k in ('ncc', 'gradient_ncc')}  # over the poses that were judged
    return dict(medians, poses=len(visible), visible=sum(visible), kept_xvr=float(kept.float().mean()), kept_fourier=float(our_kept.float().mean()))


def train(args):
    """One patient's short training, its predictions and the roster of starts."""
    import torch
    from experiments.native_density_cache import density_patch
    begun, dataset = time.perf_counter(), args.case_id.split('-')[0]
    patient = (VesselPatient if dataset == 'ljubljana' else exp72.Patient)(args)
    mine = cases(tuple(args.case_id.split('-')))
    first = [c['views'][0] for c in mine]
    views = first if dataset == 'femur' else VIEWS
    with density_patch(patient.module, patient.density):
        exp72.seed_all()
        trainer = patient.trainer(0)
        images, public = image_check(patient, trainer), patient.predict(trainer, views)
        for step in range(2):  # first-use compilation happens here, not in the timed run
            trainer.step(step, None)
        del trainer
        torch.cuda.empty_cache()
        exp72.seed_all(SEED)
        trainer = patient.trainer(UPDATES)
        torch.cuda.synchronize()
        start = time.perf_counter()
        logs = [trainer.step(step, None)[0] for step in range(UPDATES)]
        torch.cuda.synchronize()
        seconds = time.perf_counter() - start
        if not all(math.isfinite(log['dgeo']) for log in logs):
            raise ValueError('Nonfinite training')
        short = patient.predict(trainer, views)
    found = {SHORT: {v: short[v] for v in first}, **(exp73.fixed_starts(patient, FIXED, first) if dataset == 'ljubljana' else {})}
    exp73.add_updates(patient, found)
    exp72.write(args.output / 'roster.json', exp73.roster(mine, found, start_names(dataset)))
    exp72.write(args.output / 'training.json', dict(
        schema=SCHEMA, patient=args.case_id, updates=UPDATES, seed=SEED, training_s=seconds, kept=median(log['kept'] for log in logs), last_dgeo_mm=median(log['dgeo'] for log in logs[-20:]),
        image_check=images, predictions=dict(public=public, short=short), gpu=torch.cuda.get_device_name(0), seconds=time.perf_counter() - begun))
    print('TRAINED', args.case_id, round(seconds, 1), {k: round(median(p['mtre_mm'] for p in v.values()), 1) for k, v in (('public', public), ('short', short))}, images, flush=True)


# ------------------------------------------------------------------------------------------ search and one task of the kernel

def worker_of(dataset):
    """The registration worker of an anatomy and the name of the function that gives its protocol."""
    if dataset == 'ljubljana':
        from experiments import vessel_pipeline_run as module
        return module, 'registration_protocol'
    from experiments import exp66_bone_pipeline as module
    return module, 'exp54_protocol'


def search(args):
    dataset, subject = args.case_id.split('_')[:2]
    module, name = worker_of(dataset)
    protocol = getattr(module, name)
    os.environ.update(DFVR_EXP67='views', DFVR_EXP67_ROSTER=str(args.roster.resolve()))
    setattr(module, name, lambda: exp73.widened(protocol(), start_names(dataset)))
    module.worker(argparse.Namespace(case_id=args.case_id, subject=subject, arm=exp67.HYBRID, data_root=args.data_root, output=args.output, smoke=args.smoke))


def run(args):
    """A smoke run is the whole training and one search from the trained start."""
    folder, home = args.output / args.study / args.case_id, args.data_root.parent
    folder.mkdir(parents=True, exist_ok=False)
    shared, private = home / 'exp73-shared', home / 'exp73-private' / f"{'smoke' if args.smoke else 'full'}-{args.case_id}"
    if not (shared / 'foundation.pth').exists():
        exp72.fetch_shared(shared)
    codes = dict(training=exp72.child(args, 'train', folder / 'training', '--case-id', args.case_id, '--shared', shared, '--private', private, module=MODULE))
    if not codes['training']:
        mine = cases(tuple(args.case_id.split('-')))
        for case in mine[:1] if args.smoke else mine:
            codes[case['id']] = exp72.child(args, 'search', folder / 'search' / case['id'], '--case-id', case['id'], '--roster', folder / 'training' / 'roster.json', module=MODULE)
    exp72.write(folder / 'complete.json', dict(schema=SCHEMA, patient=args.case_id, smoke=args.smoke, codes=codes))
    print('EXP73_CHECK', args.case_id, {k: v for k, v in codes.items() if v} or 'ok', flush=True)
    if any(codes.values()):
        raise SystemExit(f'{args.case_id}: a step failed; logs retained')


# ------------------------------------------------------------------------------------------ analysis

def judge(results):
    """``results``: {pair id: {start name: row}}, every planned pair and start exactly once."""
    planned = {c['id']: c for c in cases()}
    if set(results) != set(planned) or any(set(results[i]) != set(start_names(c['dataset'])) for i, c in planned.items()):
        raise ValueError('Results differ from the planned pairs and starts; a lost case must be repeated or explained first')

    def ok(r):
        return r is not None and r['status'] == 'complete' and r['final_mm'] < exp72.SUCCESS_MM

    def chosen(rows):  # the image decides, never the reference
        complete = [rows[n] for n in FIXED if rows[n]['status'] == 'complete']
        return min(complete, key=lambda r: r['loss']) if complete else None
    femur, vessels = ([results[i] for i, c in planned.items() if c['dataset'] == d] for d in ('femur', 'ljubljana'))
    femur = dict(n=len(femur), short=sum(ok(r[SHORT]) for r in femur))
    vessels = dict(n=len(vessels), short=sum(ok(r[SHORT]) for r in vessels), standard=sum(ok(chosen(r)) for r in vessels), any_standard=sum(any(ok(r[n]) for n in FIXED) for r in vessels))
    return dict(femur_open=femur['short'] >= FEMUR_NEEDED, vessels_served=vessels['short'] >= VESSELS_NEEDED,
                vessels_need_training=vessels['short'] - vessels['standard'] >= VESSELS_GAIN, femur=femur, vessels=vessels)


def expected_protocol(dataset):
    """What every worker must record: the archived search of this anatomy with the wide grid."""
    module, name = worker_of(dataset)
    with exp67.use_study('views'):
        return exp73.comparable(exp73.widened(getattr(module, name)(), start_names(dataset)))


def normal(r):
    """The two workers name the start error and the image loss differently."""
    old = 'init_mtre_mm' not in r
    return dict(tier=r['tier'], status=r['status'], start_mm=r['initial_mtre_mm' if old else 'init_mtre_mm'], final_mm=r['final_mtre_mm'], loss=r.get('final_loss' if old else 'final_edge_loss'),
                search_s=sum(r['stage_times'].values()) if r['status'] == 'complete' else None)


def aggregate(args):
    import numpy as np
    results, rosters, training, begun = {}, {}, {}, {}
    protocols = {d: expected_protocol(d) for d in ('femur', 'ljubljana')}
    with zipfile.ZipFile(args.results) as z:
        for name in (n for n in z.namelist() if n.startswith('full/')):
            if name.endswith('/training/roster.json'):
                rosters.update({c['id']: c['starts'] for c in json.loads(z.read(name))['cases']})
            elif name.endswith('/training/training.json'):
                t = json.loads(z.read(name))
                if (t['updates'], t['seed']) != (UPDATES, SEED) or t['patient'] in training:
                    raise ValueError(f'{name}: another or a repeated training')
                training[t['patient']] = dict({k: t[k] for k in ('training_s', 'kept', 'image_check')}, **{f'{k}_mm': median(p['mtre_mm'] for view, p in v.items() if view != VIEWS[1]) for k, v in t['predictions'].items()})  # the views that start a search
            elif name.endswith('/result.json'):
                r = json.loads(z.read(name))
                dataset, case = ('femur', r['case']['id']) if 'case' in r else ('ljubljana', f"ljubljana_{r['subject']}")
                rows = {x['tier']: normal(x) for x in r['rows']}
                if case in results or len(rows) != len(r['rows']) or r['arm'] != exp67.HYBRID or exp73.comparable(r['protocol']) != protocols[dataset]:
                    raise ValueError(f'{case}: repeated rows or another search')
                results[case], begun[case] = rows, {x['tier']: x['initial_delta'] for x in r['rows']}
    out = dict(schema=SCHEMA, plan=PLAN, **judge(results))
    if set(training) != {'-'.join(p) for p in PATIENTS}:
        raise ValueError('A training record is missing')
    if any(not np.allclose(np.array(m).reshape(4, 4), rosters[c][n]['initial_pose'], rtol=0, atol=1e-3) for c, starts in begun.items() for n, m in starts.items()):
        raise ValueError('A search did not begin at its start')
    done = {d: [r['search_s'] for c, rows in results.items() if c.startswith(d) for r in rows.values() if r['status'] == 'complete'] for d in protocols}
    out.update(failed_starts=sum(r['status'] != 'complete' for rows in results.values() for r in rows.values()), search_s={d: median(s) if s else None for d, s in done.items()}, training=training,
               rows={c: {n: dict(r, turn_deg=exp73.turn(rosters[c][n])) for n, r in rows.items()} for c, rows in sorted(results.items())})
    exp72.write(args.out, out)
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)
    commands = dict(run=run, train=train, search=search)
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
    c = sub.add_parser('aggregate')
    c.add_argument('--results', type=Path, required=True)
    c.add_argument('--out', type=Path, required=True)
    args = p.parse_args(argv)
    if args.command == 'aggregate':
        print(json.dumps({k: v for k, v in aggregate(args).items() if k != 'rows'}, indent=1))
    else:
        commands[args.command](args)


if __name__ == '__main__':
    main()
