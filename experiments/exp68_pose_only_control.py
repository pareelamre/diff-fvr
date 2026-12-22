"""Experiment 68: XVR fine-tuning without the image loss on exp64's nine patients.

Plan: docs/plans/2026-12-22-exp68-pose-only-control.md. exp65's native and PoU-FVR networks differ only in the image term
of the loss; this control trains the same recipe on the same samples without that term.

  reference  freeze, from the exp65 archives, the digests a paired run must reproduce (once, before any run)
  train      one pose-only network per patient (exp50 worker, arm ``pose``); fails unless it saw the archived samples
  register   exp64's registration, unchanged, from that network's predictions
  aggregate  the plan's endpoints and reading, against exp65's archived rows
"""
import argparse
import hashlib
import io
import json
import math
from pathlib import Path
import zipfile

from experiments import exp64_nine_patients as exp64
from experiments.aggregate_exp52_53 import median
from experiments.learning_protocol import json_safe, write_new

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = 'DFVR-EXP68-POSE-ONLY-1'
PLAN = 'docs/plans/2026-12-22-exp68-pose-only-control.md'
REFERENCE = 'docs/plans/2026-12-22-exp68-reference.json'
STEPS = 2000
INITIALIZERS = {'pose': 'pose'}  # initializer -> exp50 training arm (fourier_training_speed.POSE_ARM)
SMOKE = (('deepfluoro', 'subject02'), ('femur', 'subject02'))
EXP65 = ROOT / 'outputs/refinement-budget-20261205/nine-patients-2000'
ARCHIVES = {EXP65 / 'kaggle-a/exp65-results.zip': '7d1985d0e48eb7d03b9efc2cb0b2e040651d418a12583fcf07dc472959552cc0',
            EXP65 / 'colab-b/exp65-results.zip': '6d454cb37936d014bb2842f0d8aedec292e3822d7fc61af52c87fb7c50f27e5c'}
SAMPLES = ('pose_contrast_sha256', 'input_sha256', 'validation_sha256', 'volume_sha256', 'initial_model_sha256',
           'initial_optimizer_sha256', 'initial_scheduler_sha256')
MATCHED = (*SAMPLES, 'recipe_sha256', 'software_sha256')
NOT_RECIPE = ('volpath', 'outpath', 'ckptpath', 'warp', 'weight_ncc', 'geodesic_only')  # locations, and the image term itself
CONSISTENT = 8  # of the nine patients on one side of 1: two-sided sign test p = 0.04


# ---------------------------------------------------------------------------------------------------- frozen reference

def patient_folders(paths, stage='full', repeats=None):
    """{patient: folder inside its results archive}. The exp65 archives must be the pinned ones. A patient that occurs twice is
    refused or, with a ``repeats`` list, noted there: the plan counts the first run, so ``paths`` are in the order of the runs."""
    found = {}
    for path in paths:
        raw = path.read_bytes()
        if path in ARCHIVES and hashlib.sha256(raw).hexdigest() != ARCHIVES[path]:
            raise ValueError(f'{path.name}: not the pinned exp65 archive')
        archive = zipfile.ZipFile(io.BytesIO(raw))
        for d, s in exp64.PATIENTS:
            folder = zipfile.Path(archive, f'{stage}/{d}-{s}/')
            if not (folder / 'register' / 'result.json').exists():
                continue
            if (d, s) in found:
                if repeats is None:
                    raise ValueError(f'{d}/{s} occurs in two archives')
                repeats.append(f'{d}/{s} in {path.name}')
                continue
            found[(d, s)] = folder
    return found


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def worker_summary(folder, steps, dataset, subject, arm):
    return read_json(folder / 'training' / f'{steps}-{dataset}-{subject}-{arm}' / 'summary.json')


def fingerprint(summary):
    """What a paired run shares with the archived ones: samples, initial states, recipe without the image term, training software."""
    def digest(value):
        return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()
    identity = {k: v for k, v in summary['upstream_identity'].items() if k != 'export_root'}
    return dict({k: summary[k] for k in SAMPLES}, recipe_sha256=digest({k: v for k, v in summary['config'].items() if k not in NOT_RECIPE}),
                software_sha256=digest(dict(xvr=identity, diffdrr=summary['diffdrr_source'])))


def build_reference(archives):
    reference = dict(schema=SCHEMA, plan=PLAN, archives={p.relative_to(ROOT).as_posix(): sha for p, sha in archives.items()},
                     protocol_sha256={})
    for steps, stage in ((32, 'smoke'), (STEPS, 'full')):
        entries = reference[str(steps)] = {}
        for (d, s), folder in sorted(patient_folders(archives, stage).items()):
            native, fourier = (fingerprint(worker_summary(folder, steps, d, s, arm)) for arm in exp64.INITIALIZERS.values())
            if native != fourier:
                raise ValueError(f'{d}/{s}: the archived arms differ in more than the renderer at {steps} updates')
            entries[f'{d}/{s}'] = native
            if stage == 'full':
                reference['protocol_sha256'][f'{d}/{s}'] = read_json(folder / 'register' / 'result.json')['protocol']['sha256']
    if set(reference[str(STEPS)]) != {f'{d}/{s}' for d, s in exp64.PATIENTS}:
        raise ValueError('The exp65 archives do not hold all nine patients')
    return reference


def load_reference():
    return read_json(ROOT / REFERENCE)


def make_reference(unused_args):
    with (ROOT / REFERENCE).open('x', encoding='utf-8', newline='\n') as handle:
        handle.write(json.dumps(build_reference(ARCHIVES), indent=1, sort_keys=True) + '\n')


def differences(dataset, subject, steps, observed, reference):
    """The digests in which a run's fingerprint differs from the archived runs of its patient and budget."""
    archived = reference.get(str(steps), {}).get(f'{dataset}/{subject}')
    if archived is None:
        raise ValueError(f'{dataset}/{subject}: no archived run with {steps} updates to pair with')
    return [k for k in MATCHED if observed.get(k) != archived[k]]


# ---------------------------------------------------------------------------------------------------- run

def train(args):
    order = tuple(INITIALIZERS.values())
    for earlier in sorted(args.output.parents[1].glob('*/training/samples.json')):  # the launcher goes on to the next patient
        if read_json(earlier)['differs']:
            raise SystemExit(f'{earlier.parents[1].name} was not paired with the archived networks, so no further patient is trained')
    exp64.train(args, order=order)
    observed = fingerprint(read_json(args.output / f'{args.steps}-{args.dataset}-{args.subject}-{order[0]}' / 'summary.json'))
    differs = differences(args.dataset, args.subject, args.steps, observed, load_reference())
    write_new(args.output / 'samples.json', dict(schema=SCHEMA, steps=args.steps, differs=differs, observed=observed))
    if differs:
        raise SystemExit(f'Not paired with the archived networks, which differ in {differs}')


def register(args):
    exp64.register(args, initializers=INITIALIZERS)


# ---------------------------------------------------------------------------------------------------- analysis

def verdict(interval):
    """The plan's criteria for D = success(image-trained) - success(pose-only)."""
    return dict(helped=interval[0] > 0, hurt=interval[1] < 0, matched=interval[1] < exp64.MARGIN)


def reading(primary):
    native, fourier = primary['native'], primary['fourier']
    if native['helped']:
        said = 'image term contributes, Fourier gradients ' + ('provide it' if fourier['helped'] else 'not shown to provide it')
    elif native['matched'] and fourier['matched'] and not fourier['helped']:
        said = 'image term not shown to be needed'
    else:
        said = 'no claim about the image term'
    hurt = [b for b, c in primary.items() if c['hurt']]
    return said + (f"; pose-only did better than {', '.join(hurt)}" if hurt else '')


def compare(index, baseline, arm):
    """``baseline`` (an image-trained network) against the pose-only one on the same views."""
    p = exp64.paired(index, exp64.PATIENTS, [('pose', arm)], [(baseline, arm)])
    return dict(n=p['n'], success_pose=p['success_a'], success_image=p['success_b'], image_only=p['gained'], pose_only=p['lost'],
                difference=(p['success_b'] - p['success_a']) / p['n'], interval_95=p['bootstrap_95'], **verdict(p['bootstrap_95']))


def analyse(rows, networks):
    """``networks``: per patient and initializer, the held-out error before and after training (mm) and the time per update (s)."""
    names = (*exp64.INITIALIZERS, *INITIALIZERS)
    index = exp64.index_rows(rows)
    views = {k[:3] for k in index}
    if {v[:2] for v in views} != set(exp64.PATIENTS) or set(networks) != set(exp64.PATIENTS):
        raise ValueError('Rows do not cover exactly the nine rostered patients')
    if set(index) != {(*v, i, a) for v in views for i in names for a in exp64.ARMS}:
        raise ValueError('Not every view has all three networks and both registration arms')
    native_refinement, fourier_search = exp64.ARMS
    primary = {b: compare(index, b, native_refinement) for b in exp64.INITIALIZERS}
    held_out, acquired = {}, {}
    for b in exp64.INITIALIZERS:
        ratios = [networks[p]['pose']['held_out_mm'] / networks[p][b]['held_out_mm'] for p in exp64.PATIENTS]
        worse, better = sum(r > 1 for r in ratios), sum(r < 1 for r in ratios)
        held_out[b] = dict(geometric_mean_ratio=math.exp(sum(map(math.log, ratios)) / len(ratios)), min=min(ratios), max=max(ratios),
                           patients_worse=worse, patients_better=better,
                           pose_only='worse' if worse >= CONSISTENT else 'better' if better >= CONSISTENT else 'no consistent difference')
        gaps = [index[(*v, 'pose', native_refinement)]['init_mtre_mm'] - index[(*v, b, native_refinement)]['init_mtre_mm'] for v in sorted(views)]
        acquired[b] = dict(n=len(gaps), median_difference_mm=median(gaps), pose_closer=sum(g < 0 for g in gaps), image_closer=sum(g > 0 for g in gaps))
    return dict(primary=primary, reading=reading(primary),
                secondary=dict(held_out=held_out, acquired_start=acquired,
                               median_held_out_before_mm={i: median([networks[p][i]['before_mm'] for p in exp64.PATIENTS]) for i in names},
                               fourier_search={b: compare(index, b, fourier_search) for b in exp64.INITIALIZERS},
                               median_step_s={i: median([networks[p][i]['step_s'] for p in exp64.PATIENTS]) for i in names}),
                per_patient=[dict(dataset=d, subject=s, views=sum(v[:2] == (d, s) for v in views), networks=networks[(d, s)],
                                  success={i: sum(exp64.ok(index[(*v, i, native_refinement)]) for v in views if v[:2] == (d, s)) for i in names})
                             for d, s in exp64.PATIENTS])


def report(out):
    lines = ['# exp68: fine-tuning without the image loss', '',
             f'Success = final mTRE < 2 mm after XVR\'s native refinement, {STEPS} updates. D = image-trained minus pose-only; intervals '
             f'resample patients (10,000 resamples, seed 64), not training seeds: there is one per network. Plan: `{PLAN}`.', '', f"Reading fixed in the plan: **{out['reading']}**.", '',
             '| Image-trained network | Its success | Pose-only success | Only image / only pose | D, 95% interval | Helped | Matched |',
             '| --- | ---: | ---: | ---: | --- | --- | --- |']

    def row(name, c):
        lo, hi = c['interval_95']
        return (f"| {name} | {c['success_image']}/{c['n']} | {c['success_pose']}/{c['n']} | {c['image_only']}/{c['pose_only']} | "
                f"{100 * c['difference']:+.1f} ({100 * lo:+.1f} to {100 * hi:+.1f}) points | {'yes' if c['helped'] else 'no'} | {'yes' if c['matched'] else 'no'} |")
    lines += [row(b, c) for b, c in out['primary'].items()]
    s = out['secondary']
    lines += ['', '## Secondary, descriptive', '']
    lines += [f"- Held-out error, pose-only / {b}: geometric mean {h['geometric_mean_ratio']:.2f} (range {h['min']:.2f}-{h['max']:.2f}); "
              f"pose-only worse in {h['patients_worse']} and better in {h['patients_better']} of 9 patients ({h['pose_only']})." for b, h in s['held_out'].items()]
    lines += [f"- Prediction on acquired views, pose-only minus {b}: median {a['median_difference_mm']:+.2f} mm over {a['n']} views; pose-only closer "
              f"on {a['pose_closer']}, {b} closer on {a['image_closer']}." for b, a in s['acquired_start'].items()]
    lines += [f"- With exp64's Fourier search before the refinement: {c['success_pose']}/{c['n']} pose-only, {c['success_image']}/{c['n']} {b}."
              for b, c in s['fourier_search'].items()]
    lines += ['- Median held-out error before training (mm): ' + ', '.join(f'{i} {t:.1f}' for i, t in s['median_held_out_before_mm'].items()) + '.']
    lines += ['- Median time per update (s), different sessions: ' + ', '.join(f'{i} {t:.3f}' for i, t in s['median_step_s'].items()) + '.', '',
              '## Per patient', '', '| Patient | Views | Success native / Fourier / pose-only | Held-out error native / Fourier / pose-only (mm) |',
              '| --- | ---: | ---: | ---: |']
    lines += [f"| {p['dataset']}/{p['subject']} | {p['views']} | " + ' / '.join(str(v) for v in p['success'].values()) + ' | '
              + ' / '.join(f"{p['networks'][i]['held_out_mm']:.1f}" for i in p['success']) + ' |' for p in out['per_patient']]
    return '\n'.join(lines) + '\n'


def aggregate(results, out):
    reference, rows, networks, repeats = load_reference(), [], {p: {} for p in exp64.PATIENTS}, []
    for paths, initializers in ((ARCHIVES, exp64.INITIALIZERS), (results, INITIALIZERS)):
        folders = patient_folders(paths, repeats=None if paths is ARCHIVES else repeats)
        if set(folders) != set(exp64.PATIENTS):
            raise ValueError(f'Archives lack patients: {sorted(set(exp64.PATIENTS) - set(folders))}')
        for (d, s), folder in folders.items():
            key, mine, unused_times, unused_setup, meta = exp64.load_patient(folder, STEPS, initializers)
            if key != (d, s) or meta['protocol']['sha256'] != reference['protocol_sha256'][f'{d}/{s}']:
                raise ValueError(f'{d}/{s}: registered under another protocol than exp65')
            rows += mine
            jobs = {j['arm']: j for j in read_json(folder / 'training' / 'training.json')['jobs']}
            for name, arm in initializers.items():
                summary = worker_summary(folder, STEPS, d, s, arm)
                differs = differences(d, s, STEPS, fingerprint(summary), reference)
                if differs:
                    raise ValueError(f'{d}/{s} {name}: differs from the archived networks in {differs}')
                networks[(d, s)][name] = dict(before_mm=summary['history'][0]['validation']['median_mtre_mm'], held_out_mm=jobs[arm]['synthetic_median_mm'], step_s=jobs[arm]['steady_step_s'])
    published = read_json(EXP65 / 'final/summary.json')['pooled']['pipeline']
    again = exp64.paired(exp64.index_rows(rows), exp64.PATIENTS, [('native', exp64.ARMS[0])], [('fourier', exp64.ARMS[0])])
    if any(published[k] != v for k, v in again.items()):
        raise ValueError('The archived rows do not reproduce the published exp65 comparison')
    result = dict(schema=SCHEMA, plan=PLAN, steps=STEPS, results_sha256={str(i): exp64.sha256_file(p) for i, p in enumerate(results)},
                  repeated_and_not_counted=repeats, **analyse(rows, networks))
    out.mkdir(parents=True, exist_ok=False)
    (out / 'summary.json').write_text(json.dumps(json_safe(result), indent=1), encoding='utf-8')
    (out / 'report.md').write_text(report(result), encoding='utf-8')
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)
    sub.add_parser('reference').set_defaults(run=make_reference)
    t = sub.add_parser('train')
    exp64.add_train_arguments(t)
    t.set_defaults(run=train)
    r = sub.add_parser('register')
    exp64.add_register_arguments(r)
    r.set_defaults(run=register)
    a = sub.add_parser('aggregate')
    a.add_argument('--results', type=Path, nargs='+', required=True, help='exp68 results archives in the order of their runs; the first run of a patient counts')
    a.add_argument('--out', type=Path, required=True)
    a.set_defaults(run=lambda args: print(aggregate(args.results, args.out)['reading']))
    args = p.parse_args()
    args.run(args)


if __name__ == '__main__':
    main()
