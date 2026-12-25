"""Experiment 70: XVR's pose-only fine-tuning on training images drawn by PoU-FVR or NanoDRR.

Plan: docs/plans/2026-12-25-exp70-training-image-renderers.md. Samples, recipe and registration are exp68's; its archived
pose-only networks are the comparator.

  train      the two networks of one patient (exp50 worker); fails unless they differ from exp68's in the images only
  register   exp64's registration, unchanged, from those networks' predictions
  aggregate  the plan's rules, for the three patients
"""
import argparse
import hashlib
import json
from pathlib import Path
import statistics
import zipfile

from experiments import exp64_nine_patients as exp64
from experiments import exp68_pose_only_control as exp68
from experiments.learning_protocol import json_safe, write_new

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = 'DFVR-EXP70-TRAINING-IMAGES-1'
PLAN = 'docs/plans/2026-12-25-exp70-training-image-renderers.md'
STEPS = 2000
PATIENTS = (('femur', 'subject04'), ('femur', 'subject02'), ('deepfluoro', 'subject04'))
SMOKE = (('femur', 'subject02'),)
INITIALIZERS = {'fourier': 'pose-fourier', 'nanodrr': 'pose-nanodrr'}  # initializer -> exp50 training arm
CONTROL = {'pose': 'pose'}
BASELINE = ROOT / 'outputs/refinement-budget-20261205/nine-patients-2000-pose-only/colab/exp68-results.zip'
BASELINE_SHA256 = 'b965ba3320cc15f940228c9b536fb2b1e3aad4a32eeb34256f64cc8dfdf4009f'
# The plan's rules.
FASTER, LOST, START_RATIO, BEATS_NANODRR = 0.5, 3, 1.25, 0.9
INFORMATIVE = PATIENTS[1:]  # femur subject04 starts 131 mm off with every network so far, so its ratio says little


# ---------------------------------------------------------------------------------------------------- run

def order(steps, index):
    """The smoke stage adds XVR's own renderer as timing control. The two networks alternate who goes first."""
    arms = tuple(INITIALIZERS.values())
    arms = arms if index % 2 == 0 else arms[::-1]
    return (*CONTROL.values(), *arms) if steps == 32 else arms


def pairing_error(dataset, subject, steps, arm, observed):
    """None if a run is paired with exp68's: every digest is equal, and that of the images differs for the new renderers only."""
    differs = exp68.differences(dataset, subject, steps, observed, exp68.load_reference())
    if arm in INITIALIZERS.values():
        if 'input_sha256' not in differs:
            return 'the training images are those of XVR\'s renderer'
        differs.remove('input_sha256')
    return f'differs from the archived run in {differs}' if differs else None


def train(args):
    arms = order(args.steps, args.index)
    exp64.train(args, order=arms)
    errors = {}
    for arm in arms:
        summary = exp68.read_json(args.output / f'{args.steps}-{args.dataset}-{args.subject}-{arm}' / 'summary.json')
        errors[arm] = pairing_error(args.dataset, args.subject, args.steps, arm, exp68.fingerprint(summary))
    write_new(args.output / 'samples.json', dict(schema=SCHEMA, steps=args.steps, errors=errors))
    if any(errors.values()):
        raise SystemExit(f'Not paired with exp68: {errors}')


def register(args):
    exp64.register(args, initializers=dict(INITIALIZERS, **CONTROL) if args.smoke else INITIALIZERS)


# ---------------------------------------------------------------------------------------------------- analysis

def network(folder, dataset, subject, arm):
    s = exp68.worker_summary(folder, STEPS, dataset, subject, arm)
    visible = s['validation_visible']
    images = {k: statistics.median(v for v, seen in zip(values, visible) if seen) for k, values in s.get('input_agreement', {}).items()}
    return dict(step_s=s['steady_step_s'], inputs_setup_s=s.get('inputs_setup_s', 0.), render_s=statistics.median(r['gpu_intervals_s']['target'] for r in s['rows'][10:]),
                held_out_mm=s['synthetic_median_mm'], setup_s=s['setup_s'], training_s=s['setup_s'] + s['training_loop_s'], images=images,
                kept=[r['metrics']['kept'] for r in s['rows']])


def load_folder(root, patient, initializers):
    """Rows and networks of one patient, after exp64's archive checks and the pairing with exp68."""
    folder = root / f'{patient[0]}-{patient[1]}'
    key, rows, _, _, meta = exp64.load_patient(folder, STEPS, initializers)
    if key != patient or meta['protocol']['sha256'] != exp68.load_reference()['protocol_sha256']['/'.join(patient)]:
        raise ValueError(f'{patient}: registered under another protocol than exp68')
    for arm in initializers.values():
        error = pairing_error(*patient, STEPS, arm, exp68.fingerprint(exp68.worker_summary(folder, STEPS, *patient, arm)))
        if error:
            raise ValueError(f'{patient} {arm}: {error}')
    return rows, {name: network(folder, *patient, arm) for name, arm in initializers.items()}


def load_all(path, initializers):
    rows, networks = [], {}
    for patient in PATIENTS:
        mine, networks[patient] = load_folder(zipfile.Path(path, 'full/'), patient, initializers)
        rows += mine
    return rows, networks


def load_baseline():
    if hashlib.sha256(BASELINE.read_bytes()).hexdigest() != BASELINE_SHA256:
        raise ValueError('Not the archived exp68 results')
    return load_all(BASELINE, CONTROL)


def analyse(rows, networks, control_step_s):
    names = (*CONTROL, *INITIALIZERS)
    index = exp64.index_rows(rows)
    views = {k[:3] for k in index}
    if {v[:2] for v in views} != set(PATIENTS) or set(networks) != set(PATIENTS) or any(set(n) != set(names) for n in networks.values()) \
            or set(index) != {(*v, i, a) for v in views for i in names for a in exp64.ARMS}:
        raise ValueError('Rows do not cover every view of the three patients with all three networks')
    refine, search = exp64.ARMS

    def describe(name):
        cells = {p: [index[(*v, name, refine)] for v in sorted(views) if v[:2] == p] for p in PATIENTS}
        return dict(success=sum(exp64.ok(r) for c in cells.values() for r in c), success_with_search=sum(exp64.ok(index[(*v, name, search)]) for v in views),
                    step_s=statistics.median(networks[p][name]['step_s'] for p in PATIENTS),
                    cost_s=statistics.median(networks[p][name]['step_s'] + networks[p][name]['inputs_setup_s'] / STEPS for p in PATIENTS),
                    per_patient={'/'.join(p): dict(success=sum(map(exp64.ok, c)), views=len(c), start_mm=statistics.median(r['init_mtre_mm'] for r in c),
                                                   **dict(networks[p][name], kept=min(networks[p][name]['kept']), updates=len(networks[p][name]['kept']),
                                                          kept_differs=sum(a != b for a, b in zip(networks[p][name]['kept'], networks[p]['pose']['kept'], strict=True))))
                                 for p, c in cells.items()})
    baseline, arms = describe('pose'), {i: describe(i) for i in INITIALIZERS}
    for a in arms.values():
        a['start_ratio'] = {p: v['start_mm'] / baseline['per_patient'][p]['start_mm'] for p, v in a['per_patient'].items()}
        a['speedup'] = control_step_s / a['cost_s']
        a['faster'] = a['cost_s'] <= FASTER * control_step_s
        a['usable'] = a['success'] >= baseline['success'] - LOST and all(a['start_ratio']['/'.join(p)] <= START_RATIO for p in INFORMATIVE)
    fourier, nano = arms['fourier'], arms['nanodrr']
    if fourier['usable'] and fourier['faster'] and (fourier['cost_s'] <= BEATS_NANODRR * nano['cost_s'] or not nano['usable']):
        case, said = 1, 'Fourier-drawn training images are worth a run on all nine patients'
    elif nano['usable'] and nano['faster']:
        case, said = 2, 'NanoDRR does as well, so nothing here is specific to the Fourier renderer'
    else:
        case, said = 3, 'no renderer is worth scaling'
    return dict(case=case, reading=said, views=len(views), control_step_s=control_step_s, baseline=baseline, arms=arms)


def report(out):
    lines = ['# exp70: training images from another renderer', '', f"Reading fixed in the plan (`{PLAN}`): **case {out['case']}, {out['reading']}**. "
             'One training seed, three patients.', '',
             f"XVR's renderer in the same session: {out['control_step_s']:.3f} s per update.", '',
             '| Training images | Update with setup share (s) | Speedup | Success | With Fourier search | Faster | Usable |', '| --- | ---: | ---: | ---: | ---: | --- | --- |',
             f"| XVR (exp68) | {out['baseline']['cost_s']:.3f} | | {out['baseline']['success']}/{out['views']} | {out['baseline']['success_with_search']}/{out['views']} | | |"]
    lines += [f"| {n} | {a['cost_s']:.3f} | {a['speedup']:.1f}x | {a['success']}/{out['views']} | {a['success_with_search']}/{out['views']} | "
              f"{'yes' if a['faster'] else 'no'} | {'yes' if a['usable'] else 'no'} |" for n, a in out['arms'].items()]
    lines += ['', '| Patient | Images | Success | Median start (mm) | Held-out (mm) | Render (s) | Setup (s) | Training (s) | Image NCC | Gradient NCC | Updates with other kept images |',
              '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    for p in out['baseline']['per_patient']:
        for n, a in (('XVR', out['baseline']), *out['arms'].items()):
            v = a['per_patient'][p]
            ncc = [f"{v['images'][k]:.3f}" if v.get('images') else '' for k in ('ncc', 'gradient_ncc')]
            lines.append(f"| {p} | {n} | {v['success']}/{v['views']} | {v['start_mm']:.1f} | {v['held_out_mm']:.1f} | {v.get('render_s', 0):.3f} | "
                         f"{v['setup_s']:.0f} | {v['training_s']:.0f} | {ncc[0]} | {ncc[1]} | {v['kept_differs']} of {v['updates']} |")
    return '\n'.join(lines) + '\n'


def aggregate(results, out):
    rows, networks = load_baseline()
    mine, trained = load_all(results, INITIALIZERS)
    for patient in PATIENTS:
        networks[patient].update(trained[patient])
    d, s = SMOKE[0]
    smoke = zipfile.Path(results, f'smoke/{d}-{s}/')
    control = exp68.worker_summary(smoke, 32, d, s, 'pose')
    error = pairing_error(d, s, 32, 'pose', exp68.fingerprint(control))
    if error or control['status'] != 'complete' or control['gpu_uuid'] != exp68.worker_summary(zipfile.Path(results, f'full/{d}-{s}/'), STEPS, d, s, 'pose-fourier')['gpu_uuid']:
        raise ValueError(f'The timing control does not belong to this run: {error}')
    result = dict(schema=SCHEMA, plan=PLAN, results_sha256=exp64.sha256_file(results), **analyse(rows + mine, networks, control['steady_step_s']))
    out.mkdir(parents=True, exist_ok=False)
    (out / 'summary.json').write_text(json.dumps(json_safe(result), indent=1), encoding='utf-8')
    (out / 'report.md').write_text(report(result), encoding='utf-8')
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)
    t = sub.add_parser('train')
    exp64.add_train_arguments(t)
    t.set_defaults(run=train)
    r = sub.add_parser('register')
    exp64.add_register_arguments(r)
    r.set_defaults(run=register)
    a = sub.add_parser('aggregate')
    a.add_argument('--results', type=Path, required=True)
    a.add_argument('--out', type=Path, required=True)
    a.set_defaults(run=lambda args: print(aggregate(args.results, args.out)['reading']))
    args = p.parse_args()
    args.run(args)


if __name__ == '__main__':
    main()
