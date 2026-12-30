"""Experiment 77: the training times of exp64, exp65 and exp68 without PyTorch's reproducibility mode.

Plan: docs/plans/2026-12-30-exp77-training-time.md.

  train      110 updates of one specimen's three networks with exp50's worker, the mode off
  aggregate  update parts, training times and speed-ups by the plan's formulas, next to those of the archived runs
"""
import argparse
import json
from pathlib import Path
import statistics
import zipfile

from experiments import exp64_nine_patients as exp64
from experiments import exp68_pose_only_control as exp68
from experiments.learning_protocol import json_safe, write_new

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = 'DFVR-EXP77-TRAINING-TIME-1'
PLAN = 'docs/plans/2026-12-30-exp77-training-time.md'
RUNS = ROOT / 'outputs/refinement-budget-20261205'
ARMS = ('cached', 'fourier2', 'pose')
NAMES = {arm: name for name, arm in exp64.INITIALIZERS.items()}  # exp50 arm -> name in exp64's analysis
STEPS, SKIP, BUDGETS = 110, 10, (500, 2000)
PARTS = {'target': 'target', 'network': 'model', 'prediction': 'prediction'}
FORMULA_LIMIT, CLAIM_LIMIT = .02, 1.2


# ---------------------------------------------------------------------------------------------------- run

def order(index):
    turn = index % len(ARMS)
    return ARMS[turn:] + ARMS[:turn]


def check(summaries, steps=STEPS):
    """The mode was off in every arm, and the arms saw the same poses, contrasts and initial weights on the same GPU."""
    if set(summaries) != set(ARMS):
        raise ValueError(f'Needs the three arms, got {sorted(summaries)}')
    for arm, s in summaries.items():
        for runtime in (s['identity']['reproducibility'], s['runtime_end']):
            if runtime['mode'] != 'native' or runtime['algorithms'] or runtime['cudnn_deterministic']:
                raise ValueError(f'{arm}: the reproducibility mode was on')
        if s['steps'] != steps or len(s['rows']) != steps:
            raise ValueError(f'{arm}: not a run of {steps} updates')
    for key in ('pose_contrast_sha256', 'initial_model_sha256', 'gpu_uuid'):
        if len({s[key] for s in summaries.values()}) != 1:
            raise ValueError(f'The arms differ in {key}')


def train(args):
    exp64.train(args, order=order(args.index), repro_mode='off')
    check({arm: exp68.read_json(args.output / f'{args.steps}-{args.dataset}-{args.subject}-{arm}' / 'summary.json') for arm in ARMS}, args.steps)


# ---------------------------------------------------------------------------------------------------- analysis

def timing(summary):
    """Set-up seconds, and the median seconds of an update and of its parts after the first ten updates."""
    rows = summary['rows'][SKIP:]
    parts = {name: [r['gpu_intervals_s'].get(k, 0.) for r in rows] for name, k in PARTS.items()}
    whole = [r['seconds'] for r in rows]
    rest = [w - sum(p) for w, *p in zip(whole, *parts.values())]
    return dict(setup=summary['setup_s'], update=statistics.median(whole), rest=statistics.median(rest), **{k: statistics.median(v) for k, v in parts.items()})


def training_s(t, updates, between_s):
    """``between_s``: the archived run's time between its updates (logging and held-out checks), which the published times include."""
    return t['setup'] + updates * t['update'] + between_s


def cost(timings):
    """The paper's cost of an update: the median over the specimens' medians."""
    return {k: statistics.median(t[k] for t in timings) for k in timings[0]}


def folders(steps):
    """{specimen: folder} of the runs behind the paper: exp64 (500 updates) or exp65 (2000), Femur04 from its repeat."""
    from experiments import exp71_femur04_repeat as exp71
    archives, repeat = {500: (exp71.EXP64, 'short'), 2000: (exp68.ARCHIVES, 'long')}[steps]
    return exp71.merge(archives, RUNS / f'femur04-repeat/colab/{repeat}-results.zip')[1]


def published(steps):
    s = exp68.read_json(RUNS / f'femur04-repeat/final/{ {500: "exp64", 2000: "exp65"}[steps] }/summary.json')
    return {c: dict(training_ratio=s[c]['training_ratio'], time_ratio=s[c]['pipeline']['time_ratio']) for c in ('deepfluoro', 'femur', 'pooled')}


def speedups(steps, times):
    """exp64's own speed-ups for the training times ``times`` = {specimen: {native, fourier}}, with its archived registrations."""
    rows, setup = [], {}
    for p, folder in folders(steps).items():
        _, mine, _, setup[p], _ = exp64.load_patient(folder, steps)
        rows += mine
    index = exp64.index_rows(rows)
    out = {}
    for cohort in ('deepfluoro', 'femur', 'pooled'):
        g = exp64.group(index, tuple(p for p in exp64.PATIENTS if cohort in ('pooled', p[0])), times, setup)
        out[cohort] = dict(training_ratio=g['training_ratio'], time_ratio=g['pipeline']['time_ratio'])
    return out


def archived(steps):
    """The archived runs through the same code, and how far the plan's formula is from each measured speed-up."""
    found, times, error = folders(steps), {}, {}
    timings, between = {arm: {} for arm in NAMES}, {arm: {} for arm in NAMES}
    for p, folder in found.items():
        times[p] = exp64.load_patient(folder, steps)[2]
        for arm in NAMES:
            s = exp68.worker_summary(folder, steps, *p, arm)
            timings[arm][p] = timing(s)
            between[arm][p] = s['training_loop_s'] - sum(r['seconds'] for r in s['rows'])
        native, fourier = (training_s(timings[arm][p], steps, between[arm][p]) for arm in ('cached', 'fourier2'))
        error['/'.join(p)] = abs(native / fourier / (times[p]['native'] / times[p]['fourier']) - 1)
    return dict(timing=timings, between_s=between, speedups=speedups(steps, times), formula_error=error)


def analyse(summaries):
    """``summaries``: {specimen: {arm: worker summary}} of all nine specimens."""
    if set(summaries) != set(exp64.PATIENTS):
        raise ValueError('Needs all nine specimens')
    for arms in summaries.values():
        check(arms)
    if len({s['gpu_uuid'] for arms in summaries.values() for s in arms.values()}) != 1:
        raise ValueError('The specimens were timed on different GPUs')
    t = {arm: {p: timing(arms[arm]) for p, arms in summaries.items()} for arm in ARMS}
    out = dict(schema=SCHEMA, plan=PLAN, cost={arm: cost(list(t[arm].values())) for arm in ARMS}, budgets={},
               per_specimen={'/'.join(p): {arm: t[arm][p] for arm in ARMS} for p in exp64.PATIENTS})
    for steps in BUDGETS:
        old = archived(steps)
        times = {p: {NAMES[arm]: training_s(t[arm][p], steps, old['between_s'][arm][p]) for arm in NAMES} for p in exp64.PATIENTS}
        out['budgets'][str(steps)] = dict(new=speedups(steps, times), old=old['speedups'], formula_error=old['formula_error'],
                                          old_cost={arm: cost(list(old['timing'][arm].values())) for arm in NAMES})
    out['formula_within_limit'] = all(e <= FORMULA_LIMIT for b in out['budgets'].values() for e in b['formula_error'].values())
    out['keep_claim'] = out['budgets']['2000']['new']['pooled']['training_ratio']['median'] >= CLAIM_LIMIT
    return out


def aggregate(args):
    root = zipfile.Path(args.results)
    status = exp68.read_json(root / 'launch-status.json')
    if not status['ok']:
        raise ValueError('The job did not complete')
    out = analyse({p: {arm: exp68.worker_summary(root / 'full' / f'{p[0]}-{p[1]}', STEPS, *p, arm) for arm in ARMS} for p in exp64.PATIENTS})
    out.update(results_sha256=exp64.sha256_file(args.results), snapshot=status['snapshot'], hardware=status['hardware'].strip(), wall_s=status['wall_s'])
    write_new(args.out, json_safe(out))
    print(json.dumps({k: out[k] for k in ('cost', 'formula_within_limit', 'keep_claim')}, indent=1))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)
    exp64.add_train_arguments(sub.add_parser('train'))
    a = sub.add_parser('aggregate')
    a.add_argument('--results', type=Path, required=True)
    a.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    dict(train=train, aggregate=aggregate)[args.command](args)


if __name__ == '__main__':
    main()
