"""Aggregate exp61: the effect of Fourier rendering in the XVR stage, in the refinement stage and in the whole pipeline.

XVR stage: initializers trained with the native or the Fourier renderer, refinement fixed to the native XVR pyramid.
Refinement stage: arms paired on identical starts. Whole pipeline: every (initializer, arm) combination against the
traditional native XVR + native pyramid, with setup-inclusive totals (training + Register/Fourier setup + per-view
inference and refinement). Success means final mTRE < 2 mm; paired gains/losses use an exact two-sided sign test.
"""
import argparse
import json
from pathlib import Path

from experiments.aggregate_exp52_53 import fmt, load_results, median, sign_test_p, training_seconds
from experiments.exp61_staged_pipeline import ARMS, FOURIER_ARMS, SCHEMA

SUCCESS_MM = 2.0
INITS = ('native', 'fourier-R1', 'fourier-R2')
TRADITIONAL = ('native', 'xvr-pyramid')  # (initializer, arm)
DATASET_LABEL = dict(deepfluoro='DeepFluoro pelvis', femur='Femur')


def index_rows(rows):
    index = {}
    for r in rows:
        arms = index.setdefault((r['dataset'], r['view'], r['initializer']), {})
        if r['method'] in arms:
            raise ValueError(f"Duplicate row {r['dataset']}/{r['view']}/{r['initializer']}/{r['method']}")
        arms[r['method']] = r
    return index


def ok(row):
    return row['final_mtre_mm'] is not None and row['final_mtre_mm'] < SUCCESS_MM


def pair(rows, baseline):
    """``rows`` vs ``baseline`` on identical keys; speed ratio is baseline time / arm time."""
    if set(rows) != set(baseline):
        raise ValueError('Unpaired comparison')
    gained = sum(ok(rows[k]) and not ok(baseline[k]) for k in rows)
    lost = sum(ok(baseline[k]) and not ok(rows[k]) for k in rows)
    ratios = [baseline[k]['reg_time_s'] / rows[k]['reg_time_s'] for k in rows if rows[k]['reg_time_s']]
    return dict(n=len(rows), gained=gained, lost=lost, sign_test_p=sign_test_p(gained, lost),
                median_speed_ratio=median(ratios) if ratios else None)


def summary(rows):
    rs = list(rows.values())
    return dict(n=len(rs), success=sum(ok(r) for r in rs), median_mtre_mm=median([r['final_mtre_mm'] for r in rs]),
                median_time_s=median([r['reg_time_s'] for r in rs]))


def pipeline_total(rows, training_s, setup, fourier):
    """Training + one Register setup (+ Fourier setup per CT and per view) + per-view inference and refinement."""
    total = training_s + setup['register_s'] + sum(r['inference_s'] + r['reg_time_s'] for r in rows)
    if fourier:
        total += setup['fourier_s'] + sum(setup['fourier_view_s'])
    return total


def stage_tables(rows, training, setup):
    by_dataset = {}
    for r in rows:
        by_dataset.setdefault(r['dataset'], []).append(r)
    tables = {}
    for dataset, rs in by_dataset.items():
        index = index_rows(rs)
        for key, arms in index.items():
            if set(arms) != set(ARMS):
                raise ValueError(f'Incomplete start {key}: {sorted(arms)}')
        inits = [i for i in INITS if any(k[2] == i for k in index)]

        def cells(arm, init):
            return {k[1]: a[arm] for k, a in index.items() if k[2] == init}

        xvr_stage = []
        for init in inits:
            c = cells('xvr-pyramid', init)
            e = dict(initializer=init, training_s=training[(dataset, init)], **summary(c),
                     median_inference_s=median([r['inference_s'] for r in c.values()]),
                     median_start_mtre_mm=median([r['init_mtre_mm'] for r in c.values()]))
            if init != 'native':
                e['vs_native'] = pair(c, cells('xvr-pyramid', 'native'))
            xvr_stage.append(e)
        refinement_stage = []
        for init in inits:
            for arm in ARMS:
                e = dict(initializer=init, arm=arm, **summary(cells(arm, init)))
                if arm != 'xvr-pyramid':
                    e['vs_xvr-pyramid'] = pair(cells(arm, init), cells('xvr-pyramid', init))
                refinement_stage.append(e)
        pooled = {arm: {(k[1], k[2]): a[arm] for k, a in index.items()} for arm in ARMS}
        for arm in ARMS:
            e = dict(initializer='all', arm=arm, **summary(pooled[arm]))
            if arm != 'xvr-pyramid':
                e['vs_xvr-pyramid'] = pair(pooled[arm], pooled['xvr-pyramid'])
            refinement_stage.append(e)
        traditional = cells('xvr-pyramid', 'native')
        base_total = pipeline_total(list(traditional.values()), training[(dataset, 'native')], setup[dataset], fourier=False)
        pipeline = []
        for init in inits:
            for arm in ARMS:
                c = cells(arm, init)
                total = pipeline_total(list(c.values()), training[(dataset, init)], setup[dataset], fourier=arm in FOURIER_ARMS)
                e = dict(initializer=init, arm=arm, **summary(c), training_s=training[(dataset, init)], pipeline_total_s=total,
                         median_per_view_s=median([r['inference_s'] + r['reg_time_s'] for r in c.values()]),
                         total_speedup_vs_traditional=base_total / total)
                if (init, arm) != TRADITIONAL:
                    e['vs_traditional'] = pair(c, traditional)
                pipeline.append(e)
        tables[dataset] = dict(views=len({k[1] for k in index}), setup=setup[dataset], xvr_stage=xvr_stage,
                               refinement_stage=refinement_stage, pipeline=pipeline)
    return tables


def gl(v):
    return '%d/%d (%.3g)' % (v['gained'], v['lost'], v['sign_test_p']) if v else '—'


def report(tables):
    lines = ['# exp61: Fourier rendering in the XVR stage, the refinement stage and the whole pipeline', '',
             f'Single view, success = final mTRE < {SUCCESS_MM:g} mm, paired gains/losses with exact two-sided sign tests. '
             'Traditional pipeline = native-renderer XVR initializer + pinned XVR Register native pyramid.', '']
    for dataset, t in tables.items():
        n = t['views']
        lines += [f'## {DATASET_LABEL.get(dataset, dataset)} ({n} views; subject01)', '', '### XVR stage (refinement fixed: native pyramid)', '',
                  '| Initializer | Training (s) | Median inference (s) | Median start mTRE (mm) | Success | Median final mTRE (mm) | vs native gained/lost (p) |',
                  '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
        for e in t['xvr_stage']:
            lines.append(f"| {e['initializer']} | {fmt(e['training_s'], 1)} | {fmt(e['median_inference_s'])} | {fmt(e['median_start_mtre_mm'])} | "
                         f"{e['success']}/{e['n']} | {fmt(e['median_mtre_mm'])} | {gl(e.get('vs_native'))} |")
        lines += ['', '### Refinement stage (identical starts)', '',
                  '| Initializer | Arm | Success | Median mTRE (mm) | Median time (s) | Speed vs pyramid | vs pyramid gained/lost (p) |',
                  '| --- | --- | ---: | ---: | ---: | ---: | ---: |']
        for e in t['refinement_stage']:
            v = e.get('vs_xvr-pyramid')
            speed = f"{v['median_speed_ratio']:.2f}×" if v and v['median_speed_ratio'] else '—'
            lines.append(f"| {e['initializer']} | {e['arm']} | {e['success']}/{e['n']} | {fmt(e['median_mtre_mm'])} | {fmt(e['median_time_s'])} | "
                         f"{speed} | {gl(v)} |")
        s = t['setup']
        lines += ['', '### Whole pipeline', '',
                  f"Setup charged: Register {fmt(s['register_s'])} s per CT; Fourier {fmt(s['fourier_s'])} s per CT plus "
                  f"{fmt(sum(s['fourier_view_s']), 1)} s over all views (Fourier arms only).", '',
                  '| Initializer | Refinement | Success | Median mTRE (mm) | Median per-view time (s) | Training (s) | Pipeline total (s) | '
                  'Total speedup vs traditional | vs traditional gained/lost (p) |',
                  '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
        for e in t['pipeline']:
            lines.append(f"| {e['initializer']} | {e['arm']} | {e['success']}/{e['n']} | {fmt(e['median_mtre_mm'])} | {fmt(e['median_per_view_s'])} | "
                         f"{fmt(e['training_s'], 1)} | {fmt(e['pipeline_total_s'], 1)} | {e['total_speedup_vs_traditional']:.2f}× | "
                         f"{gl(e.get('vs_traditional'))} |")
        lines.append('')
    return '\n'.join(lines) + '\n'


def setups(results):
    """Per dataset: median Register and Fourier CT setup over workers, per-view Fourier setup over all views."""
    out = {}
    for _, data in results:
        s = out.setdefault(data['dataset'], dict(register=[], fourier=[], views={}))
        s['register'] += [data['setup']['register_pyramid_s'], data['setup']['register_final_s']]
        s['fourier'].append(data['setup']['fourier_s'])
        for v in data['setup']['view']:
            if v['view'] in s['views']:
                raise ValueError(f"View {v['view']} appears in two workers")
            s['views'][v['view']] = v['fourier_view_s']
    return {d: dict(register_s=median(s['register']), fourier_s=median(s['fourier']), fourier_view_s=list(s['views'].values()))
            for d, s in out.items()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--exp61', type=Path, nargs='+', required=True)
    p.add_argument('--training-review', type=Path, default=Path('docs/reviews/2026-12-05-fourier-500-results.md'))
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    results = load_results(args.exp61, SCHEMA)
    if not results:
        raise ValueError('No complete exp61 results found')
    for path, data in results:
        if data['protocol'].get('smoke'):
            raise ValueError(f'Smoke result passed to the aggregator: {path}')
    rows = [r for _, d in results for r in d['rows']]
    tables = stage_tables(rows, training_seconds(args.training_review), setups(results))
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / 'summary.json').write_text(json.dumps(tables, indent=1), encoding='utf-8')
    (args.out / 'report.md').write_text(report(tables), encoding='utf-8')
    print(args.out / 'report.md')


if __name__ == '__main__':
    main()
