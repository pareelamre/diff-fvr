"""Aggregate exp52 (refinement budget) and exp53 (end-to-end) result folders into tables.

Study A pairs every hybrid policy with the native spatial C64 search of the same
trial. Where vessel C64 references were not re-run, the frozen repaired-cohort
DiffDRR-C64 rows supply accuracy, and speed is the frozen same-device C64/K4
ratio multiplied by this run's same-device K4-P20/arm ratio (labelled derived).
Study B adds the measured training cost of each initializer.
"""
import argparse
import json
import math
from pathlib import Path
import re
import statistics

SUCCESS_MM = 2.0
POLICY_ORDER = ['spatial-C64', 'hybrid-K4-P20', 'hybrid-K4-P40', 'hybrid-K8-P20', 'hybrid-K8-SH40', 'hybrid-K8-SH80']
DATASET_LABEL = {'deepfluoro': 'DeepFluoro pelvis', 'femur': 'Femur', 'ljubljana': 'Ljubljana vessels'}


def load_results(roots, schema):
    found = []
    for root in roots:
        for path in sorted(Path(root).rglob('result.json')):
            if '.failed-' in str(path):
                continue
            data = json.loads(path.read_text(encoding='utf-8'))
            if data.get('schema') != schema:
                continue
            if data.get('status') != 'complete':
                raise ValueError(f'Incomplete result retained: {path}')
            found.append((path, data))
    return found


def sign_test_p(wins, losses):
    """Exact two-sided binomial test on discordant pairs."""
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def median(values):
    return statistics.median(values) if values else float('nan')


def frozen_vessel_rows(roots):
    """Frozen repaired-cohort rows keyed by (subject, tier, init_idx) -> {method: row}."""
    table = {}
    for root in roots:
        for path in sorted(Path(root).glob('subject*/*/trials.jsonl')):
            for line in path.read_text(encoding='utf-8').splitlines():
                row = json.loads(line)
                if row.get('status') != 'ok':
                    raise ValueError(f'Frozen row not ok: {path}')
                table.setdefault((row['subject'], row['tier'], row['init_idx']), {})[row['method']] = row
    return table


def pair_vessel_reference(rows, frozen, c64_steps):
    """Attach frozen DiffDRR-C64 rows to exp52 vessel trials; starts must agree to 1e-3 mm."""
    trials = {}
    for row in rows:
        trials.setdefault((row['subject'], row['tier'], row['init_idx']), []).append(row)
    out = []
    for key, trial in sorted(trials.items()):
        ref = frozen.get(key, {})
        c64, k4 = ref.get('DiffDRR-C64-FP32'), ref.get('PoU-FVR+DiffDRR-K4-FP32')
        if c64 is None or k4 is None:
            raise ValueError(f'No frozen reference for vessel trial {key}')
        for frozen_row in (c64, k4):
            if abs(frozen_row['init_mtre_mm'] - trial[0]['init_mtre_mm']) > 1e-3:
                raise ValueError(f'Start mismatch against frozen cohort for {key}')
        mine_k4 = next(r for r in trial if r['method'] == 'hybrid-K4-P20')
        frozen_ratio = c64['reg_time_s'] / k4['reg_time_s']
        reference = {k: trial[0][k] for k in ('case_id', 'dataset', 'subject', 'tier', 'init_idx', 'init_mtre_mm')}
        reference.update(method='spatial-C64', final_mtre_mm=c64['final_mtre_mm'], reg_time_s=None,
                         spatial_candidate_steps=c64_steps, source='frozen repaired cohort (not re-run)')
        out.append(reference)
        for row in trial:
            row = dict(row, derived_speedup=frozen_ratio * mine_k4['reg_time_s'] / row['reg_time_s'],
                       frozen_k4_final_mtre_mm=k4['final_mtre_mm'])
            out.append(row)
    return out


def summarize_a(rows):
    """Per-method summary with paired comparisons inside each (case, tier, init) trial."""
    trials = {}
    for row in rows:
        trials.setdefault((row['case_id'], row['tier'], row['init_idx']), {})[row['method']] = row
    methods = [m for m in POLICY_ORDER if any(m in t for t in trials.values())]
    summary = []
    for method in methods:
        rs = [t[method] for t in trials.values() if method in t]
        entry = dict(method=method, n=len(rs), success=sum(r['final_mtre_mm'] < SUCCESS_MM for r in rs),
                     median_mtre_mm=median([r['final_mtre_mm'] for r in rs]),
                     p90_mtre_mm=sorted(r['final_mtre_mm'] for r in rs)[max(0, math.ceil(0.9 * len(rs)) - 1)],
                     candidate_steps=median([r['spatial_candidate_steps'] for r in rs]))
        times = [r['reg_time_s'] for r in rs if r.get('reg_time_s') is not None]
        entry['median_time_s'] = median(times) if times else None
        if any('derived_speedup' in r for r in rs):
            entry['median_speedup_vs_c64'] = median([r['derived_speedup'] for r in rs if 'derived_speedup' in r])
            entry['speedup_basis'] = 'derived: frozen same-device C64/K4 x this-run K4-P20/arm'
        elif method != 'spatial-C64':
            paired = {k: t['spatial-C64']['reg_time_s'] / t[method]['reg_time_s'] for k, t in trials.items()
                      if method in t and 'spatial-C64' in t}
            entry['median_speedup_vs_c64'] = median(list(paired.values()))
            # Robustness: drop each case's first timed trial (bounded, init 1), which may carry kernel autotune cost.
            entry['median_speedup_excl_first'] = median([v for k, v in paired.items() if (k[1], k[2]) != ('bounded', 1)])
            entry['speedup_basis'] = 'paired, same process and GPU'
        for baseline in ('spatial-C64', 'hybrid-K4-P20'):
            if baseline == method:
                continue
            pairs = [(t[method], t[baseline]) for t in trials.values() if method in t and baseline in t]
            wins = sum(a['final_mtre_mm'] < SUCCESS_MM <= b['final_mtre_mm'] for a, b in pairs)
            losses = sum(b['final_mtre_mm'] < SUCCESS_MM <= a['final_mtre_mm'] for a, b in pairs)
            entry[f'vs_{baseline}'] = dict(n=len(pairs), gained=wins, lost=losses, sign_test_p=sign_test_p(wins, losses),
                                           median_delta_mtre_mm=median([a['final_mtre_mm'] - b['final_mtre_mm'] for a, b in pairs]))
        summary.append(entry)
    return summary


def frozen_k4_parity(rows):
    """Agreement of this run's K4-P20 with the frozen cohort's K4 on identical trials."""
    pairs = [(r['final_mtre_mm'], r['frozen_k4_final_mtre_mm']) for r in rows
             if r['method'] == 'hybrid-K4-P20' and 'frozen_k4_final_mtre_mm' in r]
    if not pairs:
        return None
    diffs = [abs(a - b) for a, b in pairs]
    return dict(n=len(pairs), median_abs_diff_mm=median(diffs), max_abs_diff_mm=max(diffs),
                same_success=sum((a < SUCCESS_MM) == (b < SUCCESS_MM) for a, b in pairs))


def training_seconds(review_md):
    """Setup + loop seconds per (CT, repeat, method) from the Fourier-500 review table."""
    table = {}
    pattern = re.compile(r'^\| (Pelvis|Femur) \| (R[12]) \| (Cached native|Fourier2) \| [\d.]+ \| [\d.]+ \| ([\d.]+) \|')
    for line in Path(review_md).read_text(encoding='utf-8').splitlines():
        match = pattern.match(line)
        if match:
            ct, repeat, method, total = match.groups()
            table[('deepfluoro' if ct == 'Pelvis' else 'femur', repeat, method)] = float(total)
    if len(table) != 8:
        raise ValueError(f'Expected 8 training rows in {review_md}, found {len(table)}')
    return {(d, 'native'): table[(d, 'R1', 'Cached native')] for d in ('deepfluoro', 'femur')} | \
           {(d, 'fourier-R1'): table[(d, 'R1', 'Fourier2')] for d in ('deepfluoro', 'femur')} | \
           {(d, 'fourier-R2'): table[(d, 'R2', 'Fourier2')] for d in ('deepfluoro', 'femur')}


def summarize_b(result, training):
    dataset = result['dataset']
    rows = result['rows']
    views = sorted({r['view'] for r in rows})
    out = []
    for initializer in result['initializers']:
        for method in POLICY_ORDER:
            rs = [r for r in rows if r['initializer'] == initializer and r['method'] == method]
            if not rs:
                continue
            per_view = [r['inference_s'] + r['reg_time_s'] for r in rs]
            train = training[(dataset, initializer)]
            out.append(dict(dataset=dataset, initializer=initializer, method=method, views=len(rs),
                            init_median_mtre_mm=median([r['init_mtre_mm'] for r in rs]),
                            init_success=sum(r['init_mtre_mm'] < SUCCESS_MM for r in rs),
                            success=sum(r['final_mtre_mm'] < SUCCESS_MM for r in rs),
                            improved=sum(r['final_mtre_mm'] < r['init_mtre_mm'] for r in rs),
                            median_mtre_mm=median([r['final_mtre_mm'] for r in rs]),
                            median_per_view_s=median(per_view), training_s=train,
                            pipeline_total_s=train + sum(per_view)))
    if len(views) != len(rows) // (len(result['initializers']) * len({r['method'] for r in rows})):
        raise ValueError(f'Unbalanced exp53 rows for {dataset}')
    clouds = {}
    for r in rows:
        clouds.setdefault(r['view'], set()).add(r['candidate_sha256'])
    if any(len(v) != 1 for v in clouds.values()):
        raise ValueError(f'Candidate clouds differ across initializers for {dataset}')
    return out


def fmt(v, digits=2):
    return '—' if v is None or (isinstance(v, float) and math.isnan(v)) else f'{v:.{digits}f}'


def report(study_a, study_b, notes):
    lines = ['# Refinement budget (exp52) and end-to-end pipeline (exp53)', '']
    lines += [f'- {n}' for n in notes] + ['']
    lines += ['## Study A: refinement budget and successive halving', '',
              f'Success means final mTRE < {SUCCESS_MM:g} mm. Gains and losses count paired trials that only one of the two arms solved.', '']
    for dataset, block in study_a.items():
        lines += [f'### {DATASET_LABEL[dataset]} ({block["cases"]} cases, {block["trials"]} trials)', '',
                  '| Arm | Candidate steps | Success | Median mTRE (mm) | P90 mTRE (mm) | Median time (s) | Median speedup vs C64 | vs C64 gained/lost (p) | vs K4-P20 gained/lost (p) |',
                  '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
        for e in block['summary']:
            c64 = e.get('vs_spatial-C64'); k4 = e.get('vs_hybrid-K4-P20')
            lines.append(f"| {e['method']} | {e['candidate_steps']:.0f} | {e['success']}/{e['n']} | {fmt(e['median_mtre_mm'])} | "
                         f"{fmt(e['p90_mtre_mm'])} | {fmt(e['median_time_s'])} | "
                         f"{fmt(e.get('median_speedup_vs_c64'), 1) + '×' if e.get('median_speedup_vs_c64') else '—'} | "
                         f"{'%d/%d (%.3g)' % (c64['gained'], c64['lost'], c64['sign_test_p']) if c64 else '—'} | "
                         f"{'%d/%d (%.3g)' % (k4['gained'], k4['lost'], k4['sign_test_p']) if k4 else '—'} |")
        if block.get('basis'):
            lines += ['', f"Speedup basis: {block['basis']}."]
        if block.get('frozen_k4_parity'):
            q = block['frozen_k4_parity']
            lines += ['', f"Reproduction check: this run's K4-P20 vs the frozen K4 on the same {q['n']} trials: median |ΔmTRE| "
                          f"{q['median_abs_diff_mm']:.3f} mm (max {q['max_abs_diff_mm']:.3f} mm); same success outcome in {q['same_success']}/{q['n']}."]
        excl = [e for e in block['summary'] if e.get('median_speedup_excl_first')]
        if excl:
            lines += ['', "Speedup excluding each case's first timed trial: " +
                      ', '.join(f"{e['method']} {e['median_speedup_excl_first']:.1f}×" for e in excl) + '.']
        lines.append('')
    lines += ['## Study B: learned initializer -> refinement (single view)', '',
              '| CT | Initializer | Arm | Views | Init median mTRE (mm) | Init success | Success | Improved | Median mTRE (mm) | Median per-view time (s) | Training (s) | Pipeline total (s) |',
              '| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    for e in study_b:
        lines.append(f"| {DATASET_LABEL[e['dataset']]} | {e['initializer']} | {e['method']} | {e['views']} | {fmt(e['init_median_mtre_mm'])} | "
                     f"{e['init_success']}/{e['views']} | {e['success']}/{e['views']} | {e['improved']}/{e['views']} | {fmt(e['median_mtre_mm'])} | "
                     f"{fmt(e['median_per_view_s'])} | {fmt(e['training_s'])} | {fmt(e['pipeline_total_s'], 1)} |")
    return '\n'.join(lines) + '\n'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--exp52', type=Path, nargs='*', default=[])
    p.add_argument('--frozen-vessel', type=Path, nargs='*', default=[])
    p.add_argument('--exp53', type=Path, nargs='*', default=[])
    p.add_argument('--training-review', type=Path, default=Path('docs/reviews/2026-12-05-fourier-500-results.md'))
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    notes = []
    study_a = {}
    by_dataset = {}
    for path, data in load_results(args.exp52, 'DFVR-EXP52-REFINEMENT-BUDGET-1'):
        if data['protocol'].get('steps', {}).get('screen', 0) < 10:
            raise ValueError(f'Smoke result passed to the aggregator: {path}')
        by_dataset.setdefault(data['case']['dataset'], []).append(data)
    frozen = frozen_vessel_rows(args.frozen_vessel) if args.frozen_vessel else {}
    for dataset, results in sorted(by_dataset.items()):
        gpus = sorted({r['gpu']['name'] for r in results})
        rows = [row for r in results for row in r['rows']]
        basis = None
        if any(not r['reference_run'] for r in results):
            protocol = results[0]['protocol']
            rows = pair_vessel_reference(rows, frozen, protocol['candidates'] * protocol['steps']['spatial'])
            basis = ('C64 accuracy from the frozen repaired cohort (same starts and candidate clouds, verified by start mTRE); '
                     'speed derived as frozen same-device C64/K4 time x this run same-device K4-P20/arm time')
        study_a[dataset] = dict(cases=len(results), trials=len({(r['case_id'], r['tier'], r['init_idx']) for r in rows}),
                                gpus=gpus, summary=summarize_a(rows), basis=basis, frozen_k4_parity=frozen_k4_parity(rows),
                                setup_s=dict(spatial=median([r['spatial_setup_s'] for r in results]),
                                             fourier=median([r['fourier_setup_s'] for r in results])))
        notes.append(f'{DATASET_LABEL[dataset]}: {len(results)} cases on {", ".join(gpus)}; median setup spatial '
                     f'{study_a[dataset]["setup_s"]["spatial"]:.1f} s, Fourier lattice {study_a[dataset]["setup_s"]["fourier"]:.1f} s.')
    study_b = []
    exp53 = load_results(args.exp53, 'DFVR-EXP53-END-TO-END-1')
    if exp53:
        training = training_seconds(args.training_review)
        for path, data in exp53:
            if data['protocol']['smoke']:
                raise ValueError(f'Smoke result passed to the aggregator: {path}')
            study_b += summarize_b(data, training)
        notes.append('Study B training seconds are setup + loop of the matching 500-update worker (native R1, Fourier2 R1, Fourier2 R2).')
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / 'summary.json').write_text(json.dumps(dict(study_a=study_a, study_b=study_b, notes=notes), indent=1, allow_nan=False),
                                           encoding='utf-8')
    (args.out / 'report.md').write_text(report(study_a, study_b, notes), encoding='utf-8')
    print((args.out / 'report.md').read_text(encoding='utf-8'))


if __name__ == '__main__':
    main()
