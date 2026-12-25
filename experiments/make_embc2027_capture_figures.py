"""Draw EMBC 2027 Figs. 2-4 and write the macros of the capture and learned-start results.

Fig. 2  successes and speedup of every arm; on vessels from the rerun that has the DiffDRR control
Fig. 3  femur and vessel examples, and 2D slices of the registration score
Fig. 4  success below 2 mm by perturbation tier (capture sweep and exp67) and from XVR's predicted poses (exp67)

Inputs are the sweep's and the control's result archives (pinned by SHA-256), exp67's validated summary and the files of
make_embc2027_revision_figures.py. A far start that both studies ran is counted once, and must agree.
"""
import argparse
import json
import math
from pathlib import Path
import statistics
import zipfile

import numpy as np

from experiments import make_embc2027_revision_figures as rf
from experiments.make_embc2027_pipeline_numbers import (BASE, COLORS, CONTROL, HYBRID, INK, MUTED, NAMES, RULE, SUCCESS_MM,
                                                        make_figure, save, sha256, spread, style, write_lf)

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / 'docs/evidence/2026-12-20-capture-figures.json'
MATCHED = 'spatial-C64-matched'
ARMS = (BASE, MATCHED, CONTROL, HYBRID)
SWEEP = {'bone-capture': 'ed0326b5f7935a7d365d2f6957f86e6f888f814cc995697d8bd41cf4e6ec72cc',
         'vessel-capture-a': 'a14d39a252931b1fb9bc652b86e8d5de9ebcf01e9bbc8adc3b655320a7d9b10c',
         'vessel-capture-b': 'cc22113c8334bf616a90cfd79471c3d2782d5c9442078f11f040e71de567dfd3',
         'vessel-capture-c': '4c7181ac04e58cf94687f710edf9bb7a9e63e3fc3f63d638c3239a345d1b9fa2'}
VESSEL_CONTROL = {'vessel-control-a': '06bbc76c74bcb9af89f8d2a4f08ec9dc88198b3290f69124e148aacfeb389655',
                  'vessel-control-b': '7df04ddcf4ea578e58c76962ce645def5645022e088cb228e152b537df2a9823',
                  'vessel-control-c': '3435a1feb234754db49377af408a1d5be0ecddc3f0512556d91db40e6b5a4701'}
TIERS = {'near': (0.02, 3), 'bounded': (0.10, 8), 'wide': (0.20, 18), 'far': (0.30, 30), 'far-45': (0.45, 45), 'far-60': (0.60, 60)}
COHORTS = {'deepfluoro': ('Pelvis', 6), 'femur': ('Femur', 5), 'ljubljana': ('Vessels', 9)}  # label, specimens
STARTS = {'near': 2, 'bounded': 2, 'wide': 2, 'far': 4, 'far-45': 4, 'far-60': 4}  # per bone specimen; two on vessels
GRID_LIMIT_DEG = 15.0  # of the hybrid's rotation grid; the split there was made after the outcomes were known


def succeeded(row):
    return row['status'] == 'complete' and row['final_mtre_mm'] < SUCCESS_MM


def archive_results(folder, archives):
    """(record, resources) of every full-run result in the pinned archives, as their runs stored them."""
    for name, digest in archives.items():
        found = list((folder / name / 'retrieved').glob('*.zip'))
        if len(found) != 1:
            raise ValueError(f'{name}: {len(found)} archives')
        with zipfile.ZipFile(rf.pinned(found[0], digest)) as z:
            for member in sorted(z.namelist()):
                if member.endswith('/result.json') and 'smoke' not in member:
                    arm = member.rsplit('/', 1)[0]
                    yield json.loads(z.read(member)), json.loads(z.read(f'{arm}-resources.json'))


def sweep_starts(results):
    out = {}
    for record, _ in results:
        dataset, case = ((record['case']['dataset'], record['case']['id']) if 'case' in record
                         else ('ljubljana', f"ljubljana_{record['subject']}"))
        for r in record['rows']:
            start = out.setdefault((dataset, case, r['tier'], r['init_idx']), dict(delta=r['initial_delta'], arms={}))
            if start['delta'] != r['initial_delta'] or record['arm'] in start['arms']:
                raise ValueError(f"{case} {r['tier']} {r['init_idx']}: another pose, or a repeated arm")
            start['arms'][record['arm']] = succeeded(r)
    return out


def range_starts(rows):
    out = {}
    for r in (r for r in rows if r['study'] != 'views'):
        key = r['dataset'], r['case_id'], r['tier'], r['init_idx']
        if key in out:
            raise ValueError(f'{key}: the start appears twice')
        out[key] = dict(delta=r['initial_delta'], arms={a: v['success'] for a, v in r['arms'].items()})
    return out


def merge_starts(sweep, wider):
    """{start: {arm: success}}. A start of both studies counts once per arm; its pose and shared outcomes must agree."""
    merged = {key: dict(v['arms']) for key, v in sweep.items()}
    for key, v in wider.items():
        if key in sweep and (v['delta'] != sweep[key]['delta'] or any(merged[key].get(a, ok) != ok for a, ok in v['arms'].items())):
            raise ValueError(f'{key}: the two studies disagree')
        merged.setdefault(key, {}).update(v['arms'])
    return merged


def tier_table(merged):
    """{dataset: {tier: {arm: (successes, starts)}}}; an arm that did not run in a tier is absent."""
    table = {}
    for (dataset, _, tier, _), arms in merged.items():
        row = table.setdefault(dataset, {}).setdefault(tier, {})
        for arm, ok in arms.items():
            done, n = row.get(arm, (0, 0))
            row[arm] = (done + bool(ok), n + 1)
    return table


def check_starts(merged, cases, planned):
    """Every arm ran exactly its planned starts: the first n of each case, so arms are compared on the same ones."""
    found = {}
    for (dataset, case, tier, init), arms in merged.items():
        for arm in arms:
            found.setdefault((dataset, tier, arm), set()).add((case, init))
    expected = {(dataset, tier, arm): {(case, i + 1) for case in cases[dataset] for i in range(n)}
                for dataset, tiers in planned.items() for tier, arms in tiers.items() for arm, n in arms.items()}
    for key in sorted(found.keys() | expected.keys()):
        if found.get(key) != expected.get(key):
            raise ValueError(f"{' '.join(key)}: not the planned starts")


def planned_starts():
    """{dataset: {tier: {arm: starts per case}}}"""
    out = {}
    for dataset in COHORTS:
        bone = dataset != 'ljubljana'
        for tier, n in STARTS.items():
            arms = {HYBRID: n if bone else 2}
            if tier in ('near', 'bounded', 'wide', 'far'):  # the sweep: two starts per specimen and tier
                arms.update({BASE: 2, **({CONTROL: 2} if bone else {})})
            if tier == 'far' or (bone and tier.startswith('far')):
                arms[MATCHED] = arms[HYBRID]
            out.setdefault(dataset, {})[tier] = arms
    return out


def planned_cases():
    from experiments import exp67_capture_studies as exp67
    out = {d: [] for d in COHORTS}
    for study in ('range', 'vessel-range'):
        for key in exp67.study_cases(study):
            case = exp67.load_study_case(study, key)
            out[case['dataset']].append(case['id'])
    if {d: len(v) for d, v in out.items()} != {d: n for d, (_, n) in COHORTS.items()}:
        raise ValueError('the cohorts differ from the planned ones')
    return out


def check_learned(rows, cases):
    """Both predictions of every planned view, once each, in all three arms."""
    found = sorted((r['case_id'], r['tier']) for r in rows if r['study'] == 'views')
    if found != sorted((c, t) for c in cases for t in ('native', 'fourier')) or any(
            set(r['arms']) != {HYBRID, BASE, MATCHED} for r in rows if r['study'] == 'views'):
        raise ValueError('learned starts: not the planned ones in every arm')


def learned_table(rows):
    """{dataset: {initializer or 'all': {arm: (successes, starts)}}} of the starts predicted by XVR."""
    table = {}
    for r in (r for r in rows if r['study'] == 'views'):
        outcome = {a: v['success'] for a, v in r['arms'].items()}
        outcome['xvr-single-view'] = r['xvr_single_view_mtre_mm'] < SUCCESS_MM
        for part in ('all', r['tier']):
            row = table.setdefault(r['dataset'], {}).setdefault(part, {})
            for arm, ok in outcome.items():
                done, n = row.get(arm, (0, 0))
                row[arm] = (done + bool(ok), n + 1)
    return table


def rotation_split(rows, limit):
    parts = dict(below=[r['ok'] for r in rows if r['rotation_deg'] < limit], above=[r['ok'] for r in rows if r['rotation_deg'] >= limit])
    return {k: (sum(v), len(v)) for k, v in parts.items()}


def start_errors(rows):
    """Rotation angle to the reference of each exp67 start. Its translation would depend on the world origin, so mTRE is kept."""
    from experiments.exp67_capture_studies import load_study_case, start_update, view_case
    out = []
    for r in rows:
        key = r['case_id'].removeprefix('ljubljana_') if r['study'] == 'vessel-range' else r['case_id']
        if r['study'] == 'views' and abs(view_case(key)[1][r['tier']]['init_mtre_mm'] - r['init_mtre_mm']) > rf.POSE_TOLERANCE_MM:
            raise ValueError(f"{key} {r['tier']}: the roster holds another start than the one that was run")
        update = start_update(r['study'], load_study_case(r['study'], key), r['tier'], r['initial_delta'])
        out.append(dict(study=r['study'], dataset=r['dataset'], subject=r['subject'], ok=r['arms'][HYBRID]['success'],
                        final_mm=r['arms'][HYBRID]['mtre_mm'], init_mm=r['init_mtre_mm'],
                        rotation_deg=math.hypot(*update[:3])))
    return out


def vessel_control(results):
    """Successes and paired process wall-clock ratios of the rerun with the DiffDRR control."""
    wall, done, starts, gpu = {}, {}, {}, set()
    for record, resources in results:
        key = record['subject'], record['arm']
        if key in wall or resources['status'] != 'ok':
            raise ValueError(f'{key}: repeated or failed run')
        wall[key], gpu = float(resources['worker_wall_s']), gpu | {record['gpu_name']}
        done[key] = [succeeded(r) for r in record['rows']]
        starts[key] = [(r['tier'], r['init_idx'], r['initial_delta']) for r in record['rows']]
    subjects = sorted({s for s, _ in wall})
    arms = (BASE, CONTROL, HYBRID)
    if len(subjects) != COHORTS['ljubljana'][1] or len(wall) != 3 * len(subjects) or len(gpu) != 1 or any(
            starts[s, a] != starts[s, BASE] or len(starts[s, a]) != 4 for s in subjects for a in arms):
        raise ValueError('vessel control: incomplete cohort, several devices, or different starts')

    def ratio(a, b):
        return spread([wall[s, a] / wall[s, b] for s in subjects])

    return dict(subjects=subjects, device=gpu.pop(), n=4 * len(subjects), success={a: sum(sum(done[s, a]) for s in subjects) for a in arms},
                pipeline_ratio=ratio(BASE, HYBRID), design=ratio(BASE, CONTROL), renderer=ratio(CONTROL, HYBRID))


# Figures --------------------------------------------------------------------------------------------------------------

LINES = {BASE: (NAMES[BASE], COLORS[BASE], 'o', '-', COLORS[BASE]), MATCHED: ('Spatial search, wider cloud', COLORS[BASE], 'o', (0, (3, 1.5)), 'white'),
         CONTROL: (NAMES[CONTROL], COLORS[CONTROL], '^', '-', COLORS[CONTROL]), HYBRID: (NAMES[HYBRID], COLORS[HYBRID], 's', '-', COLORS[HYBRID])}


def draw_capture(plt, table, learned, path):
    """Success by perturbation tier, and detached on the right the starts predicted by XVR."""
    fig, axs = plt.subplots(1, 3, figsize=(7.16, 1.62), sharey=True, layout='constrained', width_ratios=(8, 8, 6))
    handles, tiers = {}, list(TIERS)
    for ax, (dataset, (label, _)) in zip(axs, COHORTS.items()):
        ax.axhline(100, color=RULE, lw=0.5, zorder=0)
        for k, arm in enumerate(ARMS):
            name, color, mark, dash, face = LINES[arm]
            points = [(i, table[dataset][t][arm]) for i, t in enumerate(tiers) if arm in table[dataset][t]]
            if not points:
                continue
            shift = 0.15 * (k - 1.5)  # ties are drawn side by side
            kw = dict(marker=mark, ms=4.6, color=color, mfc=face, mec=color if face == 'white' else 'white',
                      mew=1.0 if face == 'white' else 0.6, clip_on=False, zorder=3 + (arm == CONTROL))
            handles[arm], = ax.plot([i + shift for i, _ in points], [100 * s / n for _, (s, n) in points], lw=1.3, ls=dash, label=name, **kw)
            if dataset in learned and arm in learned[dataset]['all']:
                s, n = learned[dataset]['all'][arm]
                ax.plot(6.75, 100 * s / n, ls='none', **kw)
                ax.text(6.98, 100 * s / n, f'{s}/{n}', va='center', fontsize=6.5)
        ticks = [(i, f'{math.degrees(rad):.0f}°\n{mm} mm' if i == 0 else f'{math.degrees(rad):.0f}°\n{mm}') for i, (rad, mm) in enumerate(TIERS.values())]
        if dataset in learned:
            ticks.append((6.95, 'XVR\npose'))
            ax.axvline(6.1, color=RULE, lw=0.8)
        ax.set_xticks(*zip(*ticks))
        ax.set(xlim=(-0.35, 7.9 if dataset in learned else 5.35), ylim=(0, 104))
        ax.set_yticks([0, 50, 100])
        ax.grid(axis='y', lw=0.5, color=RULE)
        ax.set_axisbelow(True)
        ax.set_title(label, fontsize=8, fontweight='bold')
    axs[0].set_ylabel(f'Starts below\n{SUCCESS_MM:g} mm (%)')
    fig.supxlabel('Perturbation limit per axis (rotation, translation)', fontsize=7.5)
    fig.legend([handles[a] for a in ARMS], [LINES[a][0] for a in ARMS], loc='outside upper center', ncols=4, frameon=False, columnspacing=1.6)
    save(fig, path)
    plt.close(fig)


def draw_companion(plt, examples, slices, path):
    """One row: femur and vessel examples as projected reference geometry, then the score slices."""
    s = rf.Sheet(plt, 7.16, 1.30)
    side, top, x = 0.76, 0.34, 0.02
    for k, (label, dense, reference, columns) in enumerate(examples):
        every = np.vstack([reference] + [c[2] for c in columns])
        centre, half = (every.max(0) + every.min(0)) / 2, 0.56 * np.ptp(every, axis=0).max()
        s.title(x, 0.02, 'ab'[k], label)
        for name, color, xy, error in columns:
            ax = s.axes(x, top, side, side)
            if dense:
                ax.scatter(*reference.T, s=0.7, color='#a8a8a8', linewidths=0)
                ax.scatter(*xy.T, s=0.35, color=color, linewidths=0)
            else:
                rf.landmark_offsets(ax, reference, xy, color, 5, 0.6, MUTED)
            ax.set(xlim=(centre[0] - half, centre[0] + half), ylim=(centre[1] + half, centre[1] - half), xticks=[], yticks=[])
            ax.spines[:].set(visible=True, color=RULE)
            s.text(x + side / 2, top - 0.03, {NAMES[HYBRID]: 'Fourier-first'}.get(name, name), ha='center', va='bottom', fontsize=7)
            s.text(x + side / 2, top + side + 0.03, f'{error:.1f} mm', ha='center', fontsize=7, fontweight='bold', color=color)
            x += side + 0.03
        x += 0.07
    ramp = plt.matplotlib.colors.LinearSegmentedColormap.from_list('score', ['#f3f7fd', '#9cc3f2', COLORS[BASE], '#123f73'])
    mm, deg = np.meshgrid(rf.SLICE_MM, rf.SLICE_DEG)
    s.title(x, 0.02, 'c', 'Final score near the manual pose')
    x += 0.30
    for k, (label, grid) in enumerate(slices):
        ax = s.axes(x, top, 0.86, 0.62)
        ax.contourf(mm, deg, grid, 10, cmap=ramp)
        if grid.max() > 0:
            ax.contour(mm, deg, grid, [0], colors=INK, linewidths=0.9)
        ax.plot(0, 0, 'o', ms=4.2, mfc='white', mec=INK, mew=0.9)
        ax.set_xticks([-4, 0, 4])
        ax.set_yticks([-4, 0, 4], ['−4', '0', '4'] if k == 0 else [])
        ax.tick_params(labelsize=7, pad=1.5)
        s.text(x + 0.43, top - 0.03, label, ha='center', va='bottom', fontsize=7)
        x += 0.95
    s.text(x - 0.99, top + 0.62 + 0.18, 'Depth offset (mm)', ha='center', fontsize=7)
    s.text(x - 2.17, top + 0.31, 'Tilt (°)', rotation=90, ha='center', va='center', fontsize=7)
    save(s.fig, path)
    plt.close(s.fig)


# Macros ---------------------------------------------------------------------------------------------------------------

def pair(v):
    return f'{v[0]}/{v[1]}'


def add(values):
    return tuple(map(sum, zip(*values)))


def span(values, digits=0):
    return f'{min(values):.{digits}f}--{max(values):.{digits}f}'


def macros(table, learned, control, errors):
    """Counts quoted in the text: `Low` is near to far, `Mid` far-45, `Top` far-60, `Box` the starts that the wider-box search ran."""
    m = dict(CapAllLowH=pair(add([table[d][k][HYBRID] for d in table for k in ('near', 'bounded', 'wide', 'far')])),
             CapAllMidH=pair(add([table[d]['far-45'][HYBRID] for d in table])),
             CapAllTopH=pair(add([table[d]['far-60'][HYBRID] for d in table])))
    for dataset, name in (('deepfluoro', 'Pelvis'), ('femur', 'Femur'), ('ljubljana', 'Vessel')):
        t = table[dataset]
        low, wide = ('near', 'bounded', 'wide', 'far'), [k for k in ('far', 'far-45', 'far-60') if MATCHED in t[k]]
        m[f'Cap{name}LowH'] = pair(add([t[k][HYBRID] for k in low]))
        m[f'Cap{name}LowC'] = pair(add([t[k][BASE] for k in low]))
        if dataset != 'ljubljana':
            m[f'Cap{name}LowCtl'] = pair(add([t[k][CONTROL] for k in low]))
        m[f'Cap{name}MidH'], m[f'Cap{name}TopH'] = pair(t['far-45'][HYBRID]), pair(t['far-60'][HYBRID])
        m[f'Cap{name}BoxH'], m[f'Cap{name}BoxM'] = (pair(add([t[k][a] for k in wide])) for a in (HYBRID, MATCHED))
        if dataset in learned:
            v = learned[dataset]
            for key, arm in (('H', HYBRID), ('C', BASE), ('M', MATCHED), ('X', 'xvr-single-view')):
                m[f'Learn{name}{key}'] = pair(v['all'][arm])
            if v['native'][HYBRID] != v['fourier'][HYBRID]:
                raise ValueError(f'{dataset}: the two initializers differ, and the text says they do not')
            m[f'Learn{name}Each'] = pair(v['native'][HYBRID])
    for key, arm in (('H', HYBRID), ('C', BASE), ('M', MATCHED), ('X', 'xvr-single-view')):
        m[f'LearnAll{key}'] = pair(add([learned[d]['all'][arm] for d in learned]))
    split = rotation_split(errors, GRID_LIMIT_DEG)
    m['RotBelow'], m['RotAbove'] = (pair(split[k]) for k in ('below', 'above'))
    lost = [e for e in errors if e['study'] == 'views' and not e['ok']]
    if {(e['dataset'], e['subject']) for e in lost} != {('femur', 'subject04')}:
        raise ValueError('learned starts: the failures are not those of Femur04 alone')
    others = [e for e in errors if e['study'] == 'views' and e['dataset'] == 'femur' and e['subject'] != 'subject04']
    m.update(LearnLost=str(len(lost)), LearnLostRot=span([e['rotation_deg'] for e in lost]), LearnLostInit=span([e['init_mm'] for e in lost]),
             LearnLostFar=str(sum(e['final_mm'] > 10 for e in lost)), LearnLostNear=span([e['final_mm'] for e in lost if e['final_mm'] <= 10], 1),
             LearnOthers=pair((sum(e['ok'] for e in others), len(others))))
    m.update(VCtlC=pair((control['success'][BASE], control['n'])), VCtlH=pair((control['success'][HYBRID], control['n'])),
             VCtlR=pair((control['success'][CONTROL], control['n'])), **{f'VCtl{name}{suffix}': text for name, key in (('Speed', 'pipeline_ratio'), ('Design', 'design'), ('Renderer', 'renderer'))
                for suffix, text in (('', f"{control[key]['median']:.1f}"), ('Range', span(control[key]['values'], 1)))})
    return m


def paired_losses(merged, rows):
    """Starts that a spatial arm, or XVR's own single-view refinement, recovers and the Fourier-first search does not."""
    every = list(merged.values()) + [{**{a: v['success'] for a, v in r['arms'].items()}, 'xvr': r['xvr_single_view_mtre_mm'] < SUCCESS_MM}
                                     for r in rows if r['study'] == 'views']
    return sum(not s[HYBRID] and any(ok for a, ok in s.items() if a != HYBRID) for s in every)


def run(args):
    from experiments.exp67_capture_studies import study_cases
    numbers = json.loads(rf.NUMBERS.read_text(encoding='utf-8'))
    summary = json.loads(args.summary.read_text(encoding='utf-8'))
    if summary['missing']:
        raise ValueError(f"exp67 summary lacks {len(summary['missing'])} cases")
    rows = summary['rows']
    merged = merge_starts(sweep_starts(archive_results(args.sweep_root, SWEEP)), range_starts(rows))
    table, learned, errors = tier_table(merged), learned_table(rows), start_errors(rows)
    check_starts(merged, planned_cases(), planned_starts())
    check_learned(rows, study_cases('views'))
    losses = paired_losses(merged, rows)
    if losses:
        raise ValueError(f'the hybrid lost {losses} starts that another method recovered, and the text says none')
    control = vessel_control(archive_results(args.sweep_root, VESSEL_CONTROL))
    if control['device'] != numbers['bone']['gpu']:
        raise ValueError('bone and vessel times come from different GPU models')
    m = macros(table, learned, control, errors)

    plt, figures = style(), args.out_dir / 'figures'
    make_figure(numbers['bone'], control, figures / 'fig2_pipeline.pdf')
    draw_capture(plt, table, learned, figures / 'fig4_capture_range.pdf')
    exp66, vessel_zips = rf.example_archives(args, numbers)
    examples, slices = rf.companion_content(args, exp66, vessel_zips)
    draw_companion(plt, [drawn for drawn, _ in examples], slices, figures / 'fig3_examples_score.pdf')

    write_lf(args.evidence, json.dumps(dict(
        schema='DFVR-EMBC-CAPTURE-FIGURES-1', inputs=dict(numbers=sha256(rf.NUMBERS), exp67_summary=sha256(args.summary), **SWEEP, **VESSEL_CONTROL),
        tiers=TIERS, capture=table, learned=learned, vessel_control=control, other_only_successes=losses,
        rotation=dict(limit_deg=GRID_LIMIT_DEG, note='split made after the outcomes were known; exp67 starts only',
                      **rotation_split(errors, GRID_LIMIT_DEG),
                      median_start_mtre_mm={k: statistics.median(e['init_mm'] for e in errors if (e['rotation_deg'] < GRID_LIMIT_DEG) == (k == 'below'))
                                            for k in ('below', 'above')},
                      cohorts={f'{s}/{d}': rotation_split([e for e in errors if (e['study'], e['dataset']) == (s, d)], GRID_LIMIT_DEG)
                               for s, d in sorted({(e['study'], e['dataset']) for e in errors})}),
        femur_final_median_mm=statistics.median(e['final_mm'] for e in errors if e['dataset'] == 'femur' and e['ok']),
        fig3=dict(examples={drawn[0]: offsets for drawn, offsets in examples}, best_sample={k: rf.best_sample(g) for k, g in slices}),
        macros=m), indent=1) + '\n')
    lines = ['% Generated by experiments/make_embc2027_capture_figures.py; do not edit by hand.']
    write_lf(args.out_dir / 'capture_numbers.tex', '\n'.join(lines + [f'\\newcommand{{\\{k}}}{{{v}}}' for k, v in m.items()]) + '\n')
    return m


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--summary', type=Path, required=True, help='exp67 summary.json, aggregated from both launches')
    p.add_argument('--sweep-root', type=Path, required=True, help='folder with <run>/retrieved/<archive>.zip of sweep and vessel control')
    p.add_argument('--exp66', type=Path, required=True, help='exp66 bone results zip')
    p.add_argument('--vessel-root', type=Path, required=True, help='folder of the vessel evidence archives')
    p.add_argument('--loss-root', type=Path, required=True, help='folder of the native loss-landscape runs')
    p.add_argument('--cache', type=Path, required=True, help='folder for the public landmark and pose files')
    p.add_argument('--out-dir', type=Path, required=True)
    p.add_argument('--evidence', type=Path, default=EVIDENCE)
    for k, v in run(p.parse_args()).items():
        print(f'{k:18} {v}')


if __name__ == '__main__':
    main()
