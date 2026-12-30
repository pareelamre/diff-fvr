"""Draw the learning-centred EMBC 2027 figures and write their macros.

Fig. 1  XVR training with PoU-FVR, contrast caching, pose-gradient check
Fig. 2  cost of a training update, training pose error against time, predicted poses on the acquired views
Fig. 3  biplanar registration from XVR's predicted poses (exp67)

The related Array manuscript evaluates pelvic starts around the reference pose, and one learned-start pair is identical to one
of its pairs. This paper reports neither: that pair leaves every learned-start count, and the reference starts are femur and
vessels only. Training logs come from the exp64 and exp65 archives, pinned by SHA-256, and only from the runs behind the
summaries. Femur04 comes from its repeat with the right X-ray conversion (exp71), in every learned result. exp67's plan forbids
reporting its times, so none are written. The runs trained in PyTorch's reproducibility mode, which slows XVR's own renderer, so the
time of an update comes from exp77, which timed the same three networks without it.

  D=outputs/refinement-budget-20261205/femur04-repeat
  python -m experiments.make_embc2027_learning_figures --summary $D/final/exp67-summary.json \
      --views-zip outputs/exp67-20261219/views/exp67-results.zip --exp66 outputs/bone-pipeline-t4-20261215/kaggle/exp66-results.zip \
      --stage stages.npz --cache CACHE --out-dir OUT
"""
import argparse
import itertools
import json
import math
from pathlib import Path
import statistics
import zipfile

import numpy as np

from experiments import make_embc2027_capture_figures as cf
from experiments import make_embc2027_revision_figures as rf
from experiments.exp67_capture_studies import text_digest, use_roster
from experiments.exp71_femur04_repeat import PATIENT, ROSTER, RUNS, is_patient
from experiments.make_embc2027_pipeline_numbers import BASE, COLORS, HYBRID, INK, MUTED, RULE, SUCCESS_MM, save, sha256, style, write_lf

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / 'docs/evidence/2026-12-30-learning-figures.json'
REFERENCE = ROOT / 'docs/evidence/2026-12-22-learning-figures.json'  # published counts of the starts around the reference pose
MATCHED, XVR = cf.MATCHED, 'xvr-single-view'
SHARED_WITH_ARRAY = 'deepfluoro_subject03_010-016'
STAGE = '292d040d'  # digest prefix of the archived example renders; the full digest is in the 2026-12-19 evidence
# updates: the summary, and the archives that hold the runs behind it
BUDGETS = {500: ('femur04-repeat/final/exp64/summary.json', {
               'nine-patients/kaggle-a/exp64-results.zip': '3104746e54f5be98eb53a2297ebba02f397ce0049f5f8f03a8ed8eb966f0203b',
               'nine-patients/kaggle-b/exp64-results.zip': 'b81625aaee8dbded3fc738031b07a78779460aa997b806557fb0fd50ae4c5b31',
               'nine-patients/kaggle-b-attempt3/exp64-results.zip': '288faa4946b19cfb5ddb9845a4aa75d2db8b89fd9a1c39041dd6834e4c14bb67',
               'femur04-repeat/colab/short-results.zip': '5016640c9b833046354d093561b50f3fc08244692067faf51cf8dc3232cdadbb'}),
           2000: ('femur04-repeat/final/exp65/summary.json', {
               'nine-patients-2000/kaggle-a/exp65-results.zip': '7d1985d0e48eb7d03b9efc2cb0b2e040651d418a12583fcf07dc472959552cc0',
               'nine-patients-2000/colab-b/exp65-results.zip': '6d454cb37936d014bb2842f0d8aedec292e3822d7fc61af52c87fb7c50f27e5c',
               'femur04-repeat/colab/long-results.zip': '2ddd99df853fb483d5a8ff7920b6f8a9b22feb44c67e7b3efb155a611573531d'})}
VIEWS = 'femur04-repeat/colab/views-results.zip', '7d92efd0193d700c2413f62a681675705c6b93fa15a6dc35878b892ccff35a4a'
TRAINERS = {'native': 'cached', 'fourier': 'fourier2'}  # initializer: arm name of the training worker
SEGMENTS = ('target', 'network', 'prediction', 'rest')
TIMES, SCHEMA77 = 'training-times/final/summary.json', 'DFVR-EXP77-TRAINING-TIME-1'  # exp77, under --training-root
SKIP = 10  # updates left out of the cost, as in the runs' own steady_step_s
WINDOW = 50  # updates in the running median of the training pose error
POSE_WEIGHT = 0.01
EDGES = (0, 20, 40, 80, np.inf)  # mm of initial mTRE; chosen after the outcomes were known
LIMITS = (1.3, 300)  # mm, axes of the predicted poses
TEXT = {BASE: '#1a62b8', HYBRID: '#b8480c'}  # darker shades of COLORS, readable as small text
METHODS = (XVR, BASE, MATCHED, HYBRID)
GRADIENT_NOTE = ('Rotation gradients', 'of the image loss', 'disagree (femur,', 'median cosine)')
LINES = {**cf.LINES, HYBRID: ('Fourier-first search', *cf.LINES[HYBRID][1:]), XVR: ("XVR's own refinement (one view)", MUTED, 'D', '-', MUTED)}


# Training runs --------------------------------------------------------------------------------------------------------

def read_log(z, folder):
    rows = [json.loads(line) for line in z.read(f'{folder}/training.jsonl').splitlines()]
    if [r['step'] for r in rows] != list(range(1, len(rows) + 1)):
        raise ValueError(f'{folder}: updates missing or repeated')
    column = {k: np.array([r['metrics'][k] for r in rows]) for k in ('dgeo', 'mncc', 'loss', 'kept')}
    full = column['kept'] == 1  # XVR leaves blank samples out of the loss, but not out of the logged terms
    if np.abs(1 - column['mncc'] + POSE_WEIGHT * column['dgeo'] - column['loss'])[full].max() > 1e-3:
        raise ValueError(f'{folder}: the loss is not 1 - NCC + {POSE_WEIGHT} pose error')
    return dict(seconds=np.array([r['seconds'] for r in rows]), pose=column['dgeo'],
                pose_share=np.where(full, POSE_WEIGHT * column['dgeo'] / column['loss'], np.nan),
                **{name: np.array([r['gpu_intervals_s'][k] for r in rows]) for name, k in
                   (('target', 'target'), ('network', 'model'), ('prediction', 'prediction'))})


def read_runs(path):
    """Every complete full training run of an archive, with the errors of its predictions on the acquired views."""
    with zipfile.ZipFile(path) as z:
        for member in z.namelist():
            if not (member.startswith('full/') and member.endswith('/training/training.json')):
                continue
            record, folder = json.loads(z.read(member)), member.rsplit('/', 1)[0]
            jobs, arms = {j['arm']: j for j in record['jobs']}, {}
            for name, worker in TRAINERS.items():
                job = jobs[worker]
                if job['status'] != 'complete':
                    raise ValueError(f"{member}: {worker} is {job['status']}")
                end = json.loads(z.read(f"{folder}/{job['name']}/completed-loop.json"))
                arms[name] = dict(training_s=job['training_s'], samples=end['pose_contrast_sha256'], held_out_mm=job['synthetic_median_mm'],
                                  starts={v['view']: v['mtre_mm'] for v in job['acquired']}, log=read_log(z, f"{folder}/{job['name']}"))
            yield dict(key=(record['dataset'], record['subject']), source=record['archive_sha256'], arms=arms)


def select_runs(found, reported):
    """{specimen: arms} of the runs behind a published summary: same source archive and the same training times."""
    out = {}
    for key, entry in reported.items():
        match = [r for r in found if r['key'] == key and r['source'] == entry['archive_sha256']
                 and all(math.isclose(r['arms'][a]['training_s'], t, rel_tol=1e-9) for a, t in entry['training_s'].items())]
        if len(match) != 1:
            raise ValueError(f"{' '.join(key)}: {len(match)} runs match the summary")
        out[key] = match[0]['arms']
        if out[key]['native']['samples'] != out[key]['fourier']['samples']:
            raise ValueError(f"{' '.join(key)}: the two networks saw different training samples")
    return out


def load_budget(root, steps):
    name, archives = BUDGETS[steps]
    summary = json.loads((root / name).read_text(encoding='utf-8'))
    found = [r for archive, digest in archives.items() for r in read_runs(rf.pinned(root / archive, digest))]
    runs = select_runs(found, {(p['dataset'], p['subject']): p for p in summary['per_patient']})
    if any(len(a['log']['seconds']) != steps for arms in runs.values() for a in arms.values()):
        raise ValueError(f'a run does not have {steps} updates')
    return runs


def logs(runs, arm):
    return [arms[arm]['log'] for arms in runs.values()]


def update_cost(logs):
    """Median seconds per training update and of its parts: the median over specimens of each specimen's median.

    `rest` is what each update leaves after the three timed parts, so the medians need not sum exactly to `update`.
    """
    parts = [dict(update=log['seconds'], target=log['target'], network=log['network'], prediction=log['prediction'],
                  rest=log['seconds'] - log['target'] - log['network'] - log['prediction']) for log in logs]
    return {name: statistics.median(float(np.median(p[name][SKIP:])) for p in parts) for name in parts[0]}


def training_times(record, runs):
    """exp77's times without the reproducibility mode: {arm: cost of an update} and {arm: seconds per update, in the order of `runs`}."""
    if record.get('schema') != SCHEMA77:
        raise ValueError(f"training times have schema {record.get('schema')!r}")
    if record['formula_within_limit'] is not True or record['keep_claim'] is not True:
        raise ValueError('exp77 did not pass its check of the formula or of the claim')
    for arm, name in TRAINERS.items():
        old = record['budgets']['2000']['old_cost'][name]
        if any(not math.isclose(old[k], v, rel_tol=1e-9) for k, v in update_cost(logs(runs, arm)).items()):
            raise ValueError(f'exp77 compared its {arm} times with other runs')
    return ({arm: {k: record['cost'][name][k] for k in (*SEGMENTS, 'update')} for arm, name in TRAINERS.items()},
            {arm: [record['per_specimen']['/'.join(key)][name]['update'] for key in runs] for arm, name in TRAINERS.items()})


def curve(logs, seconds):
    """Minutes of training against the pose error of the training batches: running median, then quartiles over specimens.

    `seconds` holds each specimen's time per update; the time axis is that of the median specimen.
    """
    kernel = [np.lib.stride_tricks.sliding_window_view(log['pose'], WINDOW) for log in logs]
    error = np.array([np.median(k, axis=1) for k in kernel])
    minutes = statistics.median(seconds) * np.arange(WINDOW, len(logs[0]['pose']) + 1) / 60
    low, mid, high = np.percentile(error, [25, 50, 75], axis=0)
    return minutes, mid, low, high


def pose_share(runs):
    """Percent of the training loss that is the pose term: median over the runs, for the first and the last 100 updates."""
    share = [log['pose_share'] for arm in TRAINERS for log in logs(runs, arm)]
    return tuple(100 * statistics.median(float(np.nanmedian(s[part])) for s in share) for part in (slice(0, 100), slice(-100, None)))


def gate(native):
    """{dataset: median (rotation, translation) cosine} between the two renderers' gradients, in the configuration used for training."""
    out = {}
    for d in native['datasets']:
        rows = next(c['rows'] for c in d['qualification']['configurations'] if (c['blocks'], c['precision']) == (2, 'float32'))
        if len(rows) != rf.PROBES:
            raise ValueError(f"gate: {len(rows)} {d['dataset']} probes instead of {rf.PROBES}")
        out[d['dataset']] = tuple(float(np.median([r[f'{part}_cosine'] for r in rows])) for part in ('rotation', 'translation'))
    return out


def view_starts(runs):
    out = {}
    for (dataset, subject), arms in runs.items():
        native, fourier = (arms[a]['starts'] for a in ('native', 'fourier'))
        if native.keys() != fourier.keys():
            raise ValueError(f'{dataset} {subject}: the networks were run on different views')
        out.update({(dataset, subject, view): (native[view], fourier[view]) for view in native})
    return out


def closer(starts):
    """Views, and specimens by their median, on which the Fourier-trained network predicts the closer pose."""
    groups = [[v for _, v in part] for _, part in itertools.groupby(sorted(starts.items()), key=lambda item: item[0][:2])]
    medians = [tuple(statistics.median(v[i] for v in g) for i in (0, 1)) for g in groups]
    return dict(views=(sum(f < n for n, f in starts.values()), len(starts)), specimens=(sum(f < n for n, f in medians), len(medians)),
                median=tuple(statistics.median(v[i] for v in starts.values()) for i in (0, 1)))


# Learned starts -------------------------------------------------------------------------------------------------------

def without_shared(rows):
    """The learned starts without the pair that the Array manuscript also evaluates."""
    shared = sorted(r['tier'] for r in rows if r['case_id'] == SHARED_WITH_ARRAY)
    if shared != ['fourier', 'native']:
        raise ValueError(f'{SHARED_WITH_ARRAY}: starts {shared} instead of one per initializer')
    return [r for r in rows if r['case_id'] != SHARED_WITH_ARRAY]


def outcomes(row):
    return {**{a: v['success'] for a, v in row['arms'].items()}, XVR: row['xvr_single_view_mtre_mm'] < SUCCESS_MM}


def error_bins(rows, edges=EDGES):
    """Successes of every method by the initial mTRE of XVR's prediction."""
    bins = [dict(low=lo, high=hi, n=0, success=dict.fromkeys(METHODS, 0)) for lo, hi in zip(edges, edges[1:])]
    for r in rows:
        b = next((b for b in bins if b['low'] <= r['init_mtre_mm'] < b['high']), None)
        if b is None:
            raise ValueError(f"{r['case_id']}: initial error {r['init_mtre_mm']} mm lies outside the bins")
        b['n'] += 1
        for method, ok in outcomes(r).items():
            b['success'][method] += bool(ok)
    return bins


# Figures --------------------------------------------------------------------------------------------------------------

def draw_training(plt, s, stage):
    """Fig. 1(a): one training update; only the render of the predicted pose changes."""
    s.title(0.02, 0.02, 'a', 'Training: PoU-FVR replaces only the render of the predicted pose')
    top, side = 0.42, 0.72
    middle = top + side / 2
    for x, image, label, color, renderer in ((1.33, stage['drr_reference'], 'Target', COLORS[BASE], 'Native renderer'),
                                             (4.25, stage['contrast'][0], 'Prediction', COLORS[HYBRID], 'PoU-FVR')):
        ax = s.axes(x, top, side, side)
        lo, hi = np.percentile(image, [1, 99.5])
        ax.imshow(image, cmap='gray', vmin=lo, vmax=hi, aspect='auto')
        ax.axis('off')
        s.text(x + side / 2, top - 0.03, label, ha='center', va='bottom', fontweight='bold')
        s.bg.plot([x, x + side], [top + side + 0.05] * 2, color=color, lw=2.2, solid_capstyle='butt')
        s.text(x + side / 2, top + side + 0.09, renderer, ha='center', fontsize=7, color=MUTED)
    for k, line in enumerate(('Random pose $\\theta$', 'and contrast $c$')):
        s.text(0.55, middle - 0.13 + 0.14 * k, line, ha='center')
    for k, height in enumerate((0.60, 0.46, 0.32, 0.20)):  # the network
        s.bg.add_patch(plt.Rectangle((2.45 + 0.13 * k, middle - height / 2), 0.09, height, facecolor='#e4e4e4', edgecolor=MUTED, linewidth=0.7))
    s.text(2.69, top - 0.03, 'XVR network', ha='center', va='bottom', fontweight='bold')
    for k, line in enumerate(('Predicted', 'pose $\\hat\\theta$')):
        s.text(3.55, middle - 0.13 + 0.14 * k, line, ha='center')
    s.text(6.32, top - 0.03, 'Loss', ha='center', va='bottom', fontweight='bold')
    for k, line in enumerate((r'$1-\mathrm{NCC}$(target, prediction)', r'$+\;0.01\;d(\theta,\hat\theta)$')):
        s.text(6.32, middle - 0.15 + 0.17 * k, line, ha='center')
    for x0, x1 in ((1.05, 1.28), (2.10, 2.39), (2.99, 3.22), (3.88, 4.20), (5.02, 5.50)):
        s.arrow(x0, x1, middle)
    low = top + side + 0.33  # the gradient path
    s.bg.plot([6.32, 6.32, 2.69], [middle + 0.24, low, low], color=MUTED, lw=0.9, ls=(0, (3, 2)))
    s.bg.annotate('', xy=(2.69, middle + 0.34), xytext=(2.69, low), arrowprops=dict(arrowstyle='-|>', color=MUTED, lw=0.9, shrinkA=0, shrinkB=0,
                                                                                    mutation_scale=8))
    s.text(5.42, low - 0.03, 'Image gradient: approximate', ha='center', va='bottom', fontsize=7)
    s.text(3.45, low - 0.03, 'Pose gradient: exact', ha='center', va='bottom', fontsize=7)


def draw_method(plt, stage, row, points, cosine, path):
    """Fig. 1: both uses of the Fourier renderer, training and registration, above the contrast bases and the gradient check."""
    s, middle, low = rf.Sheet(plt, 7.16, 4.42), 1.55, 3.36
    draw_training(plt, s, stage)
    rf.draw_pipeline(plt, s, stage['xray'], row, points, middle, 'b', 'Registration: Fourier-first search, shown on a pelvic development start')
    rf.draw_caching(s, stage, low, 'c', formula=False)
    rf.draw_gradients(s, cosine, low, GRADIENT_NOTE, 'd')
    for y in (middle - 0.03, low - 0.05):
        s.bg.plot([0.02, 7.14], [y] * 2, color=RULE, lw=0.6)
    s.bg.plot([5.25] * 2, [low, 4.40], color=RULE, lw=0.6)
    save(s.fig, path)
    plt.close(s.fig)


def draw_predictions(ax, starts):
    """Fig. 2(c): the error of both networks on every view, in the color of the network that is closer."""
    if any(n == f for n, f in starts.values()):
        raise ValueError('a view on which both networks are equally close has no color')
    ax.plot(LIMITS, LIMITS, color=MUTED, lw=0.7, zorder=0)
    for dataset, mark, label in (('deepfluoro', 'o', 'Pelvis'), ('femur', '^', 'Femur')):
        for color, wins in ((COLORS[BASE], lambda n, f: n < f), (COLORS[HYBRID], lambda n, f: f < n)):
            xy = np.array([v for key, v in starts.items() if key[0] == dataset and wins(*v)]).reshape(-1, 2)
            if xy.size and (xy.min() < LIMITS[0] or xy.max() > LIMITS[1]):
                raise ValueError(f'{dataset}: a predicted pose lies outside the axes')
            ax.plot(*xy.T, mark, ms=3.0, color=color, mfc=color if mark == 'o' else 'white', mec=color if mark == '^' else 'white', mew=0.7 if mark == '^' else 0.3, ls='none')
        ax.plot([], [], mark, ms=3.0, mfc=MUTED if mark == 'o' else 'white', mec=MUTED, mew=0.6, ls='none', label=label)
    count, total = closer(starts)['views']
    ax.text(0.03, 0.97, f'Native closer:\n{total - count} of {total}', transform=ax.transAxes, ha='left', va='top', fontsize=6.5, linespacing=1.05, color=TEXT[BASE])
    ax.text(1.0, 0.285, f'PoU-FVR\ncloser:\n{count} of {total}', transform=ax.transAxes, ha='right', va='top', fontsize=6.5, linespacing=1.05, color=TEXT[HYBRID])
    ax.set(xscale='log', yscale='log', xlim=LIMITS, ylim=LIMITS, aspect='equal')
    ax.set_xlabel('Native-trained (mm)', color=TEXT[BASE])
    ax.set_ylabel('PoU-FVR-trained (mm)', color=TEXT[HYBRID])
    for axis in (ax.set_xticks, ax.set_yticks):
        axis([2, 10, 50, 200], ['2', '10', '50', '200'])
    ax.minorticks_off()
    ax.legend(frameon=False, fontsize=6.5, loc='upper left', bbox_to_anchor=(0, 0.79), handletextpad=0.1, borderpad=0, borderaxespad=0.1, labelspacing=0.2)


def draw_results(plt, cost, curves, starts, path):
    """Fig. 2: cost of an update, pose error against training time, and predicted poses on the acquired views."""
    fig, (left, mid, right) = plt.subplots(1, 3, figsize=(7.16, 1.72), layout='constrained', width_ratios=(1.35, 1.15, 0.85))
    arms = dict(native=('Native', COLORS[BASE]), fourier=('PoU-FVR', COLORS[HYBRID]))
    scale = 1.03 * max(1000 * sum(c[part] for part in SEGMENTS) for c in cost.values())
    names = dict(target='Target\nrender', network=None, prediction='Predicted-\npose render', rest='Backward,\nother')
    for y, (arm, (_, color)) in enumerate(arms.items()):
        x, fill = 0.0, dict(target='#b9d5f5', network='#8f8f8f', prediction=color, rest='#dcdcdc')
        for part in SEGMENTS:
            ms = 1000 * cost[arm][part]
            left.barh(y, ms, left=x, height=0.5, color=fill[part], edgecolor='white', linewidth=0.8)
            if ms > 0.1 * scale:
                left.text(x + ms / 2, y, f'{ms:.0f}', ha='center', va='center', fontsize=7, color='white' if (arm, part) == ('native', 'prediction') else INK)
            elif part == 'prediction':
                left.annotate(f'{ms:.0f}', (x + ms / 2, y - 0.25), xytext=(x + ms / 2, y - 0.38), ha='center', va='bottom', fontsize=7,
                              arrowprops=dict(arrowstyle='-', color=MUTED, lw=0.6, shrinkA=0, shrinkB=0))
            if arm == 'native' and names[part]:
                left.text(x + ms / 2, y - 0.32, names[part], ha='center', va='bottom', fontsize=6.5, linespacing=0.95)
            x += ms
    left.set_yticks(range(2), [name for name, _ in arms.values()])
    left.set(ylim=(1.45, -1.0), xlim=(0, scale), xlabel='Time per training update (ms)')
    left.tick_params(axis='y', length=0)
    left.spines['left'].set_visible(False)
    for arm, (name, color) in arms.items():
        minutes, middle, low, high = curves[arm]
        mid.fill_between(minutes, low, high, color=color, alpha=0.18, lw=0)
        mid.plot(minutes, middle, color=color, lw=1.4)
        mid.plot(minutes[-1], middle[-1], 'o', ms=4.5, color=color, mec='white', mew=0.6, clip_on=False)
        mid.annotate(f'{name}, {minutes[-1]:.0f} min', (minutes[-1], middle[-1]), xytext=(6, -8), textcoords='offset points', ha='right', va='top', fontsize=7)
    mid.set_yscale('log')
    mid.set(xlabel='Training time (min)', ylabel='Training pose error (mm)', xlim=(0, 1.13 * max(c[0][-1] for c in curves.values())), ylim=(28, 420))
    mid.xaxis.set_major_locator(plt.MaxNLocator(5, integer=True))
    mid.set_yticks([30, 50, 100, 200, 400], ['30', '50', '100', '200', '400'])
    mid.minorticks_off()
    draw_predictions(right, starts)
    for ax, letter, title in ((left, 'a', 'Cost of one update'), (mid, 'b', 'Same samples, less time'), (right, 'c', 'Predicted poses')):
        ax.set_title(f'({letter}) {title}', fontsize=8.5, fontweight='bold', loc='left')
    save(fig, path)
    plt.close(fig)


def draw_registration(plt, cohorts, path):
    """Fig. 3: success by the initial error of XVR's prediction."""
    s = rf.Sheet(plt, 3.45, 1.66)
    handles = {}
    for k, (label, bins) in enumerate(cohorts.items()):
        x, width = 0.46 + 1.53 * k, 1.42
        ax = s.axes(x, 0.50, width, 0.74)
        for j, method in enumerate(METHODS):
            name, color, mark, dash, face = LINES[method]
            points = [(i + 0.10 * (j - 1.5), 100 * b['success'][method] / b['n']) for i, b in enumerate(bins) if b['n']]
            handles[method], = ax.plot(*zip(*points), marker=mark, ms=4.2 if method != XVR else 3.4, lw=1.2, ls=dash, color=color, mfc=face,
                                       mec=color if face == 'white' else 'white', mew=0.9 if face == 'white' else 0.5, clip_on=False, label=name,
                                       zorder=3 + (method == HYBRID))
        ax.set_xticks(range(len(bins)), [(f"{b['low']}–{b['high']}" if np.isfinite(b['high']) else f"≥{b['low']}") + f"\nn={b['n']}" for b in bins])
        ax.set(xlim=(-0.35, len(bins) - 0.65), ylim=(0, 104))
        ax.set_yticks([0, 50, 100], ['0', '50', '100'] if k == 0 else [])
        ax.tick_params(labelsize=7, pad=1.5)
        ax.grid(axis='y', lw=0.5, color=RULE)
        ax.set_axisbelow(True)
        s.text(x + width / 2, 0.47, label, ha='center', va='bottom', fontsize=7.5, fontweight='bold')
    s.text(0.08, 0.87, 'Below 2 mm (%)', rotation=90, ha='center', va='center', fontsize=7)
    s.text(1.93, 1.53, 'mTRE of the predicted pose (mm)', ha='center', fontsize=7)
    s.fig.legend(handles.values(), [LINES[m][0] for m in handles], loc='upper right', bbox_to_anchor=(1.0, 1.0), ncols=2, frameon=False,
                 fontsize=6.5, columnspacing=1.0, handlelength=2.0, handletextpad=0.4, labelspacing=0.15, borderpad=0.1)
    save(s.fig, path)
    plt.close(s.fig)


# Macros ---------------------------------------------------------------------------------------------------------------

def learned_macros(rows):
    table, m = cf.learned_table(rows), {}
    for key, arm in (('H', HYBRID), ('C', BASE), ('M', MATCHED), ('X', XVR)):
        m[f'Learn{key}'] = cf.pair(cf.add([table[d]['all'][arm] for d in table]))
        for dataset, name in (('deepfluoro', 'Pelvis'), ('femur', 'Femur')):
            m[f'Learn{name}{key}'] = cf.pair(table[dataset]['all'][arm])
            for initializer in TRAINERS:
                m[f'Learn{name}{initializer.capitalize()}{key}'] = cf.pair(table[dataset][initializer][arm])
    m['LearnN'] = str(len(rows))
    return m


def reference_macros(table):
    """Femur and vessel starts around the reference pose; the pelvic ones stay with the Array manuscript."""
    low, m = ('near', 'bounded', 'wide', 'far'), {}
    for dataset, name in (('femur', 'Femur'), ('ljubljana', 'Vessel')):
        t = table[dataset]
        m[f'Cap{name}LowH'], m[f'Cap{name}LowC'] = (cf.pair(cf.add([t[k][a] for k in low])) for a in (HYBRID, BASE))
        m[f'Cap{name}MidH'], m[f'Cap{name}TopH'] = cf.pair(t['far-45'][HYBRID]), cf.pair(t['far-60'][HYBRID])
    return m


def split_patient(rows):
    return [r for r in rows if is_patient(r)], [r for r in rows if not is_patient(r)]


def learned_errors(rows):
    """Errors of the learned starts. Those of Femur04 are in its repeat's roster."""
    mine, others = split_patient(rows)
    with use_roster(ROSTER):
        repeated = cf.start_errors(mine)
    return repeated + cf.start_errors(others)


def above(value):
    """One decimal, rounded up: a bound that the values stay below."""
    return f'{math.ceil(10 * value) / 10:.1f}'


def misses(errors):
    """Femur04, which has every start that the Fourier-first search left above 2 mm, and the largest errors it recovered elsewhere."""
    mine, others = split_patient(errors)
    missed = [e for e in mine if not e['ok']]
    if not missed or not all(e['ok'] for e in others):
        raise ValueError('learned starts: the misses are not all starts of Femur04, and the text says so')
    return dict(LearnMissed=str(len(missed)), LearnWorst=above(max(e['final_mm'] for e in errors)),
                LearnHardH=cf.pair((len(mine) - len(missed), len(mine))), LearnHardInit=cf.span([e['init_mm'] for e in mine]),
                LearnHardFinal=cf.span([e['final_mm'] for e in mine], 1), LearnKept=cf.pair((len(others), len(others))),
                LearnKeptInit=f"{max(e['init_mm'] for e in others):.0f}", LearnKeptRot=f"{max(e['rotation_deg'] for e in others):.0f}")


def pose_spread(z, points, pairs):
    """Largest mean landmark distance between the two poses that the Fourier-first search found for one pair, from either network's start."""
    spread = []
    for member in z.namelist():
        if member.startswith('full/views/') and member.endswith(f'/{HYBRID}/result.json'):
            found = {r['tier']: np.array(r['final_pose']) for r in json.loads(z.read(member))['rows']}
            if found.keys() == TRAINERS.keys():
                move = found['native'] @ np.linalg.inv(found['fourier'])
                spread.append(float(np.linalg.norm(points @ move[:3, :3].T + move[:3, 3] - points, axis=1).mean()))
    if len(spread) != pairs:
        raise ValueError(f'{len(spread)} pairs with a result from both networks instead of {pairs}')
    return max(spread)


def cloud_coverage(rows):
    """Femur predictions whose reference lies inside the wider cloud. The text says that every pelvic one does."""
    inside = {d: [r['arms'][MATCHED]['reference_in_box'] for r in rows if r['dataset'] == d] for d in ('deepfluoro', 'femur')}
    if not all(inside['deepfluoro']):
        raise ValueError('the wider cloud misses a pelvic reference')
    return dict(LearnFemurBox=f"{sum(inside['femur'])} of {len(inside['femur'])}")


def reference_results(sweep_root, rows):
    """Counts of the femur and vessel starts around the reference pose, the vessel control, and their sources.

    Without the archives, the published ones: Femur04's repeat does not touch them.
    """
    if sweep_root is None:
        published = json.loads(REFERENCE.read_text(encoding='utf-8'))
        return published['capture'], published['vessel_control'], dict(reference_starts={REFERENCE.name: text_digest(REFERENCE.relative_to(ROOT))})
    merged = cf.merge_starts(cf.sweep_starts(cf.archive_results(sweep_root, cf.SWEEP)), cf.range_starts(rows))
    cf.check_starts(merged, cf.planned_cases(), cf.planned_starts())
    merged = {k: v for k, v in merged.items() if k[0] != 'deepfluoro'}
    if cf.paired_losses(merged, []):
        raise ValueError('another method recovered a reference start that the Fourier-first search lost')
    return cf.tier_table(merged), cf.vessel_control(cf.archive_results(sweep_root, cf.VESSEL_CONTROL)), {**cf.SWEEP, **cf.VESSEL_CONTROL}


def training_macros(runs, costs):
    m = {}
    for steps, prefix in ((500, 'Short'), (2000, 'Long')):
        near = closer(view_starts(runs[steps]))
        held = [tuple(arms[a]['held_out_mm'] for a in TRAINERS) for arms in runs[steps].values()]
        m.update({f'{prefix}Closer': f"{near['views'][0]} of {near['views'][1]}", f'{prefix}CloserSpecimens': f"{near['specimens'][0]} of {near['specimens'][1]}",
                  f'{prefix}StartNative': f"{near['median'][0]:.1f}", f'{prefix}StartFourier': f"{near['median'][1]:.1f}",
                  f'{prefix}HeldNative': f'{statistics.median(n for n, _ in held):.1f}', f'{prefix}HeldFourier': f'{statistics.median(f for _, f in held):.1f}',
                  f'{prefix}HeldCloser': f'{sum(f < n for n, f in held)} of {len(held)}'})
    first, last = pose_share(runs[2000])
    m.update({f'Cost{name.capitalize()}{part.capitalize()}': f'{1000 * costs[name][part]:.0f}' for name in TRAINERS for part in (*SEGMENTS, 'update')})
    m.update(PoseShareFirst=f'{first:.0f}', PoseShareLast=f'{last:.0f}')
    return m


def run(args):
    from experiments.exp67_capture_studies import study_cases
    if not sha256(args.stage).startswith(STAGE):
        raise ValueError('the example renders are not the archived ones')
    summary = json.loads(args.summary.read_text(encoding='utf-8'))
    if summary['missing']:
        raise ValueError(f"exp67 summary lacks {len(summary['missing'])} cases")
    if summary.get('repeat_roster_sha256') != text_digest(ROSTER):
        raise ValueError("exp67 summary: Femur04 is not the repeat's")
    cf.check_learned(summary['rows'], study_cases('views'))
    views = [r for r in summary['rows'] if r['study'] == 'views']
    learned = without_shared(views)
    runs = {steps: load_budget(args.training_root, steps) for steps in BUDGETS}
    if runs[500].keys() != runs[2000].keys():
        raise ValueError('the two budgets cover different specimens')
    starts = view_starts(runs[2000])
    recorded = {(r['dataset'], r['subject'], r['case_id'].split('_')[2].split('-')[0], r['tier']): r['init_mtre_mm'] for r in learned}
    for (dataset, subject, view, tier), value in recorded.items():
        if abs(starts[dataset, subject, view][tier == 'fourier'] - value) > rf.POSE_TOLERANCE_MM:
            raise ValueError(f'{dataset} {subject} {view}: exp65 and exp67 disagree on the start')
    times = args.training_root / TIMES
    costs, seconds = training_times(json.loads(times.read_text(encoding='utf-8')), runs[2000])
    curves = {arm: curve(logs(runs[2000], arm), seconds[arm]) for arm in TRAINERS}
    cosines = gate(json.loads(rf.GRADIENTS.read_text(encoding='utf-8')))

    plt, figures = style(), args.out_dir / 'figures'
    exp66 = rf.pinned(args.exp66, json.loads(rf.NUMBERS.read_text(encoding='utf-8'))['inputs']['exp66']['sha256'])
    draw_method(plt, np.load(args.stage, allow_pickle=False), *rf.pelvic_example(exp66, args.cache), cosines['femur'][0], figures / 'fig1_method.pdf')
    draw_results(plt, costs, curves, starts, figures / 'fig2_training.pdf')
    cohorts = {label: error_bins([r for r in learned if r['dataset'] == d]) for d, label in (('deepfluoro', 'Pelvis'), ('femur', 'Femur'))}
    draw_registration(plt, cohorts, figures / 'fig3_registration.pdf')

    if cf.paired_losses({}, learned):
        raise ValueError('another method recovered a start that the Fourier-first search lost, and the text says none did')
    table, control, sources = reference_results(args.sweep_root, summary['rows'])
    with zipfile.ZipFile(rf.pinned(args.training_root / VIEWS[0], VIEWS[1])) as z:
        spread = pose_spread(z, rf.landmarks('/'.join(PATIENT) + '/fiducials.pt', args.cache), sum(map(is_patient, learned)) // 2)
    ratio = curves['fourier'][1] / curves['native'][1]
    m = {**training_macros(runs, costs), **learned_macros(learned), **misses(learned_errors(learned)), 'LearnHardSpread': above(spread),
         **cloud_coverage(learned), **reference_macros(table),
         **{name: cf.pair((control['success'][arm], control['n'])) for name, arm in (('VCtlC', BASE), ('VCtlH', HYBRID), ('VCtlR', cf.CONTROL))},
         **{f'Gate{name}{part}': f'{v:.2f}'.replace('-', '$-$') for dataset, name in (('deepfluoro', 'Pelvis'), ('femur', 'Femur'))
            for part, v in zip(('Rot', 'Trans'), cosines[dataset])},
         'CostPredictionRatio': f"{costs['native']['prediction'] / costs['fourier']['prediction']:.0f}", 'CurveRatio': cf.span(ratio, 2), 'VCtlSpeed': f"{control['pipeline_ratio']['median']:.1f}"}

    write_lf(args.evidence, json.dumps(dict(
        schema='DFVR-EMBC-LEARNING-FIGURES-1',
        inputs=dict(exp67_summary=text_digest(args.summary.resolve()), exp67_views=sha256(args.views_zip), exp67_views_femur04=VIEWS[1],
                    stage=sha256(args.stage), gradients=sha256(rf.GRADIENTS), training_times=text_digest(times), training={str(k): v[1] for k, v in BUDGETS.items()}, **sources),
        excluded=dict(case=SHARED_WITH_ARRAY, starts=2, reason='identical to a pair of the related Array manuscript',
                      outcomes={r['tier']: outcomes(r) for r in views if r['case_id'] == SHARED_WITH_ARRAY}),
        omitted='pelvic starts around the reference pose, which the Array manuscript evaluates',
        update_cost_s=costs, update_cost_in_reproducibility_mode_s={arm: update_cost(logs(runs[2000], arm)) for arm in TRAINERS},
        training_note='the networks were trained, and training_s measured, in the reproducibility mode; update_cost_s was measured without it',
        gate_cosines=cosines, pose_error_ratio_per_update=dict(low=float(ratio.min()), high=float(ratio.max())),
        training={str(k): {' '.join(key): {a: dict(training_s=v['training_s'], held_out_mm=v['held_out_mm']) for a, v in arms.items()}
                           for key, arms in runs[k].items()} for k in runs},
        view_starts_mm={str(k): {' '.join(key): v for key, v in view_starts(runs[k]).items()} for k in runs},
        learned=cf.learned_table(learned), bins={k: [dict(b, high=None if np.isinf(b['high']) else b['high']) for b in v] for k, v in cohorts.items()},
        bins_note='edges chosen after the outcomes were known', capture=table, vessel_control=control,
        example=dict(case=rf.PELVIS, start='first wide', archive=sha256(args.exp66)), macros=m), indent=1) + '\n')
    lines = ['% Generated by experiments/make_embc2027_learning_figures.py; do not edit by hand.']
    write_lf(args.out_dir / 'learning_numbers.tex', '\n'.join(lines + [f'\\newcommand{{\\{k}}}{{{v}}}' for k, v in m.items()]) + '\n')
    return m


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--summary', type=Path, required=True, help="exp67 summary with Femur04's repeat")
    p.add_argument('--views-zip', type=Path, required=True, help='exp67 results zip of the learned starts')
    p.add_argument('--training-root', type=Path, default=RUNS, help='folder with nine-patients, nine-patients-2000 and femur04-repeat')
    p.add_argument('--exp66', type=Path, required=True, help='exp66 bone results zip, for the example of Fig. 1(b)')
    p.add_argument('--sweep-root', type=Path, help='folder with <run>/retrieved/<archive>.zip of sweep and vessel control; without it, the published counts are used')
    p.add_argument('--stage', type=Path, required=True, help='stages.npz from make_embc2027_fig1_example.py')
    p.add_argument('--cache', type=Path, required=True, help='folder of the public landmark and pose files')
    p.add_argument('--out-dir', type=Path, required=True)
    p.add_argument('--evidence', type=Path, default=EVIDENCE)
    for k, v in run(p.parse_args()).items():
        print(f'{k:24} {v}')


if __name__ == '__main__':
    main()
