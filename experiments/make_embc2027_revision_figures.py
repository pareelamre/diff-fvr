"""Draw EMBC 2027 Figs. 1-4 from archived results.

Fig. 1  evaluated search pipeline on one pelvic start, contrast caching, pose-gradient check
Fig. 2  successes and speedup of every arm (make_figure of make_embc2027_pipeline_numbers.py, from its evidence file)
Fig. 3  success below 2 mm against measured initial mTRE, the same starts in every arm
Fig. 4  (a) femur and vessel examples as projected reference geometry; (b) 2D slices of the registration score

Examples are the first wide start of a named case, a rule set after the outcomes were known. Every drawn pose is checked against its archived
mTRE. Femur and vessel images are CC BY-NC-ND, so those panels hold projected landmarks and centrelines, no pixels.
DeepFluoro images are CC BY-NC 4.0 (Grupp et al. 2020). Archives are pinned by SHA-256; no CT volume is read.
"""
import argparse
import json
import zipfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from experiments.make_embc2027_pipeline_numbers import (ARMS66, BASE, COLORS, DRAWN, HYBRID, INK, MUTED, NAMES, RULE, SUCCESS_MM,
                                                        make_figure, save, sha256, style, write_lf)

ROOT = Path(__file__).resolve().parents[1]
NUMBERS = ROOT / 'docs/evidence/2026-12-16-pipeline-numbers.json'
CATALOG = ROOT / 'outputs/coverage-20261130/acquisition-v4/catalog.json'
GRADIENTS = ROOT / 'docs/evidence/2026-12-02-native500.json'  # the pre-specified gate
START, PALE = '#c98500', '#fbd9c6'
EDGES = (0, 5, 10, 20, 45, np.inf)
SLICE_MM, SLICE_DEG = (-8, -4, -2, 0, 2, 4, 8), (-4, -2, -1, 0, 1, 2, 4)
DEPTH, PITCH = 1, 3  # offset components: camera translation along the viewing axis, rotation about camera x
PELVIS, FEMUR, VESSEL = 'deepfluoro_subject01_009-069', 'femur_subject02_06-17', 'subject02'
POSE_TOLERANCE_MM = 0.02
PROBES = 9  # gate probes per renderer configuration and anatomy
LOSS = (('Pelvis', 'deepfluoro', '000', '8215c39fd590a77c6eefe8aaf508b4b3675b5db92ef7c86c4c992af4e6650051'),
        ('Femur', 'femur', '08', '53e22ffb7ebe42f9fc58596e87ff2f4f09c43242433b3a4fbc0cbb311f8196ae'))


def pinned(path, digest):
    if sha256(path) != digest:
        raise ValueError(f'{Path(path).name}: SHA-256 differs from the recorded {digest}')
    return path


def first_wide(rows):
    """The first wide start, whatever its outcome."""
    found = [r for r in rows if (r['tier'], r['init_idx']) == ('wide', 1)]
    if len(found) != 1 or found[0]['status'] != 'complete':
        raise ValueError(f'first wide start: {len(found)} rows, {[r["status"] for r in found]}')
    return found[0]


def shared_start(rows):
    """The start of the arms' rows, which must be one pose and not only one initial error."""
    first, *others = rows.values()
    if any(r['initial_delta'] != first['initial_delta'] for r in others):
        raise ValueError(f'arms {sorted(rows)} do not share one start pose')
    return first


def initial_error(row):
    return row['init_mtre_mm'] if 'init_mtre_mm' in row else row['initial_mtre_mm']  # exp66 or vessel record


def checked_mtre(label, pose, reference, points, recorded):
    """World-frame mTRE of a pose, which must reproduce the archived value."""
    move = np.asarray(pose, float) @ np.linalg.inv(np.asarray(reference, float))
    error = float(np.linalg.norm(points @ move[:3, :3].T + move[:3, 3] - points, axis=1).mean())
    if abs(error - recorded) > POSE_TOLERANCE_MM:
        raise ValueError(f'{label}: recomputed mTRE {error:.3f} mm, archived {recorded:.3f} mm')
    return error


def capture_bins(cases, arms, edges=EDGES):
    """cases: {case: {arm: {start: (initial mTRE, success)}}}. Success counts per bin of measured initial mTRE."""
    bins = [dict(low=lo, high=hi, n=0, success=dict.fromkeys(arms, 0)) for lo, hi in zip(edges, edges[1:])]
    for cid, data in cases.items():
        if set(data) != set(arms) or any(data[a].keys() != data[arms[0]].keys() for a in arms):
            raise ValueError(f'{cid}: arms {sorted(data)} do not hold the same starts')
        for key, (initial, _) in data[arms[0]].items():
            if any(abs(data[a][key][0] - initial) > 1e-3 for a in arms):
                raise ValueError(f'{cid} {key}: arms differ in initial mTRE')
            b = next(b for b in bins if b['low'] <= initial < b['high'])
            b['n'] += 1
            for a in arms:
                b['success'][a] += bool(data[a][key][1])
    return bins


def loss_slice(samples, reference_score):
    """Score minus the manual pose's score on the sampled depth-by-rotation grid (rows: rotation, columns: depth)."""
    scores = {tuple(s['offset']): s['score'] for s in samples if s['offset'] is not None}
    grid = np.empty((len(SLICE_DEG), len(SLICE_MM)))
    for i, deg in enumerate(SLICE_DEG):
        for j, mm in enumerate(SLICE_MM):
            offset = [0.0] * 6
            offset[DEPTH], offset[PITCH] = float(mm), float(deg)
            score = scores.get(tuple(offset))
            if score is None:
                raise ValueError(f'loss slice: no score at {mm} mm, {deg} deg')
            grid[i, j] = score - reference_score
    return grid


def best_sample(grid):
    i, j = np.unravel_index(grid.argmax(), grid.shape)
    return dict(depth_mm=SLICE_MM[j], tilt_deg=SLICE_DEG[i], score_minus_manual=float(grid[i, j]))


def read_member(path, member):
    with zipfile.ZipFile(path) as z:
        return json.loads(z.read(member))


def read_tensor(entry_path, cache):
    """A small geometry file of the public dataset, verified against the acquisition catalogue."""
    import torch
    from experiments.prepare_coverage import fetch
    entry = next(e for e in json.loads(CATALOG.read_text(encoding='utf-8'))['files'] if e['path'] == entry_path)
    fetch(entry, cache)
    return torch.load(cache / entry_path, weights_only=True, map_location='cpu')


def start_pose(row, reference):
    import torch
    from diffdrr.pose import convert
    delta = torch.tensor(row['initial_delta'], dtype=torch.float32).reshape(1, 6)
    move = convert(delta[:, :3], delta[:, 3:], parameterization='euler_angles', convention='ZYX').matrix
    return move[0].double().numpy() @ reference


def project(points, pose, intrinsics, bone, height=None):
    """Detector pixels of world points under the archived adapters (bone detectors are mirrored, vessels are not)."""
    import torch
    from diffdrr.detector import Detector
    from diffdrr.drr import DRR
    from diffdrr.pose import RigidTransform
    k = intrinsics['height'] / (height or intrinsics['height'])
    size = int(intrinsics['height'] / k), int(intrinsics['width'] / k)
    orientation = torch.tensor([[1., 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1]])
    detector = Detector(intrinsics['sdd'], *size, intrinsics['delx'] * k, intrinsics['dely'] * k,
                        intrinsics['x0'] if bone else -intrinsics['x0'], intrinsics['y0'], orientation, reverse_x_axis=bone)
    xy = DRR.perspective_projection(SimpleNamespace(detector=detector),
                                    RigidTransform(torch.tensor(np.asarray(pose), dtype=torch.float32)[None]),
                                    torch.tensor(points, dtype=torch.float32)[None])
    return xy.reshape(-1, 2).numpy()


class Sheet:
    """A figure addressed in inches from the top left."""

    def __init__(self, plt, width, height):
        self.w, self.h = width, height
        self.fig = plt.figure(figsize=(width, height))
        self.bg = self.axes(0, 0, width, height)
        self.bg.set(xlim=(0, width), ylim=(height, 0))
        self.bg.axis('off')

    def axes(self, x, y, w, h):
        return self.fig.add_axes([x / self.w, 1 - (y + h) / self.h, w / self.w, h / self.h])

    def text(self, x, y, s, **kw):
        self.bg.text(x, y, s, **{'va': 'top', **kw})

    def arrow(self, x0, x1, y):
        self.bg.annotate('', xy=(x1, y), xytext=(x0, y), arrowprops=dict(arrowstyle='-|>', color=MUTED, lw=0.9,
                                                                        shrinkA=0, shrinkB=0, mutation_scale=8))

    def title(self, x, y, letter, s):
        self.text(x, y, f'({letter})', fontsize=8.5, fontweight='bold')
        self.text(x + 0.22, y, s, fontsize=8.5, fontweight='bold')


def landmark_offsets(ax, reference, estimate, color, size, line, under):
    """Reference crosses, estimated rings and the residual between them."""
    for p, q in zip(reference, estimate):
        ax.plot(*zip(p, q), color=color, lw=line, solid_capstyle='round', zorder=2)
    ax.scatter(*reference.T, marker='+', s=size * 1.3, color=under, linewidths=0.8, zorder=3)
    ax.scatter(*estimate.T, s=size, facecolors='none', edgecolors=color, linewidths=0.9, zorder=4)


def draw_pipeline(plt, s, image, row, points, y=0.0, letter='a', title='Fourier-first search on the first wide pelvic start'):
    s.title(0.02, y + 0.02, letter, title)
    top, side = y + 0.38, 1.16
    lo, hi = np.percentile(image, [1, 99])
    for x, key, color, label, error in ((0.02, 1, START, 'Start', initial_error(row)),
                                        (5.98, 2, COLORS[HYBRID], 'Result', row['final_mtre_mm'])):
        ax = s.axes(x, top, side, side)
        ax.imshow(image, cmap='gray', vmin=lo, vmax=hi, extent=(0, 256, 256, 0))
        seen = np.logical_and.reduce([((p >= 0) & (p < 256)).all(axis=1) for p in points])
        landmark_offsets(ax, points[0][seen], points[key][seen], color, 13, 0.9, 'white')
        ax.set(xlim=(0, 256), ylim=(256, 0))
        ax.axis('off')
        s.text(x + side / 2, top - 0.04, label, ha='center', va='bottom', fontweight='bold')
        s.text(x + side / 2, top + side + 0.05, f'{error:.1f} mm mTRE', ha='center')
    counts, seconds = row['candidate_counts'], row['stage_times']
    cells = ((1.47, 'Spectral proposals', ('$7^3$ rotations, shifts from', 'FFT correlation peaks'),
              f'{counts["spectral"]} proposals, {seconds["spectral_candidate_search_s"]:.1f} s'),
             (2.97, 'Fourier screening', (f'Best {counts["screened"]} optimized', 'for 35 steps'),
              f'{counts["refined"]} kept, {seconds["screen_s"]:.1f} s'),
             (4.47, 'Successive halving', ('8, 4 and 2 candidates for', '20, 20 and 40 steps'),
              f'1 result, {seconds["spatial_refinement_s"]:.1f} s'))
    for x, name, lines, out in cells:
        s.text(x + 0.64, top - 0.04, name, ha='center', va='bottom', fontweight='bold')
        for k, line in enumerate(lines):
            s.text(x + 0.64, top + 0.72 + 0.135 * k, line, ha='center')
        s.text(x + 0.64, top + side + 0.05, out, ha='center')
    for x0, x1, color, label in ((1.47, 4.25, COLORS[HYBRID], 'Fourier renderer (PoU-FVR)'),
                                 (4.47, 5.75, COLORS[BASE], 'Spatial renderer')):
        s.bg.plot([x0, x1], [top + 1.035] * 2, color=color, lw=2.2, solid_capstyle='butt')
        s.text((x0 + x1) / 2, top + 1.06, label, ha='center', fontsize=7, color=MUTED)
    for x0, x1 in ((1.22, 1.44), (2.77, 2.95), (4.27, 4.45), (5.76, 5.95)):
        s.arrow(x0, x1, top + 0.36)
    grid = s.axes(1.67, top + 0.03, 0.88, 0.64)  # the 7 x 7 x 7 rotation grid
    i, j = (m.ravel() for m in np.meshgrid(np.arange(7), np.arange(7)))
    k = j[j > 0]  # three visible faces
    for x, y, color in ((i, j, COLORS[HYBRID]), (i[j > 0] + 0.5 * k, 6 + 0.45 * k, '#f9b48f'),
                        (6 + 0.5 * k, i[j > 0] + 0.45 * k, PALE)):
        grid.scatter(x, y, s=3.5, color=color, linewidths=0)
    grid.set_aspect('equal')
    screen = s.axes(3.27, top + 0.03, 0.68, 0.64)  # 64 candidates, 8 kept
    r, c = np.divmod(np.arange(64), 8)
    screen.scatter(c, r, s=9, color=np.where(r == 7, COLORS[HYBRID], PALE), linewidths=0)
    halving = s.axes(4.61, top + 0.03, 1.0, 0.64)  # 8, 4, 2 and 1 candidates over 80 steps
    for lane in range(8):
        end, alpha = 20 if lane >= 4 else 40 if lane >= 2 else 80, 1 if lane == 0 else 0.5
        halving.plot([0, end], [lane, lane], color=COLORS[BASE], lw=1.1, alpha=alpha, solid_capstyle='round')
        halving.plot(end, lane, 'o', ms=3.4 if lane == 0 else 2.2, color=COLORS[BASE], alpha=alpha, mew=0)
    halving.set(xlim=(-3, 85), ylim=(7.6, -0.8))
    for ax in (grid, screen, halving):
        ax.axis('off')


def draw_caching(s, stage, top=1.87, letter='b', formula=True):
    s.title(0.02, top, letter, 'Two cached spectra give any bone contrast')
    y, side = top + 0.35, 0.64
    tiles = [(0.02, stage['slices'][0], 'CT'), (0.90, stage['slices'][1], 'Base $B_0$'),
             (1.62, stage['slices'][2], 'Bone $B_1$'),
             *[(3.06 + 0.70 * n, stage['contrast'][n], f'$c={c}$') for n, c in enumerate((1, 5, 10))]]
    for x, image, label in tiles:
        ax = s.axes(x, y, side, side)
        lo, hi = np.percentile(image, [1, 99.5])
        ax.imshow(image, cmap='gray', vmin=lo, vmax=hi, aspect='auto')
        ax.axis('off')
        s.text(x + side / 2, y - 0.03, label, ha='center', va='bottom', fontsize=7)
    s.arrow(0.69, 0.87, y + side / 2)
    s.arrow(2.30, 3.02, y + side / 2)
    s.text(2.65, y + side / 2 - 0.05, '3D FFT once', ha='center', va='bottom', fontsize=7)
    s.text(2.65, y + side / 2 + 0.05, 'per volume', ha='center', fontsize=7)
    if formula:
        s.text(2.6, y + side + 0.04, r'$\rho(H;c)=(B_0+c\,B_1)/V(c)$, so $\mathcal{P}_\theta(\rho)=\{\mathcal{P}_\theta(B_0)'
               r'+c\,\mathcal{P}_\theta(B_1)\}/V(c)$', ha='center', fontsize=7)


MATCHED_NOTE = ('Rotation gradients', 'disagree, yet', 'Fourier-trained', 'XVR matched native', 'training (Table I)')


def draw_gradients(s, cosine, top=1.87, note=MATCHED_NOTE, letter='c'):
    s.title(5.33, top, letter, 'Pose-gradient check')
    ax = s.axes(5.36, top + 0.31, 0.82, 0.70)
    angle = np.arccos(cosine)
    for a, color in ((0, COLORS[BASE]), (angle, COLORS[HYBRID])):
        ax.annotate('', xy=(np.cos(a), np.sin(a)), xytext=(0, 0),
                    arrowprops=dict(arrowstyle='-|>', color=color, lw=1.7, shrinkA=0, shrinkB=0, mutation_scale=9))
    arc = np.linspace(0, angle, 40)
    ax.plot(0.32 * np.cos(arc), 0.32 * np.sin(arc), color=MUTED, lw=0.7)
    ax.text(0.40, 0.17, f'cos {cosine:.2f}', fontsize=7)
    ax.text(0.50, 0.93, 'Fourier', fontsize=7)
    ax.text(0.98, -0.07, 'Spatial', fontsize=7, ha='right', va='top')
    ax.set(xlim=(-0.05, 1.12), ylim=(-0.2, 1.05), aspect='equal')
    ax.axis('off')
    for k, line in enumerate(note):
        s.text(6.26, top + 0.34 + 0.13 * k, line, fontsize=7)


def draw_method(plt, stage, row, points, cosine, path):
    """points: detector positions of the fiducials at the reference, start and final poses."""
    s = Sheet(plt, 7.16, 3.04)
    draw_pipeline(plt, s, stage['xray'], row, points)
    s.bg.plot([0.02, 7.14], [1.82, 1.82], color=RULE, lw=0.6)
    draw_caching(s, stage)
    s.bg.plot([5.25, 5.25], [1.87, 3.02], color=RULE, lw=0.6)
    draw_gradients(s, cosine)
    save(s.fig, path)
    plt.close(s.fig)


def draw_capture(plt, cohorts, path):
    """cohorts: {label: (arms, bins)}; empty bins are not drawn."""
    fig, axs = plt.subplots(1, 3, figsize=(7.16, 1.6), sharey=True, layout='constrained')
    marks, handles = dict(zip(DRAWN, 'o^s')), {}
    for ax, (label, (arms, bins)) in zip(axs, cohorts.items()):
        used = [b for b in bins if b['n']]
        for arm in (a for a in DRAWN if a in arms):
            x = np.arange(len(used)) + 0.1 * (DRAWN.index(arm) - 1)  # ties are drawn side by side
            handles[arm], = ax.plot(x, [100 * b['success'][arm] / b['n'] for b in used], marker=marks[arm], ms=5, lw=1.4,
                                    color=COLORS[arm], mec='white', mew=0.6, label=NAMES[arm], clip_on=False)
        ax.set_xticks(range(len(used)), [(f'{b["low"]}–{b["high"]}' if np.isfinite(b['high']) else f'≥{b["low"]}')
                                         + f'\nn = {b["n"]}' for b in used])
        ax.set(xlim=(-0.4, len(used) - 0.6), ylim=(0, 104))
        ax.set_yticks([0, 50, 100])
        ax.grid(axis='y', lw=0.5, color=RULE)
        ax.set_axisbelow(True)
        ax.set_title(label, fontsize=8, fontweight='bold')
    axs[0].set_ylabel(f'Starts below\n{SUCCESS_MM:g} mm (%)')
    fig.supxlabel('Initial mTRE (mm)', fontsize=7.5)
    fig.legend(handles.values(), [NAMES[a] for a in handles], loc='outside upper center', ncols=3, frameon=False)
    save(fig, path)
    plt.close(fig)


def draw_examples(plt, examples, path):
    """examples: (label, dense, reference xy, [(column, colour, xy, mTRE)]) in detector pixels."""
    s = Sheet(plt, 3.98, 2.68)
    side, gap = 1.20, 0.05
    for row, (label, dense, reference, columns) in enumerate(examples):
        y = 0.20 + row * (side + gap)
        every = np.vstack([reference] + [c[2] for c in columns])
        centre, half = (every.max(0) + every.min(0)) / 2, 0.58 * np.ptp(every, axis=0).max()
        s.text(0.09, y + side / 2, label, rotation=90, ha='center', va='center', fontweight='bold')
        for col, (name, color, xy, error) in enumerate(columns):
            x = 0.22 + col * (side + gap)
            ax = s.axes(x, y, side, side)
            if dense:
                ax.scatter(*reference.T, s=1.5, color='#a8a8a8', linewidths=0)
                ax.scatter(*xy.T, s=0.7, color=color, linewidths=0)
            else:
                landmark_offsets(ax, reference, xy, color, 11, 0.8, MUTED)
            ax.set(xlim=(centre[0] - half, centre[0] + half), ylim=(centre[1] + half, centre[1] - half), xticks=[], yticks=[])
            ax.spines[:].set(visible=True, color=RULE)
            ax.text(0.98, 0.985, f'{error:.1f} mm', transform=ax.transAxes, ha='right', va='top', fontweight='bold')
            if row == 0:
                s.text(x + side / 2, 0.16, name, ha='center', va='bottom', fontweight='bold')
    save(s.fig, path)
    plt.close(s.fig)


def draw_loss(plt, slices, path):
    """slices: (label, grid). Contours interpolate the 49 scored poses, which are marked."""
    ramp = plt.matplotlib.colors.LinearSegmentedColormap.from_list('score', ['#f3f7fd', '#9cc3f2', COLORS[BASE], '#123f73'])
    fig, axs = plt.subplots(len(slices), 1, figsize=(2.95, 2.68), sharex=True, layout='constrained')
    mm, deg = np.meshgrid(SLICE_MM, SLICE_DEG)
    for ax, (label, grid) in zip(axs, slices):
        filled = ax.contourf(mm, deg, grid, 10, cmap=ramp)
        if grid.max() > 0:
            ax.contour(mm, deg, grid, [0], colors=INK, linewidths=1.1)
        ax.scatter(mm, deg, s=1.5, color='white', linewidths=0, alpha=0.8)
        ax.plot(0, 0, 'o', ms=5.5, mfc='white', mec=INK, mew=1.0)
        bar = fig.colorbar(filled, ax=ax, fraction=0.06, pad=0.02, ticks=plt.matplotlib.ticker.MaxNLocator(4))
        bar.outline.set_visible(False)
        bar.ax.tick_params(length=2, labelsize=7)
        ax.set_title(label, fontsize=7.5, fontweight='bold')
        ax.set_yticks([-4, 0, 4])
        ax.set_xticks([-8, -4, 0, 4, 8])
    axs[-1].set_xlabel('Depth offset (mm)')
    fig.supylabel('Out-of-plane tilt (°)', fontsize=7.5)
    save(fig, path)
    plt.close(fig)


def outcomes(rows):
    return {(r['tier'], r['init_idx']): (initial_error(r), r['status'] == 'complete' and r['final_mtre_mm'] < SUCCESS_MM)
            for r in rows}


def read_cases(paths, prefix, case_of):
    """{case: {arm: {start: (initial mTRE, success)}}} of the archived results under a path prefix."""
    out = {}
    for path in paths:
        with zipfile.ZipFile(path) as z:
            for name in z.namelist():
                if name.startswith(prefix) and name.endswith('/result.json'):
                    r = json.loads(z.read(name))
                    if r['arm'] in out.setdefault(case_of(r), {}):
                        raise ValueError(f'{name}: repeated arm')
                    out[case_of(r)][r['arm']] = outcomes(r['rows'])
    return out


def wide_counts(cases, arms):
    """Successful wide starts per arm, and their number."""
    wide = {a: [ok for data in cases.values() for (tier, _), (_, ok) in data[a].items() if tier == 'wide'] for a in arms}
    return dict(n=len(wide[arms[0]]), success={a: sum(v) for a, v in wide.items()})


def check_totals(label, bins, recorded, n):
    total = {a: sum(b['success'][a] for b in bins) for a in recorded}
    if total != recorded or sum(b['n'] for b in bins) != n:
        raise ValueError(f'{label}: binned successes {total} differ from the reported {recorded} of {n}')


def example(label, dense, rows_by_arm, points, reference, second, intrinsics, bone):
    """First wide start: reference geometry against the start and both arms' results, in the second view."""
    between = np.linalg.inv(reference) @ second  # fixed inter-view transform of the biplanar pair
    rows = {arm: first_wide(rows) for arm, rows in rows_by_arm.items()}
    start = shared_start(rows)
    poses = [('Start', START, start_pose(start, reference), initial_error(start)),
             *[(NAMES[a], COLORS[a], np.reshape(rows[a]['final_pose'], (4, 4)), rows[a]['final_mtre_mm']) for a in (BASE, HYBRID)]]
    drawn = project(points, second, intrinsics[1], bone)
    columns, offsets = [], {}
    for name, color, pose, recorded in poses:
        error = checked_mtre(f'{label} {name}', pose, reference, points, recorded)
        first, xy = project(points, pose, intrinsics[0], bone), project(points, pose @ between, intrinsics[1], bone)
        columns.append((name, color, xy, error))
        pairs = (first, project(points, reference, intrinsics[0], bone)), (xy, drawn)
        offsets[name] = dict(mtre_mm=error, detector_offset_mm=[
            float(np.linalg.norm(p - q, axis=1).mean()) * k['delx'] for (p, q), k in zip(pairs, intrinsics)])
    return (label, dense, drawn, columns), offsets


def gate_cosine(native):
    """Median femur rotation cosine of the renderer configuration used for training (2^3 slabs, FP32)."""
    femur = next(d for d in native['datasets'] if d['dataset'] == 'femur')
    rows = next(c['rows'] for c in femur['qualification']['configurations'] if (c['blocks'], c['precision']) == (2, 'float32'))
    if len(rows) != PROBES:
        raise ValueError(f'gate: {len(rows)} femur probes instead of {PROBES}')
    return float(np.median([r['rotation_cosine'] for r in rows]))


def landmarks(path, cache):
    return read_tensor(path, cache).double().reshape(-1, 3).numpy()


def example_archives(args, numbers):
    """The exp66 zip and the vessel evaluation zips behind the reported numbers."""
    exp66 = pinned(args.exp66, numbers['inputs']['exp66']['sha256'])
    vessel_zips = {name: pinned(args.vessel_root / name, digest) for name, digest in numbers['vessels']['archives'].items()
                   if 'pilot' not in name}  # the pilot is development subject01
    return exp66, vessel_zips


def companion_content(args, exp66, vessel_zips):
    """Fig. 4: the femur and vessel examples with their offsets, and the score slices."""
    # Fig. 4(a)
    arms = {a: read_member(exp66, f'full/{FEMUR}/{a}/result.json') for a in (BASE, HYBRID)}
    cameras = [arms[BASE]['case']['cameras'][v] for v in arms[BASE]['case']['views']]
    femur = example('Femur', False, {a: r['rows'] for a, r in arms.items()}, landmarks('femur/subject02/fiducials.pt', args.cache),
                    *[np.reshape(c['pose'], (4, 4)) for c in cameras],
                    [c['intrinsics'] for c in cameras], True)
    archive = vessel_zips[f'final/colab/{VESSEL}/evidence.zip']
    views = [read_tensor(f'ljubljana/{VESSEL}/xrays/{v}.pt', args.cache) for v in ('frontal', 'lateral')]
    vessel = example('Vessels', True, {a: read_member(archive, f'{VESSEL}/{a}/result.json')['rows'] for a in (BASE, HYBRID)},
                     landmarks(f'ljubljana/{VESSEL}/fiducials.pt', args.cache),
                     *[v['pose'][0].double().numpy() for v in views], [v['intrinsics'] for v in views], False)
    # Fig. 4(b)
    slices = []
    for label, dataset, view, digest in LOSS:
        archive = pinned(args.loss_root / f'kaggle-development-{dataset}/retrieved-v1/evidence.zip', digest)
        finest = read_member(archive, f'{dataset}/{view}.json')['stages'][-1]
        slices.append((label, loss_slice(finest['samples'], finest['summary']['reference_score'])))
    return (femur, vessel), slices


def pelvic_example(exp66, cache):
    """The first wide start of the pelvic example and its fiducials on the detector at the reference, start and final poses."""
    record = read_member(exp66, f'full/{PELVIS}/{HYBRID}/result.json')
    row, camera = first_wide(record['rows']), record['case']['cameras'][record['case']['views'][0]]
    reference = np.reshape(camera['pose'], (4, 4))
    points = landmarks('deepfluoro/subject01/fiducials.pt', cache)
    poses = [reference, start_pose(row, reference), np.reshape(row['final_pose'], (4, 4))]
    checked_mtre('pelvis start', poses[1], reference, points, initial_error(row))
    checked_mtre('pelvis result', poses[2], reference, points, row['final_mtre_mm'])
    return row, [project(points, p, camera['intrinsics'], True, height=256) for p in poses]


def run(args):
    numbers = json.loads(NUMBERS.read_text(encoding='utf-8'))
    exp66, vessel_zips = example_archives(args, numbers)
    plt, figures = style(), args.out_dir / 'figures'
    make_figure(numbers['bone'], numbers['vessels'], figures / 'fig2_pipeline.pdf')

    # Fig. 1
    row, points = pelvic_example(exp66, args.cache)
    cosine = gate_cosine(json.loads(GRADIENTS.read_text(encoding='utf-8')))
    draw_method(plt, np.load(args.stage, allow_pickle=False), row, points, cosine, figures / 'fig1_method.pdf')

    # Fig. 3
    cohorts, wide = {}, {}
    for label, dataset in (('Pelvis', 'deepfluoro'), ('Femur', 'femur')):
        cases = read_cases([exp66], f'full/{dataset}_', lambda r: r['case']['id'])
        cohorts[label], wide[label] = (ARMS66, capture_bins(cases, ARMS66)), wide_counts(cases, ARMS66)
        if wide[label]['success'] != numbers['bone'][dataset]['wide']:
            raise ValueError(f'{label}: wide successes {wide[label]} differ from the reported {numbers["bone"][dataset]["wide"]}')
        check_totals(label, cohorts[label][1], numbers['bone'][dataset]['success'], numbers['bone'][dataset]['n'])
    cases = read_cases(vessel_zips.values(), '', lambda r: r['subject'])
    cohorts['Vessels'], wide['Vessels'] = ((BASE, HYBRID), capture_bins(cases, (BASE, HYBRID))), wide_counts(cases, (BASE, HYBRID))
    check_totals('Vessels', cohorts['Vessels'][1], numbers['vessels']['success'], numbers['vessels']['n'])
    draw_capture(plt, cohorts, figures / 'fig3_capture.pdf')

    (femur, vessel), slices = companion_content(args, exp66, vessel_zips)
    draw_examples(plt, (femur[0], vessel[0]), figures / 'fig4a_examples.pdf')

    draw_loss(plt, slices, figures / 'fig4b_loss.pdf')

    evidence = dict(
        schema='DFVR-EMBC-REVISION-FIGURES-1',
        inputs=dict(numbers=sha256(NUMBERS), gradients=sha256(GRADIENTS), exp66=numbers['inputs']['exp66']['sha256'],
                    stage=sha256(args.stage), vessels={k: numbers['vessels']['archives'][k] for k in vessel_zips},
                    loss={dataset: digest for _, dataset, _, digest in LOSS}),
        fig1=dict(case=PELVIS, start='first wide', initial_mm=initial_error(row), final_mm=row['final_mtre_mm'],
                  candidates=row['candidate_counts'], stage_s=row['stage_times'],
                  femur_rotation_cosine=cosine),
        fig3={k: [dict(b, high=None if np.isinf(b['high']) else b['high']) for b in bins] for k, (_, bins) in cohorts.items()},
        wide=wide,
        fig4a={drawn[0]: offsets for drawn, offsets in (femur, vessel)},
        fig4b=dict(slice='depth translation by camera-x rotation, finest level, score minus the manual pose score',
                   views={label: view for label, _, view, _ in LOSS}, best_sample={k: best_sample(g) for k, g in slices}))
    write_lf(args.evidence, json.dumps(evidence, indent=2) + '\n')
    return evidence


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--exp66', type=Path, required=True, help='exp66 bone results zip')
    p.add_argument('--vessel-root', type=Path, required=True, help='folder of the vessel evidence archives')
    p.add_argument('--loss-root', type=Path, required=True, help='folder of the native loss-landscape runs')
    p.add_argument('--stage', type=Path, required=True, help='stages.npz from make_embc2027_fig1_example.py')
    p.add_argument('--cache', type=Path, required=True, help='folder for the public landmark and pose files')
    p.add_argument('--out-dir', type=Path, default=ROOT / 'paper/embc2027')
    p.add_argument('--evidence', type=Path, default=ROOT / 'docs/evidence/2026-12-19-revision-figures.json')
    e = run(p.parse_args())
    print(json.dumps({k: e[k] for k in ('fig1', 'fig4a', 'fig4b')}, indent=1))


if __name__ == '__main__':
    main()
