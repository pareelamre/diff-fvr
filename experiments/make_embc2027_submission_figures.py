"""EMBC 2027 submission figures, drawn only from archived evidence and a synthetic phantom.

Fig. 1  method overview: two-basis contrast decomposition rendered on a synthetic HU
        phantom (no clinical pixels), Fourier screening -> spatial polish, and the
        derivative qualification gate.
Fig. 2  acquired-pair transfer: every start's final mTRE per cohort and arm, plus
        paired full/hybrid time ratios.
Fig. 3  native XVR qualification probes and learned-start refinement outcomes.

Usage: python -m experiments.make_embc2027_submission_figures [--ljubljana-repaired DIR [DIR ...]]
Without --ljubljana-repaired the vessel panel shows the exploratory batch, labelled so.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "paper" / "embc2027" / "figures"
EVIDENCE = ROOT / "docs" / "evidence"

# Validated (dataviz validate_palette, light, all-pairs): blue/orange categorical,
# neutral gray reserved for the raw-random control (also marked with a distinct shape).
C_FULL, C_HYB, C_RAW = "#2a78d6", "#eb6834", "#7d7c78"
INK, INK2, GRID = "#1b1b1a", "#52514e", "#e4e3df"
ARMS = (("full", "Full spatial (64)", C_FULL, "o"),
        ("hybrid", "Fourier screen + spatial top-4", C_HYB, "s"),
        ("raw", "Random 4 + spatial refine", C_RAW, "^"))
TEXT_W = 7.16  # IEEE two-column full text width, inches

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 8,
    "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "legend.fontsize": 7.5, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "lines.linewidth": 1.2,
    "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 400,
    "axes.spines.top": False, "axes.spines.right": False,
})


def save(fig, name, output=None):
    output = OUT if output is None else Path(output)
    output.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(output / f"{name}.{ext}", bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print("WROTE", output / f"{name}.pdf")


def panel_label(ax, letter, x=-0.02, y=1.02):
    ax.text(x, y, f"({letter})", transform=ax.transAxes, fontsize=7.8, fontweight="bold",
            color=INK, ha="right", va="bottom")


# ---------------------------------------------------------------- evidence loaders
def _rows(method_record):
    return [(r["tier"], r["final_mtre_mm"]) for r in method_record["rows"]]


def load_transfer(ljubljana_repaired):
    transfer = json.loads((EVIDENCE / "2026-12-02-transfer.json").read_text())
    dfviews = json.loads((EVIDENCE / "2026-12-02-dfviews.json").read_text())
    key_nano = {"full": "nanodrr-C64-FP32", "hybrid": "PoU-FVR+nanodrr-K4-FP32", "raw": "Random-nanodrr-K4-FP32"}
    key_ddrr = {"full": "DiffDRR-C64-FP32", "hybrid": "PoU-FVR+DiffDRR-K4-FP32", "raw": "Random-DiffDRR-K4-FP32"}

    def cohort(cases, keys, label_fn, wall=True):
        out = dict(rows={a: [] for a in keys}, search_ratio=[], wall_ratio=[], case_labels=[])
        for case in cases:
            m = case["methods"]
            for arm, k in keys.items():
                out["rows"][arm] += _rows(m[k])
            out["search_ratio"].append(m[keys["full"]]["median_registration_s"] / m[keys["hybrid"]]["median_registration_s"])
            if wall:
                out["wall_ratio"].append(m[keys["full"]]["worker_wall_s"] / m[keys["hybrid"]]["worker_wall_s"])
            out["case_labels"].append(label_fn(case))
        return out

    femur = sorted(transfer["femur"], key=lambda c: c["subject"])
    cohorts = {
        "Femur": cohort(femur, key_nano, lambda c: c["subject"]),
        "DeepFluoro\nextra pairs": cohort(sorted(dfviews["deepfluoro_extra_views"]["cases"], key=lambda c: c["id"]),
                                         key_nano, lambda c: c["id"]),
    }
    if ljubljana_repaired:
        # Same validated loader as the paper numbers: freeze digest, roles, trial completeness.
        from experiments.make_embc2027_numbers import load_ljubljana
        freeze, records, _, missing, _ = load_ljubljana(list(ljubljana_repaired))
        if missing:
            raise ValueError(f"Repaired vessel cohort incomplete: {missing}")
        cases = [dict(subject=s, methods={key_ddrr[arm]: records[arm][s] for arm in key_ddrr})
                 for s in freeze["subjects"] if freeze["roles"][s] == "cohort_evaluation"]
        cohorts["Ljubljana DSA"] = cohort(cases, key_ddrr, lambda c: c["subject"])
    else:
        base = ROOT / "outputs/coverage-20261130/colab-t4-ljubljana-20261202"
        cases = [json.loads((base / f"ljubljana_subject{i:02d}.json").read_text()) for i in range(1, 11)]
        cohorts["Ljubljana DSA\n(exploratory)"] = cohort(cases, key_nano, lambda c: c["subject"], wall=False)
    return cohorts


# ---------------------------------------------------------------- Fig. 1
def _phantom(n=64, spacing=2.0):
    """Deterministic synthetic HU phantom: fat/muscle body with gas pockets, bone shell and two bones."""
    import torch
    z, y, x = torch.meshgrid(*(torch.linspace(-1, 1, n),) * 3, indexing="ij")
    hu = torch.full((n, n, n), -1000.0)
    body = (x / .78) ** 2 + (y / .62) ** 2 + (z / .85) ** 2 <= 1
    hu[body] = -90.0                                    # fat
    muscle = (x / .66) ** 2 + (y / .52) ** 2 + (z / .80) ** 2 <= 1
    hu[muscle] = 45 + 20 * x[muscle]
    for cx, cy, cz, r in ((-.05, .30, .35, .13), (.10, -.28, -.30, .11)):
        gas = ((x - cx) ** 2 + (y - cy) ** 2 + (z - cz) ** 2) <= r ** 2
        hu[gas] = -650.0                                # bowel gas sets the soft-tissue floor m
    shell = ((x / .60) ** 2 + (y / .46) ** 2 <= 1) & ((x / .54) ** 2 + (y / .40) ** 2 > 1) & (z.abs() < .55)
    hu[shell] = 700 + 120 * z[shell]
    b1 = ((x - .20) / .14) ** 2 + ((y + .05) / .16) ** 2 + ((z - .05) / .55) ** 2 <= 1
    b2 = ((x + .24) / .11) ** 2 + ((y - .10) / .12) ** 2 + ((z + .10) / .40) ** 2 <= 1
    hu[b1] = 950 + 150 * z[b1]
    hu[b2] = 1200 - 100 * y[b2]
    return hu, spacing


def render_phantom_panels():
    """Return HU slice, basis slices and two-basis PoU-FVR renders at c in {1,5,10}."""
    import torch
    import torchio as tio
    from diffdrr.data import transform_hu_to_density
    from diffdrr.drr import DRR
    from diffdrr.pose import convert
    from src.fvr.xvr_learning import ContrastDecomposedPoUFVR, decompose_hu_density_bases

    hu, sp = _phantom()
    n = hu.shape[0]
    b0, b1, stats = decompose_hu_density_bases(hu)
    affine = np.diag([-sp, -sp, sp, 1.0])
    affine[:3, 3] = [sp * (n - 1) / 2, sp * (n - 1) / 2, -sp * (n - 1) / 2]
    subject = tio.Subject(volume=tio.ScalarImage(tensor=hu[None], affine=affine),
                          density=tio.ScalarImage(tensor=transform_hu_to_density(hu, 1.0)[None], affine=affine),
                          mask=None)
    subject.reorient = torch.tensor([[1., 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1]])
    H = 96
    drr = DRR(subject, sdd=1020.0, height=H, delx=2.6)
    fourier = ContrastDecomposedPoUFVR.from_diffdrr_subject(subject, grid_blocks=(2, 2, 2), block_res=48,
                                                            pad_mult=2, use_triton=False)
    lattice = fourier.cache_diffdrr_geometry(drr, H)
    pose = convert(torch.tensor([[math.radians(180), math.radians(14), math.radians(-8)]]),
                   torch.tensor([[0.0, 700.0, 0.0]]), parameterization="euler_angles", convention="ZXY")
    renders = {}
    with torch.no_grad():
        for c in (1.0, 5.0, 10.0):
            renders[c] = fourier.forward_from_lattice(pose.matrix, lattice, contrast=c)[0, 0].numpy()
    mid = n // 2
    return dict(hu=hu[:, mid].numpy(), b0=b0[:, mid].numpy(), b1=b1[:, mid].numpy(), renders=renders)


def _box(fig, x, y, w, h, title, body=None, face="#f4f3f0", edge="#c9c7c1", title_color=INK):
    fig.patches.append(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.004,rounding_size=0.012",
                                      transform=fig.transFigure, facecolor=face, edgecolor=edge, lw=0.6, zorder=-10))
    fig.text(x + 0.008, y + h - 0.012, title, fontsize=7.4, fontweight="bold", color=title_color, va="top")
    if body:
        fig.text(x + 0.008, y + h - 0.075, body, fontsize=6.2, color=INK2, va="top", linespacing=1.35)


def _arrow(fig, p, q, color=INK2, style="-|>", lw=0.9, rad=0.0):
    fig.patches.append(FancyArrowPatch(p, q, transform=fig.transFigure, arrowstyle=style, mutation_scale=7,
                                       color=color, lw=lw, connectionstyle=f"arc3,rad={rad}"))


def make_fig1(panels):
    W, H = TEXT_W, 2.55
    fig = plt.figure(figsize=(W, H))
    side = 0.108                      # image width as a fraction of figure width
    tall = side * W / H               # same physical height -> square pixels

    def img(x, y, data, title, vmin=None, vmax=None):
        ax = fig.add_axes([x, y, side, tall])
        ax.imshow(data, cmap="gray", vmin=vmin, vmax=vmax, interpolation="nearest", origin="lower")
        ax.set_xticks([]); ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(True); spine.set_color("#c9c7c1"); spine.set_linewidth(0.5)
        ax.set_title(title, fontsize=6.3, color=INK, pad=2)
        return ax

    # (a) two-basis decomposition -------------------------------------------------
    _box(fig, 0.0, 0.0, 0.535, 1.0, "(a) Exact two-basis contrast decomposition")
    top, bottom = 0.475, 0.055
    img(0.012, top, panels["hu"], "CT $H$ (HU)", -1000, 1300)
    _arrow(fig, (0.124, top + tall / 2), (0.146, top + tall / 2))
    img(0.150, top, panels["b0"], "$B_0$ soft tissue")
    img(0.266, top, panels["b1"], "$B_1$ bone")
    fig.text(0.386, top + tall - 0.005, r"$\rho(H;c)=\dfrac{B_0+c\,B_1}{V(c)}$", fontsize=7.4, color=INK, va="top")
    fig.text(0.386, top + tall - 0.165, "exact for all $c\\geq1$", fontsize=5.9, color=INK2, va="top")
    fig.text(0.386, top + 0.005, "cache PoU slab spectra\nof $B_0$, $B_1$ once per CT", fontsize=5.8,
             color=INK, va="bottom", linespacing=1.3, fontweight="bold")
    for i, c in enumerate((1.0, 5.0, 10.0)):
        r = panels["renders"][c]
        img(0.012 + 0.124 * i, bottom, (r - r.min()) / (r.max() - r.min() + 1e-9), f"render, $c={int(c)}$")
    fig.text(0.386, bottom + tall - 0.01, r"$\mathcal{P}_\theta(\rho)=\{\mathcal{P}_\theta(B_0)$",
             fontsize=6.6, color=INK, va="top")
    fig.text(0.386, bottom + tall - 0.09, r"$\;\;+\,c\,\mathcal{P}_\theta(B_1)\}/V(c)$", fontsize=6.6,
             color=INK, va="top")
    fig.text(0.386, bottom + 0.0, "linear in density:\nno 3D FFT per draw;\ncone-beam projection\nstays approximate",
             fontsize=5.7, color=INK2, va="bottom", linespacing=1.25)
    _arrow(fig, (0.455, top - 0.01), (0.455, top - 0.07))

    # (b) screening -> refinement ---------------------------------------------------
    x0 = 0.548
    _box(fig, x0, 0.43, 0.452, 0.57, "(b) Pose search: Fourier screening, spatial polish")
    steps = [("64 candidate\nposes", "#ffffff"), ("PoU-FVR\nscreen, 35 it.", "#fde6dc"),
             ("rank by\nimage loss", "#ffffff"), ("spatial polish\ntop-4, 20 it.", "#dfeafa")]
    bx = x0 + 0.012
    for i, (label, face) in enumerate(steps):
        fig.patches.append(FancyBboxPatch((bx, 0.62), 0.086, 0.19, boxstyle="round,pad=0.004,rounding_size=0.01",
                                          transform=fig.transFigure, facecolor=face, edgecolor="#c9c7c1", lw=0.5))
        fig.text(bx + 0.043, 0.715, label, ha="center", va="center", fontsize=5.9, color=INK, linespacing=1.25)
        if i < len(steps) - 1:
            _arrow(fig, (bx + 0.088, 0.715), (bx + 0.108, 0.715))
        bx += 0.110
    fig.text(x0 + 0.012, 0.545, "Controls: full spatial search (64 cand., 50 it.); raw-random top-4 polish.",
             fontsize=5.6, color=INK2)
    fig.text(x0 + 0.012, 0.47, "Cohorts: pelvis (DeepFluoro), cadaveric femur, cerebral 3D-RA/2D-DSA.",
             fontsize=5.6, color=INK2)

    # (c) qualification gate --------------------------------------------------------
    _box(fig, x0, 0.0, 0.452, 0.405, "(c) Training-loss qualification gate (native XVR)")
    lines = [(r"compare $\nabla_\theta\mathcal{L}$ through PoU-FVR vs. spatial renderer", INK),
             (r"36 probes/dataset: 3 poses $\times$ $c\in\{1,5,10\}$ $\times$ $\{2^3,4^3\}$ $\times$ {FP32, BF16}", INK2),
             (r"pass: $\geq$80% probes with both cosines $>0$, median rot $\geq0.8$,", INK2),
             (r"median trans $\geq0.5$, and autograd = self finite differences", INK2)]
    for k, (t, col) in enumerate(lines):
        fig.text(x0 + 0.012, 0.300 - k * 0.058, t, fontsize=5.8, color=col)
    fig.text(x0 + 0.012, 0.035, "fail → no Fourier training; spatial controls only", fontsize=6.0,
             color="#b23b0f", fontweight="bold")
    save(fig, "fig1_method_overview")


def _norm(img, lo=1, hi=99):
    a, b = np.percentile(img, [lo, hi])
    return np.clip((img - a) / (b - a + 1e-9), 0, 1)


def _smooth(img, sigma=1.6):
    r = int(3 * sigma)
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    img = np.apply_along_axis(lambda v: np.convolve(np.pad(v, r, mode='edge'), k, mode='valid'), 0, img)
    return np.apply_along_axis(lambda v: np.convolve(np.pad(v, r, mode='edge'), k, mode='valid'), 1, img)


def _edges(drr, pct=93.0):
    """Smoothed gradient-magnitude field of a DRR and the level drawn as its bone contour."""
    gy, gx = np.gradient(_smooth(_norm(drr)))
    g = _smooth(np.hypot(gx, gy), 1.0)
    return g, np.percentile(g, pct)


def make_fig1_example(stage_dir, private_output):
    """Explicit private preview; acquired pixels never become a default public asset."""
    import hashlib
    private_output = Path(private_output).resolve()
    public = (ROOT / 'paper').resolve()
    if private_output == public or public in private_output.parents:
        raise ValueError('Real-case previews must stay outside public paper assets')
    if any((private_output / ('fig1_method_overview.' + ext)).exists() for ext in ('pdf', 'png')):
        raise FileExistsError('Refusing to overwrite an existing private preview')
    data = np.load(stage_dir / 'stages.npz', allow_pickle=False)
    meta = json.loads((stage_dir / 'stages.json').read_text(encoding='utf-8'))
    native = json.loads((EVIDENCE / '2026-12-02-native500.json').read_text(encoding='utf-8'))
    femur = next(d for d in native['datasets'] if d['dataset'] == 'femur')
    cfg = next(c for c in femur['qualification']['configurations']
               if c['blocks'] == 2 and c['precision'] == 'float32')
    cos_med = float(np.median([r['rotation_cosine'] for r in cfg['rows']]))
    probes = sum(len(c['rows']) for c in femur['qualification']['configurations'])
    W, H = TEXT_W, 3.3
    fig = plt.figure(figsize=(W, H))
    green, orange, dark = '#13b26e', C_HYB, '#3d3c39'

    def tile(x, y, w, image, title=None, overlay=None, color=green, frame=None, vmin=None, vmax=None, sub=None,
             lw=0.5, corner=None):
        h = w * W / H
        ax = fig.add_axes([x, y, w, h])
        ax.imshow(image if vmin is not None else _norm(image), cmap='gray', vmin=vmin, vmax=vmax,
                  interpolation='bilinear')
        if overlay is not None:
            g, level = _edges(overlay)
            ax.contour(g, levels=[level], colors=[color], linewidths=lw)
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(True); s.set_linewidth(1.3 if frame else 0.4); s.set_color(frame or '#c9c7c1')
        if title:
            ax.set_title(title, fontsize=7.0, color=INK, pad=2, linespacing=1.15)
        if sub:
            ax.text(0.5, -0.03, sub, transform=ax.transAxes, ha='center', va='top', fontsize=6.2, color=INK,
                    fontweight='bold')
        if corner:
            ax.text(0.05, 0.94, corner, transform=ax.transAxes, ha='left', va='top', fontsize=4.8, color='white',
                    bbox=dict(boxstyle='square,pad=0.15', fc='black', ec='none', alpha=0.55))
        return ax

    # ---------------- (a) contrast-decomposed rendering of the real CT -----------------------
    _box(fig, 0.0, 0.545, 0.705, 0.455, '(a) Two cached spectra render the CT at any bone contrast')
    s, y_top = 0.083, 0.585
    hu, b0, b1 = data['slices']
    tile(0.012, y_top, s, hu, 'CT slice (HU)', vmin=-1000, vmax=1500)
    _arrow(fig, (0.012 + s + 0.003, y_top + 0.095), (0.012 + s + 0.018, y_top + 0.095))
    tile(0.115, y_top, s, b0, r'Basis $B_0$')
    tile(0.203, y_top, s, b1, r'Basis $B_1$')
    fig.text(0.159, 0.875, r'$\rho(H;c)=\dfrac{B_0+c\,B_1}{V(c)}$  exact', fontsize=6.6, color=INK, ha='center',
             va='center')
    fig.text(0.300, y_top + 0.115, 'PoU slab\nspectra of\n$B_0$, $B_1$,\ncached once', fontsize=5.7, color=INK,
             ha='left', va='center', linespacing=1.2)
    _arrow(fig, (0.372, y_top + 0.095), (0.395, y_top + 0.095))
    for i, c in enumerate((1, 5, 10)):
        tile(0.40 + i * 0.097, y_top, s, data['contrast'][i], f'DRR, $c={c}$')
    fig.text(0.545, 0.875, r'$\mathcal{P}_\theta(\rho)=\{\mathcal{P}_\theta(B_0)+c\,\mathcal{P}_\theta(B_1)\}/V(c)$',
             fontsize=6.4, color=INK, ha='center', va='center')
    fig.text(0.545, 0.838, 'no new 3D FFT per contrast draw; bone brightens with $c$', fontsize=5.6, color=INK2,
             ha='center', va='center')

    # ---------------- (c) qualification gate ----------------------------------------------
    _box(fig, 0.715, 0.545, 0.285, 0.455, '(c) Pose-gradient fidelity')
    ax = fig.add_axes([0.722, 0.585, 0.108, 0.108 * W / H])
    ax.set_xlim(-0.12, 1.15); ax.set_ylim(-0.2, 1.08); ax.axis('off')
    ang = math.acos(cos_med)
    ax.annotate('', xy=(1, 0), xytext=(0, 0), arrowprops=dict(arrowstyle='-|>', color=C_FULL, lw=1.4))
    ax.annotate('', xy=(math.cos(ang), math.sin(ang)), xytext=(0, 0),
                arrowprops=dict(arrowstyle='-|>', color=orange, lw=1.4))
    ax.text(1.02, -0.07, r'$\nabla\mathcal{L}$ spatial', color=C_FULL, fontsize=5.6, ha='right', va='top')
    ax.text(math.cos(ang) + 0.05, math.sin(ang) - 0.02, r'$\nabla\mathcal{L}$ Fourier', color=orange, fontsize=5.6,
            va='center')
    th = np.linspace(0, ang, 20)
    ax.plot(0.3 * np.cos(th), 0.3 * np.sin(th), color=INK2, lw=0.6)
    ax.text(0.34, 0.12, f'cos {cos_med:.2f}', fontsize=7, color=INK)
    fig.text(0.732, 0.875, f'Native XVR loss; {probes} probes/dataset', fontsize=7, color=INK2,
             va='top', linespacing=1.2)
    fig.text(0.855, 0.775, 'Spatial and Fourier\npose gradients\ncan disagree', fontsize=7, color=INK2, va='top', linespacing=1.25)
    fig.text(0.855, 0.64, 'Training benefit\nnot established', fontsize=7, color='#b23b0f',
             va='top', fontweight='bold', linespacing=1.2)
    fig.text(0.722, 0.558, 'Femur01, $2^3$ slabs, FP32', fontsize=6.5, color=INK2)

    # ---------------- (b) one acquired start, stage by stage --------------------------------
    _box(fig, 0.0, 0.0, 1.0, 0.525, '(b) Fourier screening followed by spatial refinement: acquired pelvic fluoroscopy')
    x = data['xray']
    w, yb = 0.148, 0.08
    th_tile = w * W / H
    tile(0.012, yb, w, x, 'start pose\n(projected bone edges)', overlay=data['drr_initial'],
         sub=f"{meta['mtre_initial']:.1f} mm")
    _arrow(fig, (0.012 + w + 0.004, yb + th_tile / 2), (0.012 + w + 0.020, yb + th_tile / 2))
    tw, gx0, gap = 0.057, 0.186, 0.006
    t_h = tw * W / H
    order = list(range(4)) + [8, 20, 40, 63]
    fig.text(gx0 + 2 * (tw + gap) - gap / 2, yb + th_tile + 0.012, 'Fourier screen: 64 candidates, 35 it.,\nranked by image loss',
             fontsize=6.0, color=INK, ha='center', va='bottom', linespacing=1.15)
    for k, idx in enumerate(order):
        r, cidx = divmod(k, 4)
        yy = yb + th_tile - t_h - r * (t_h + 0.045)
        tile(gx0 + cidx * (tw + gap), yy, tw, data['thumbs'][idx], frame=orange if idx < 4 else None,
             corner=f'#{idx + 1}')
        fig.text(gx0 + cidx * (tw + gap) + tw / 2, yy - 0.006,
                 f"{meta['candidate_mtre_after_screen'][idx]:.0f} mm", fontsize=5.0, color=INK2, ha='center', va='top')
    xa = gx0 + 4 * (tw + gap) + 0.004
    _arrow(fig, (xa, yb + th_tile / 2), (xa + 0.016, yb + th_tile / 2))
    x2 = xa + 0.021
    tile(x2, yb, w, x, 'best screened\ncandidate', overlay=data['drr_screened'], color=orange,
         sub=f"{meta['mtre_screened_best']:.1f} mm")
    _arrow(fig, (x2 + w + 0.004, yb + th_tile / 2), (x2 + w + 0.020, yb + th_tile / 2))
    x3 = x2 + w + 0.025
    tile(x3, yb, w, x, 'after spatial polish\n(top 4, 20 it.)', overlay=data['drr_final'], color=C_FULL,
         sub=f"{meta['mtre_final']:.2f} mm")
    x4 = x3 + w + 0.035
    tile(x4, yb, w, x, 'control: 4 random\ncandidates, same polish', overlay=data['drr_random'], color=dark, lw=0.55,
         sub=f"{meta['mtre_random_final']:.1f} mm")
    fig.add_artist(plt.Line2D([x4 - 0.017, x4 - 0.017], [yb - 0.02, yb + th_tile + 0.04], transform=fig.transFigure,
                              color='#c9c7c1', lw=0.6, ls=(0, (2, 2))))
    from matplotlib.lines import Line2D
    fig.legend(handles=[Line2D([], [], color=col, label=label, lw=1.5)
                        for col, label in ((green, 'Initial pose'), (orange, 'Fourier screening'),
                                           (C_FULL, 'Spatial refinement'), (dark, 'Random control'))],
               loc='lower center', bbox_to_anchor=(.5, -.035), ncol=4, frameon=False,
               handlelength=1.2, columnspacing=1.5, fontsize=7)
    save(fig, 'fig1_method_overview', private_output)
    sources = [stage_dir / 'stages.npz', stage_dir / 'stages.json', EVIDENCE / '2026-12-02-native500.json']
    provenance = dict(private_preview=True, sources={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
                      stage_metadata=meta, cosine=cos_med, probe_count=probes)
    (private_output / 'fig1-preview-provenance.json').write_text(json.dumps(provenance, indent=2), encoding='utf-8')


# ---------------------------------------------------------------- Fig. 2
def make_fig2(cohorts):
    """One shared method/start legend; no data are covered by legend boxes."""
    from matplotlib.lines import Line2D
    names = list(cohorts)
    fig, axes = plt.subplots(1, 4, figsize=(TEXT_W, 2.65),
                             gridspec_kw=dict(width_ratios=[1, 1, 1, 1.12]))
    rng = np.random.default_rng(20261202)
    short_names = ['Femur', 'Pelvis: new views', 'Cerebral DSA']
    for ax, name, title, letter in zip(axes[:3], names, short_names, 'abc'):
        for i, (arm, label, color, marker) in enumerate(ARMS):
            for tier, fill in (('bounded', True), ('wide', False)):
                ys = np.array([v for t, v in cohorts[name]['rows'][arm]
                               if t == tier and v is not None], dtype=float)
                xs = i + (-.12 if fill else .12) + rng.uniform(-.06, .06, len(ys))
                ax.scatter(xs, ys, marker=marker, s=17, lw=.8, zorder=3,
                           facecolor=color if fill else 'white', edgecolor=color)
        ax.axhline(2., color=INK, lw=.9, ls=(0, (3, 2)), zorder=1)
        ax.set_yscale('log'); ax.set_ylim(.08, 260)
        ax.set_yticks([.1, 1, 10, 100], ['0.1', '1', '10', '100']); ax.minorticks_off()
        ax.set_xlim(-.5, 2.5)
        ax.set_xticks(range(3), ['Full', 'Hybrid', 'Random'])
        ax.grid(axis='y', color=GRID, lw=.6)
        ax.set_title(f'({letter}) {title}', loc='left', pad=7)
        if letter == 'a':
            ax.set_ylabel('Final mTRE (mm; log scale)')
        else:
            ax.set_yticklabels([])
    ax = axes[3]
    for i, name in enumerate(names):
        c = cohorts[name]
        for offset, key, fill in ((-.13, 'search_ratio', True), (.13, 'wall_ratio', False)):
            values = c[key]
            xs = i + offset + rng.uniform(-.06, .06, len(values))
            ax.scatter(xs, values, marker='D', s=17, facecolor=C_HYB if fill else 'white',
                       edgecolor=C_HYB, lw=.8, zorder=3)
    ax.axhline(1., color=INK2, lw=.8)
    ax.set_ylim(0, 24); ax.set_yticks([0, 5, 10, 15, 20])
    ax.set_xticks(range(3), ['Femur', 'Pelvis', 'DSA'])
    ax.set_xlim(-.5, 2.5); ax.grid(axis='y', color=GRID, lw=.6)
    ax.set_ylabel('Full / hybrid time (×)')
    ax.set_title('(d) Speedup per case', loc='left', pad=7)
    handles = [Line2D([], [], marker='D', ls='', mfc=C_HYB, mec=C_HYB, ms=4, label='Search only'),
               Line2D([], [], marker='D', ls='', mfc='white', mec=C_HYB, ms=4, label='Including setup')]
    ax.legend(handles=handles, loc='upper left', bbox_to_anchor=(-.05, -.24),
              frameon=False, handletextpad=.4, borderaxespad=0, fontsize=7)
    methods = [Line2D([], [], marker=m, ls='', color=c, ms=4, label=label)
               for _, label, c, m in ARMS]
    tiers = [Line2D([], [], marker='o', ls='', mfc=INK2, mec=INK2, ms=4, label='Bounded start'),
             Line2D([], [], marker='o', ls='', mfc='white', mec=INK2, ms=4, label='Wide start'),
             Line2D([], [], color=INK, ls=(0, (3, 2)), label='2 mm study criterion')]
    fig.legend(handles=methods+tiers, loc='lower left', bbox_to_anchor=(.045, -.005),
               ncol=3, frameon=False, columnspacing=1.2, handletextpad=.5, fontsize=7.1)
    fig.subplots_adjust(wspace=.16, left=.075, right=.995, top=.88, bottom=.31)
    pos=ax.get_position(); ax.set_position([pos.x0+.042, pos.y0, pos.width-.042, pos.height])
    save(fig, 'fig2_transfer')


def make_fig3():
    """Gradient comparison, with the full visual key outside the two panels."""
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    native = json.loads((EVIDENCE / '2026-12-02-native500.json').read_text(encoding='utf-8'))
    fig, axes = plt.subplots(1, 2, figsize=(TEXT_W, 2.45))
    cfg_style = {2: (C_FULL, 'o'), 4: (C_HYB, 's')}
    for k, ds in enumerate(native['datasets']):
        ax = axes[k]
        ax.add_patch(plt.Rectangle((0, 0), 1.05, 1.05, color='#e8f0fb', zorder=0, lw=0))
        for cfg in ds['qualification']['configurations']:
            color, marker = cfg_style[cfg['blocks']]
            fp32 = cfg['precision'] == 'float32'
            rot = [r['rotation_cosine'] for r in cfg['rows']]
            tr = [r['translation_cosine'] for r in cfg['rows']]
            ax.scatter(rot, tr, marker=marker, s=24, facecolor=color if fp32 else 'white',
                       edgecolor=color, lw=.9, zorder=3, alpha=.9)
            ax.scatter([np.median(rot)], [np.median(tr)], marker='+', s=85, color=color, lw=1.6, zorder=4)
        ax.axvline(.8, color=INK, lw=.9, ls=(0,(3,2)))
        ax.axhline(.5, color=INK, lw=.9, ls=(0,(3,2)))
        ax.axvline(0, color=INK2, lw=.6); ax.axhline(0, color=INK2, lw=.6)
        ax.set_xlim(-1.05,1.05); ax.set_ylim(-1.05,1.05)
        ax.set_xticks([-1,-.5,0,.5,1]); ax.set_yticks([-1,-.5,0,.5,1])
        ax.set_xlabel('Rotation gradient cosine')
        ax.set_ylabel('Translation gradient cosine')
        name = 'DeepFluoro01' if ds['dataset']=='deepfluoro' else 'Femur01'
        ax.set_title(f"({'ab'[k]}) {name}", loc='left', pad=6)
    handles = [Line2D([],[],marker='o',ls='',color=C_FULL,ms=5,label=r'$2^3$ slabs'),
               Line2D([],[],marker='s',ls='',color=C_HYB,ms=5,label=r'$4^3$ slabs'),
               Line2D([],[],marker='o',ls='',mfc=INK2,mec=INK2,ms=5,label='FP32 spectra'),
               Line2D([],[],marker='o',ls='',mfc='white',mec=INK2,ms=5,label='BF16 spectra'),
               Line2D([],[],marker='+',ls='',color=INK2,ms=7,label='Configuration median'),
               Line2D([],[],color=INK,ls=(0,(3,2)),label='Required median cosine'),
               Patch(facecolor='#e8f0fb',label='Both cosines positive')]
    fig.legend(handles=handles, loc='center left', bbox_to_anchor=(.735,.5), frameon=False,
               handletextpad=.5, labelspacing=.65, fontsize=7.5)
    fig.subplots_adjust(left=.075,right=.71,bottom=.22,top=.88,wspace=.55)
    save(fig,'fig3_qualification')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ljubljana-repaired", type=Path, nargs="+", help="extracted DFVR-LJ-REPAIRED-COHORT-1 result roots")
    p.add_argument("--skip-fig1", action="store_true", help="skip Fig. 1")
    p.add_argument("--fig1-example", type=Path, help="explicit acquired-image input for a private preview only")
    p.add_argument("--private-preview-output", type=Path, help="required with --fig1-example; outside public assets")
    args = p.parse_args()
    if bool(args.fig1_example) != bool(args.private_preview_output):
        p.error("--fig1-example and --private-preview-output must be supplied together")
    if not args.skip_fig1:
        if args.fig1_example:
            make_fig1_example(args.fig1_example, args.private_preview_output)
        else:
            make_fig1(render_phantom_panels())
    make_fig2(load_transfer(args.ljubljana_repaired))
    make_fig3()


if __name__ == "__main__":
    main()
