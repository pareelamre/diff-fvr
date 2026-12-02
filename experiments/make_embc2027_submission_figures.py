"""EMBC 2027 submission figures, drawn only from archived evidence and a synthetic phantom.

Fig. 1  method overview: two-basis contrast decomposition rendered on a synthetic HU
        phantom (no clinical pixels), Fourier screening -> spatial polish, and the
        derivative qualification gate.
Fig. 2  acquired-pair transfer: every start's final mTRE per cohort and arm, plus
        paired full/hybrid time ratios.
Fig. 3  native XVR qualification probes and learned-start refinement outcomes.

Usage: python -m experiments.make_embc2027_submission_figures [--ljubljana-repaired DIR]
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
        ("raw", "Raw random top-4", C_RAW, "x"))
TEXT_W = 7.16  # IEEE two-column full text width, inches

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 7.2, "axes.titlesize": 7.6,
    "axes.labelsize": 7.2, "xtick.labelsize": 6.6, "ytick.labelsize": 6.6,
    "legend.fontsize": 6.4, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "lines.linewidth": 1.2,
    "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 400,
    "axes.spines.top": False, "axes.spines.right": False,
})


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print("WROTE", OUT / f"{name}.pdf")


def panel_label(ax, letter, x=-0.02, y=1.02):
    ax.text(x, y, f"({letter})", transform=ax.transAxes, fontsize=7.8, fontweight="bold",
            color=INK, ha="right", va="bottom")


# ---------------------------------------------------------------- evidence loaders
def _rows(method_record):
    return [(r["tier"], r["final_mtre_mm"]) for r in method_record["rows"]]


def load_transfer(ljubljana_repaired: Path | None):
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
    if ljubljana_repaired is not None:
        cases = []
        for path in sorted(ljubljana_repaired.glob("subject*/")):
            methods = {}
            for k in key_ddrr.values():
                result = json.loads((path / k / "result.json").read_text())
                record = result["methods"][k]
                res = json.loads((path / f"{k}.resources.json").read_text())
                record["worker_wall_s"] = res["worker_wall_s"]
                methods[k] = record
            cases.append(dict(subject=path.name, methods=methods))
        cohorts["Ljubljana DSA\n(repaired)"] = cohort(cases, key_ddrr, lambda c: c["subject"])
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


# ---------------------------------------------------------------- Fig. 2
def make_fig2(cohorts):
    names = list(cohorts)
    fig, axes = plt.subplots(1, 4, figsize=(TEXT_W, 2.15), gridspec_kw=dict(width_ratios=[1, 1, 1, 1.05]))
    rng = np.random.default_rng(20261202)
    for ax, name, letter in zip(axes[:3], names, "abc"):
        rows = cohorts[name]["rows"]
        for i, (arm, label, color, marker) in enumerate(ARMS):
            vals = rows[arm]
            for tier, fill in (("bounded", True), ("wide", False)):
                ys = np.array([v for t, v in vals if t == tier and v is not None], dtype=float)
                xs = i + (-0.13 if tier == "bounded" else 0.13) + rng.uniform(-0.07, 0.07, len(ys))
                kw = dict(s=11, lw=0.7, zorder=3)
                if marker == "x":
                    ax.scatter(xs, ys, marker="x", color=color, **kw)
                else:
                    ax.scatter(xs, ys, marker=marker, facecolor=color if fill else "white", edgecolor=color, **kw)
            ok = sum(1 for _, v in vals if v is not None and v < 2.0)
            ax.text(i, 140, f"{ok}/{len(vals)}", ha="center", va="bottom", fontsize=6.4, color=INK,
                    fontweight="bold" if arm != "raw" else "normal")
        ax.axhline(2.0, color=INK, lw=0.7, ls=(0, (3, 2)), zorder=1)
        ax.set_yscale("log")
        ax.set_ylim(0.08, 260)
        ax.set_yticks([0.1, 1, 10, 100], ["0.1", "1", "10", "100"])
        ax.minorticks_off()
        ax.set_xlim(-0.55, 2.55)
        ax.set_xticks(range(3), ["Full", "Hybrid", "Raw\nrand."])
        ax.grid(axis="y", color=GRID, lw=0.5, which="major")
        ax.set_title(f"({letter}) " + name.replace("\n", " "), color=INK, loc="left")
        if letter == "a":
            ax.set_ylabel("Final mTRE (mm)")
            ax.text(2.55, 2.25, "2 mm", ha="right", va="bottom", fontsize=5.8, color=INK2)
        else:
            ax.set_yticklabels([])
    # legend for tiers/arms
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], marker="o", ls="", mfc=C_FULL, mec=C_FULL, ms=4, label="bounded start"),
               Line2D([], [], marker="o", ls="", mfc="white", mec=C_FULL, ms=4, label="wide start")]
    axes[0].legend(handles=handles, loc="lower left", frameon=False, handletextpad=0.2, borderaxespad=0.1)

    ax = axes[3]
    for i, name in enumerate(names):
        c = cohorts[name]
        xs = i + rng.uniform(-0.09, 0.09, len(c["search_ratio"]))
        ax.scatter(xs - 0.16, c["search_ratio"], marker="D", s=10, facecolor=C_HYB, edgecolor=C_HYB, lw=0.5, zorder=3)
        if c["wall_ratio"]:
            xw = i + rng.uniform(-0.09, 0.09, len(c["wall_ratio"]))
            ax.scatter(xw + 0.16, c["wall_ratio"], marker="D", s=10, facecolor="white", edgecolor=C_HYB, lw=0.8, zorder=3)
        else:
            ax.text(i + 0.16, 1.25, "n/a", ha="center", fontsize=5.6, color=INK2, rotation=90)
    ax.axhline(1.0, color=INK2, lw=0.6)
    ax.set_yscale("log")
    ax.set_ylim(0.8, 60)
    ax.set_yticks([1, 2, 5, 10, 20, 50], ["1", "2", "5", "10", "20", "50"])
    ax.set_xticks(range(len(names)), ["Femur", "DF\nextra", "Lj.\nDSA"])
    ax.set_xlim(-0.55, len(names) - 0.45)
    ax.grid(axis="y", color=GRID, lw=0.5)
    ax.set_ylabel("Full / hybrid time ratio (×)")
    ax.set_title("(d) Full/hybrid cost per case", color=INK, loc="left")
    handles = [Line2D([], [], marker="D", ls="", mfc=C_HYB, mec=C_HYB, ms=3.5, label="warm search"),
               Line2D([], [], marker="D", ls="", mfc="white", mec=C_HYB, ms=3.5, label="complete worker")]
    ax.legend(handles=handles, loc="upper right", frameon=False, handletextpad=0.2, borderaxespad=0.1)
    fig.subplots_adjust(wspace=0.12, left=0.07, right=0.995, top=0.86, bottom=0.17)
    pos = ax.get_position()
    ax.set_position([pos.x0 + 0.045, pos.y0, pos.width - 0.045, pos.height])
    save(fig, "fig2_transfer")


# ---------------------------------------------------------------- Fig. 3
def make_fig3():
    native = json.loads((EVIDENCE / "2026-12-02-native500.json").read_text())
    fig = plt.figure(figsize=(TEXT_W, 2.2))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.4], wspace=0.3, left=0.065, right=0.995, top=0.86, bottom=0.17)
    cfg_style = {2: ("#2a78d6", "o"), 4: ("#eb6834", "s")}
    for k, ds in enumerate(native["datasets"]):
        ax = fig.add_subplot(gs[0, k])
        ax.add_patch(plt.Rectangle((0, 0), 1.05, 1.05, color="#e8f0fb", zorder=0, lw=0))
        for cfg in ds["qualification"]["configurations"]:
            color, marker = cfg_style[cfg["blocks"]]
            fp32 = cfg["precision"] == "float32"
            rot = [r["rotation_cosine"] for r in cfg["rows"]]
            tr = [r["translation_cosine"] for r in cfg["rows"]]
            ax.scatter(rot, tr, marker=marker, s=12, facecolor=color if fp32 else "white", edgecolor=color,
                       lw=0.7, zorder=3, alpha=0.9)
            ax.scatter([np.median(rot)], [np.median(tr)], marker="+", s=60, color=color, lw=1.4, zorder=4)
        ax.axvline(0.8, color=INK, lw=0.7, ls=(0, (3, 2)))
        ax.axhline(0.5, color=INK, lw=0.7, ls=(0, (3, 2)))
        ax.axvline(0, color=INK2, lw=0.5)
        ax.axhline(0, color=INK2, lw=0.5)
        ax.set_xlim(-1.05, 1.05); ax.set_ylim(-1.05, 1.05)
        ax.set_xticks([-1, -0.5, 0, 0.5, 1]); ax.set_yticks([-1, -0.5, 0, 0.5, 1])
        ax.set_xlabel(r"rotation cosine (Fourier vs. spatial $\nabla$)")
        if k == 0:
            ax.set_ylabel("translation cosine")
        name = "DeepFluoro01" if ds["dataset"] == "deepfluoro" else "Femur01"
        ax.set_title(f"({'ab'[k]}) {name}: 0/4 configs qualify", color=INK, loc="left")
        if k == 0:
            from matplotlib.lines import Line2D
            hs = [Line2D([], [], marker="o", ls="", mfc=cfg_style[2][0], mec=cfg_style[2][0], ms=3.5, label=r"$2^3$ slabs"),
                  Line2D([], [], marker="s", ls="", mfc=cfg_style[4][0], mec=cfg_style[4][0], ms=3.5, label=r"$4^3$ slabs"),
                  Line2D([], [], marker="o", ls="", mfc="white", mec=INK2, ms=3.5, label="BF16 (filled: FP32)"),
                  Line2D([], [], marker="+", ls="", color=INK2, ms=6, label="config. median")]
            ax.legend(handles=hs, loc="lower left", frameon=False, handletextpad=0.1, borderaxespad=0.1, fontsize=5.6)

    # (c) learned-start refinement
    ax = fig.add_subplot(gs[0, 2])
    methods = (("spatial-C64", "Full", C_FULL, "o"), ("fourier-screen-K4", "Hybrid", C_HYB, "s"),
               ("random-screened-K4", "Scr.\nrand.", "#b7b5ae", "^"), ("random-K4", "Raw\nrand.", C_RAW, "x"))
    rng = np.random.default_rng(7)
    for d, ds in enumerate(native["datasets"]):
        refs = ds["refinements"]
        for i, (m, label, color, marker) in enumerate(methods):
            x = d * 4.6 + i
            rows = [r for r in refs if r["method"] == m]
            ok = [r["final_mtre_mm"] for r in rows if r["status"] == "ok" and r.get("final_mtre_mm") is not None]
            rejected = len(rows) - len(ok)
            xs = x + rng.uniform(-0.18, 0.18, len(ok))
            if marker == "x":
                ax.scatter(xs, ok, marker="x", color=color, s=12, lw=0.8, zorder=3)
            else:
                ax.scatter(xs, ok, marker=marker, facecolor=color, edgecolor=color, s=12, lw=0.5, zorder=3)
            if rejected:
                ax.text(x, 0.12, f"{rejected}✗", ha="center", va="bottom", fontsize=5.8, color="#b23b0f")
            succ = sum(v < 2 for v in ok)
            ax.text(x, 260, f"{succ}/{len(rows)}", ha="center", va="bottom", fontsize=6.0, color=INK)
        ax.text(d * 4.6 + 1.5, 900, "DeepFluoro01" if ds["dataset"] == "deepfluoro" else "Femur01",
                ha="center", va="bottom", fontsize=6.6, color=INK, fontweight="bold")
    ax.axhline(2.0, color=INK, lw=0.7, ls=(0, (3, 2)))
    ax.set_yscale("log")
    ax.set_ylim(0.1, 2000)
    ax.set_yticks([0.1, 1, 10, 100], ["0.1", "1", "10", "100"])
    ax.minorticks_off()
    ax.set_xticks([d * 4.6 + i for d in range(2) for i in range(4)], [m[1] for m in methods] * 2, fontsize=5.5)
    ax.set_xlim(-0.6, 8.2)
    ax.axvline(3.8, color=GRID, lw=0.8)
    ax.grid(axis="y", color=GRID, lw=0.5)
    ax.set_ylabel("Final mTRE (mm)")
    ax.set_title("(c) Learned single-view starts", color=INK, loc="left")
    save(fig, "fig3_qualification")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ljubljana-repaired", type=Path, help="extracted DFVR-LJ-REPAIRED-COHORT-1 results root")
    p.add_argument("--skip-fig1", action="store_true", help="skip the CPU phantom render")
    args = p.parse_args()
    if not args.skip_fig1:
        make_fig1(render_phantom_panels())
    make_fig2(load_transfer(args.ljubljana_repaired))
    make_fig3()


if __name__ == "__main__":
    main()
