"""Generate publication-quality EMBC 2027 figures directly from frozen Tesla T4 JSON records."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "paper" / "embc2027"
OUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.labelsize": 8.5,
    "legend.fontsize": 7.5,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "figure.dpi": 300,
})


def make_xvr_learning_figure():
    base = ROOT / "outputs" / "coverage-20261130" / "colab-t4-femur04-xvr-20261201" / "xvr-learning"
    df = json.loads((base / "xvr_learning_deepfluoro_subject01.json").read_text())
    fm = json.loads((base / "xvr_learning_femur_subject01.json").read_text())

    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.5), constrained_layout=True)

    colors = {
        "spatial_ncc_geo": "#1f77b4",
        "fourier_ncc_geo": "#d62728",
        "spatial_full_mask": "#7f7f7f",
    }
    labels = {
        "spatial_ncc_geo": "Spatial (mNCC+Geo)",
        "fourier_ncc_geo": "2-Basis PoU-FVR (mNCC+Geo)",
        "spatial_full_mask": "Spatial + Mask Dice (ref)",
    }

    for ax, data, title, leg_loc in [
        (axes[0], df, "DeepFluoro01 (development)", "upper right"),
        (axes[1], fm, "Femur01 (development)", "upper right"),
    ]:
        for arm in ("spatial_ncc_geo", "fourier_ncc_geo", "spatial_full_mask"):
            d = data["arms"][arm]
            setup = d["setup_s"]
            xs = [setup + h["cum_wall_s"] for h in d["history"] if h["step"] > 0]
            ys = [h["val"]["median_mtre_mm"] for h in d["history"] if h["step"] > 0]
            ax.plot(xs, ys, marker="o", ms=4, lw=1.8, color=colors[arm], label=labels[arm])
        ax.set_title(title)
        ax.set_xlabel("Elapsed Wall Time incl. Setup (s)")
        ax.set_ylabel("Median validation mTRE (mm)")
        ax.grid(True, alpha=0.3)
        ax.legend(frameon=False, loc=leg_loc)

    # Panel 3: Per-step latency breakdown (ms)
    ax = axes[2]
    groups = ["DeepFluoro01\nSpatial", "DeepFluoro01\n2-Basis FVR", "Femur01\nSpatial", "Femur01\n2-Basis FVR"]
    arms_seq = [
        df["arms"]["spatial_ncc_geo"],
        df["arms"]["fourier_ncc_geo"],
        fm["arms"]["spatial_ncc_geo"],
        fm["arms"]["fourier_ncc_geo"],
    ]
    tgt = [a["median_target_gen_s"] * 1000 for a in arms_seq]
    pred = [a["median_pred_render_s"] * 1000 for a in arms_seq]
    bwd = [a["median_loss_bwd_s"] * 1000 for a in arms_seq]
    net = [max(0.0, a["median_step_s"] * 1000 - t - p - b) for a, t, p, b in zip(arms_seq, tgt, pred, bwd)]
    x = np.arange(len(groups))
    w = 0.55
    ax.bar(x, tgt, w, label="Spatial Target Gen (shared)", color="#9ecae1")
    ax.bar(x, pred, w, bottom=tgt, label="Pred-Image Render", color="#d62728")
    b_bot = [t + p for t, p in zip(tgt, pred)]
    ax.bar(x, bwd, w, bottom=b_bot, label="Loss + Backward + Step", color="#3182bd")
    n_bot = [t + p + b for t, p, b in zip(tgt, pred, bwd)]
    ax.bar(x, net, w, bottom=n_bot, label="ResNet-34 Forward", color="#bdbdbd")
    for i, a in enumerate(arms_seq):
        tot = a["median_step_s"] * 1000
        ax.text(i, tot + 6, f"{tot:.0f} ms", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(groups)
    ax.set_ylabel("Median Step Time (ms)")
    ax.set_title("Per-Step Breakdown (Tesla T4, B=24)")
    ax.set_ylim(0, max(a["median_step_s"] * 1000 for a in arms_seq) * 1.22)
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(frameon=False, loc="upper left", fontsize=6.8)

    out_path = OUT_DIR / "fig_xvr_learning.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print("WROTE", out_path)


def make_femur_transfer_figure():
    s_pilot = json.loads((ROOT / "outputs/coverage-20261130/colab-t4-pilot-20261201/pilot-femur01/summary.json").read_text())
    s_ext = json.loads((ROOT / "outputs/coverage-20261130/colab-t4-batch-a-femur-ext-20261201/summary.json").read_text())
    s_f04 = json.loads((ROOT / "outputs/coverage-20261130/colab-t4-femur04-xvr-20261201/femur04-linearized/summary.json").read_text())

    by_subj = {}
    for s in (s_pilot, s_ext, s_f04):
        for c in s["cases"]:
            by_subj[c["subject"]] = c

    subjects = ["subject01", "subject02", "subject03", "subject04", "subject05"]
    labels_x = ["F01\n(dev)", "F02\n(ext)", "F03\n(ext)", "F04\n(lin)", "F05\n(ext)"]
    methods = ["nanodrr-C64-FP32", "PoU-FVR+nanodrr-K4-FP32", "Random-nanodrr-K4-FP32"]
    m_labels = ["nanodrr-C64 (full search)", "PoU-FVR+nanodrr-K4 (ours)", "Random-K4 (control)"]
    m_colors = ["#1f77b4", "#d62728", "#7f7f7f"]

    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.6), constrained_layout=True)

    x = np.arange(len(subjects))
    w = 0.25

    # Panel A: Bounded mTRE (mean of 2 bounded starts) with 2mm threshold line
    ax = axes[0]
    for idx, (m, lbl, col) in enumerate(zip(methods, m_labels, m_colors)):
        vals = []
        for s in subjects:
            b_rows = [r["final_mtre_mm"] for r in by_subj[s]["methods"][m]["rows"] if r["tier"] == "bounded"]
            vals.append(float(np.mean(b_rows)))
        ax.bar(x + (idx - 1) * w, vals, w, label=lbl, color=col)
    ax.axhline(2.0, color="black", linestyle="--", lw=1.0, label="2.0 mm study criterion")
    ax.set_xticks(x)
    ax.set_xticklabels(labels_x)
    ax.set_ylabel("Mean Bounded Final mTRE (mm)")
    ax.set_title("Cadaveric Femur Bounded-Start Accuracy (n=5)")
    ax.set_yscale("log")
    ax.set_ylim(0.25, 75)
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(frameon=False, loc="upper left", fontsize=7.0, ncol=2)

    # Panel B: Median complete registration search time (s)
    ax = axes[1]
    for idx, (m, lbl, col) in enumerate(zip(methods, m_labels, m_colors)):
        vals = [by_subj[s]["methods"][m]["median_registration_s"] for s in subjects]
        bars = ax.bar(x + (idx - 1) * w, vals, w, label=lbl, color=col)
        if m == "PoU-FVR+nanodrr-K4-FP32":
            for b, s in zip(bars, subjects):
                sp = by_subj[s]["methods"]["nanodrr-C64-FP32"]["median_registration_s"] / b.get_height()
                ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.2, f"{sp:.1f}x", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#d62728")
    ax.set_xticks(x)
    ax.set_xticklabels(labels_x)
    ax.set_ylabel("Median Complete Search Time (s)")
    ax.set_title("Registration Search Latency on Tesla T4 (H=256)")
    ax.set_ylim(0, 72)
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(frameon=False, loc="upper left", fontsize=7.0)

    out_path = OUT_DIR / "fig_femur_transfer.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print("WROTE", out_path)


def make_transfer_coverage_figure():
    """Show every specimen/pair across all three public datasets; avoid pooling starts."""
    evidence = json.loads((ROOT / "docs/evidence/2026-12-02-transfer.json").read_text())
    dfviews = json.loads((ROOT / "docs/evidence/2026-12-02-dfviews.json").read_text())
    femur = sorted(evidence["femur"], key=lambda item: item["subject"])
    df_cases = sorted(dfviews["deepfluoro_extra_views"]["cases"], key=lambda item: item["subject"])
    vessels = evidence["ljubljana"]["methods"]
    fig, axes = plt.subplots(
        1, 3, figsize=(7.1, 2.35),
        gridspec_kw={"width_ratios": [1.0, 1.15, 1.65]},
        constrained_layout=True,
    )
    panels = (
        (
            axes[0],
            "Femur (n=5)",
            ["F01*", "F02", "F03", "F04†", "F05"],
            [c["methods"]["nanodrr-C64-FP32"]["below_2mm"] for c in femur],
            [c["methods"]["PoU-FVR+nanodrr-K4-FP32"]["below_2mm"] for c in femur],
            [c["methods"]["Random-nanodrr-K4-FP32"]["below_2mm"] for c in femur],
        ),
        (
            axes[1],
            "DeepFluoro extra pairs (n=6)",
            [f"S{i}" for i in range(1, 7)],
            [c["methods"]["nanodrr-C64-FP32"]["below_2mm"] for c in df_cases],
            [c["methods"]["PoU-FVR+nanodrr-K4-FP32"]["below_2mm"] for c in df_cases],
            [c["methods"]["Random-nanodrr-K4-FP32"]["below_2mm"] for c in df_cases],
        ),
        (
            axes[2],
            "Ljubljana vessels (explor., n=10)",
            [str(i) for i in range(1, 11)],
            [s["below_2mm"] for s in vessels[0]["per_subject"]],
            [s["below_2mm"] for s in vessels[1]["per_subject"]],
            [s["below_2mm"] for s in vessels[2]["per_subject"]],
        ),
    )
    for idx, (ax, title, labels, full, hybrid, random) in enumerate(panels):
        x = np.arange(len(labels))
        ax.bar(x - .18, full, .36, label="Full spatial", color="#32688e")
        ax.bar(x + .18, hybrid, .36, label="Fourier + spatial", color="#cf6848")
        ax.plot(x, random, "ko", markersize=3, label="Raw random + polish", clip_on=False)
        ax.set_xticks(x, labels)
        ax.set_yticks(range(5))
        ax.set_ylim(-.15, 4.75)
        if idx == 0:
            ax.set_ylabel("Starts < 2 mm (/4)")
        ax.set_xlabel("Specimen / subject")
        ax.set_title(title, fontsize=8.8)
        ax.grid(axis="y", alpha=.2)
    axes[0].legend(frameon=False, loc="upper left", ncol=1, fontsize=6.2)
    path = OUT_DIR / "fig_transfer_coverage.png"
    fig.savefig(path, dpi=300)
    plt.close(fig)
    print("WROTE", path)


def make_native_control_figure():
    """Plot actual native controls; rejected Fourier training has no invented curve."""
    evidence = json.loads((ROOT / "docs/evidence/2026-12-02-native500.json").read_text())
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.3), constrained_layout=True)
    labels = {"native_ncc_geo": "Native spatial NCC + geo", "native_full_mask": "Native spatial + mask reference"}
    for ax, dataset in zip(axes, evidence["datasets"]):
        for model in dataset["models"]:
            history = model["history"]
            ax.plot([row["step"] for row in history],
                    [row["validation"]["median_mtre_mm"] for row in history],
                    marker="o", markersize=3, label=labels[model["arm"]])
        title = "DeepFluoro" if dataset["dataset"] == "deepfluoro" else "Femur"
        ax.set_title(title + "01 (development)")
        ax.set_xlabel("Training updates")
        ax.set_ylabel("Validation mTRE (mm)")
        ax.grid(alpha=.25)
        ax.legend(frameon=False, fontsize=6.5)
    path = OUT_DIR / "fig_native_controls.png"
    fig.savefig(path, dpi=300)
    plt.close(fig)
    print("WROTE", path)


if __name__ == "__main__":
    make_xvr_learning_figure()
    make_femur_transfer_figure()
    make_transfer_coverage_figure()
    make_native_control_figure()
