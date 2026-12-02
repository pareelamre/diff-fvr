"""Generate publication-quality EMBC 2027 figures directly from frozen GPU and CPU JSON records."""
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
    "axes.titlesize": 9.2,
    "axes.labelsize": 8.3,
    "legend.fontsize": 7.2,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "figure.dpi": 300,
})


def make_xvr_learning_figure():
    base = ROOT / "outputs" / "coverage-20261130" / "colab-t4-xvr-long-20261202"
    df = json.loads((base / "xvr_long_deepfluoro_subject01.json").read_text())
    fm = json.loads((base / "xvr_long_femur_subject01.json").read_text())
    lj = json.loads((base / "xvr_long_ljubljana_subject01.json").read_text())

    fig, axes = plt.subplots(1, 4, figsize=(13.2, 3.05), constrained_layout=True)

    colors = {
        "spatial_ncc_geo": "#1f77b4",
        "fourier_ncc_geo": "#d62728",
    }
    labels = {
        "spatial_ncc_geo": "Spatial DiffDRR",
        "fourier_ncc_geo": "2-Basis PoU-FVR (ours)",
    }

    specs = [
        (axes[0], df, "(a) DeepFluoro01 (Pelvis CT)"),
        (axes[1], fm, "(b) Femur01 (Cadaveric CT)"),
        (axes[2], lj, "(c) Ljubljana01 (3D-RA Vessels)"),
    ]
    for ax, data, title in specs:
        eq = data["equal_wall_time_comparison"]
        budget = eq["wall_budget_s"]
        for arm in ("spatial_ncc_geo", "fourier_ncc_geo"):
            d = data["arms"][arm]
            setup = d["setup_s"]
            xs = [setup + h["cum_wall_s"] for h in d["history"] if h["step"] > 0]
            ys = [h["val"]["median_mtre_mm"] for h in d["history"] if h["step"] > 0]
            ax.plot(xs, ys, marker="o", ms=3.5, lw=1.8, color=colors[arm], label=labels[arm])
        ax.axvline(budget, color="#444444", linestyle="--", lw=1.0, alpha=0.8)
        f_val = eq["fourier_val"]["median_mtre_mm"]
        s_val = eq["spatial_val_at_budget"]["median_mtre_mm"]
        ax.annotate(
            f"Equal time ({budget:.0f}s):\n{f_val:.1f} vs {s_val:.1f} mm",
            xy=(budget, f_val),
            xytext=(0.40, 0.72),
            textcoords="axes fraction",
            fontsize=6.8,
            bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#cccccc", alpha=0.92),
            arrowprops=dict(arrowstyle="->", color="#555555", lw=0.8),
        )
        ax.set_title(title)
        ax.set_xlabel("Wall Time incl. Setup (s)")
        ax.set_ylabel("Median Val mTRE (mm)")
        ax.grid(True, alpha=0.3)
        ax.legend(frameon=False, loc="upper right")

    # Panel D: Per-step latency breakdown (ms) across all 3 datasets
    ax = axes[3]
    groups = ["DF01\nSpat", "DF01\nFVR", "FM01\nSpat", "FM01\nFVR", "LJ01\nSpat", "LJ01\nFVR"]
    arms_seq = [
        df["arms"]["spatial_ncc_geo"],
        df["arms"]["fourier_ncc_geo"],
        fm["arms"]["spatial_ncc_geo"],
        fm["arms"]["fourier_ncc_geo"],
        lj["arms"]["spatial_ncc_geo"],
        lj["arms"]["fourier_ncc_geo"],
    ]
    tgt = [a["median_target_gen_s"] * 1000 for a in arms_seq]
    pred = [a["median_pred_render_s"] * 1000 for a in arms_seq]
    bwd = [a["median_loss_bwd_s"] * 1000 for a in arms_seq]
    net = [max(0.0, a["median_step_s"] * 1000 - t - p - b) for a, t, p, b in zip(arms_seq, tgt, pred, bwd)]
    x = np.arange(len(groups))
    w = 0.62
    ax.bar(x, tgt, w, label="Shared Target Gen", color="#9ecae1")
    ax.bar(x, pred, w, bottom=tgt, label="Pred Render", color="#d62728")
    b_bot = [t + p for t, p in zip(tgt, pred)]
    ax.bar(x, bwd, w, bottom=b_bot, label="Loss + Backward", color="#3182bd")
    n_bot = [t + p + b for t, p, b in zip(tgt, pred, bwd)]
    ax.bar(x, net, w, bottom=n_bot, label="ResNet-34 Fwd", color="#bdbdbd")
    for i, a in enumerate(arms_seq):
        tot = a["median_step_s"] * 1000
        ax.text(i, tot + 6, f"{tot:.0f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(groups, fontsize=7.0)
    ax.set_ylabel("Median Step Time (ms)")
    ax.set_title("(d) Step Breakdown (T4, B=24)")
    ax.set_ylim(0, max(a["median_step_s"] * 1000 for a in arms_seq) * 1.25)
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(frameon=False, loc="upper left", fontsize=6.5, ncol=2)

    out_path = OUT_DIR / "fig_xvr_learning.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print("WROTE", out_path)


def make_multi_anatomy_transfer_figure():
    s_pilot = json.loads((ROOT / "outputs/coverage-20261130/colab-t4-pilot-20261201/pilot-femur01/summary.json").read_text())
    s_ext = json.loads((ROOT / "outputs/coverage-20261130/colab-t4-batch-a-femur-ext-20261201/summary.json").read_text())
    s_f04 = json.loads((ROOT / "outputs/coverage-20261130/colab-t4-femur04-xvr-20261201/femur04-linearized/summary.json").read_text())
    s_lj = json.loads((ROOT / "outputs/coverage-20261130/colab-t4-ljubljana-20261202/summary.json").read_text())

    fem_by_subj = {}
    for s in (s_pilot, s_ext, s_f04):
        for c in s["cases"]:
            fem_by_subj[c["subject"]] = c

    methods = ["nanodrr-C64-FP32", "PoU-FVR+nanodrr-K4-FP32", "Random-nanodrr-K4-FP32"]
    m_labels = ["nanodrr-C64 (full)", "PoU-FVR+K4 (ours)", "Random-K4 (ctrl)"]
    m_colors = ["#1f77b4", "#d62728", "#8c8c8c"]

    fig, axes = plt.subplots(1, 3, figsize=(12.6, 3.25), constrained_layout=True)

    # Panel A: Cadaveric Femur (n=5) Search Latency with speedup annotations
    ax = axes[0]
    f_subjs = [f"subject0{i}" for i in range(1, 6)]
    x_f = np.arange(len(f_subjs))
    w = 0.26
    for idx, (m, lbl, col) in enumerate(zip(methods, m_labels, m_colors)):
        vals = [fem_by_subj[s]["methods"][m]["median_registration_s"] for s in f_subjs]
        bars = ax.bar(x_f + (idx - 1) * w, vals, w, label=lbl, color=col)
        if m == "PoU-FVR+nanodrr-K4-FP32":
            for b, s in zip(bars, f_subjs):
                sp = fem_by_subj[s]["methods"]["nanodrr-C64-FP32"]["median_registration_s"] / b.get_height()
                ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.5, f"{sp:.1f}x", ha="center", va="bottom", fontsize=6.8, fontweight="bold", color="#d62728")
    ax.set_xticks(x_f)
    ax.set_xticklabels(["F01\n(dev)", "F02\n(ext)", "F03\n(ext)", "F04\n(lin)", "F05\n(ext)"])
    ax.set_ylabel("Median Search Time (s)")
    ax.set_title("(a) Cadaveric Femur Latency (n=5, H=256)")
    ax.set_ylim(0, 68)
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(frameon=False, loc="upper left", fontsize=6.8)

    # Panel B: Ljubljana Cerebral DSA Vessels (n=10) Median mTRE (log scale)
    ax = axes[1]
    lj_cases = s_lj["cases"]
    x_l = np.arange(len(lj_cases))
    w_l = 0.27
    for idx, (m, lbl, col) in enumerate(zip(methods, m_labels, m_colors)):
        vals = [c["methods"][m]["median_mtre_mm"] for c in lj_cases]
        ax.bar(x_l + (idx - 1) * w_l, vals, w_l, label=lbl, color=col)
    ax.axhline(2.0, color="black", linestyle="--", lw=1.0, label="2.0 mm threshold")
    ax.set_xticks(x_l)
    ax.set_xticklabels([f"P{i:02d}" for i in range(1, 11)], fontsize=7.0)
    ax.set_ylabel("Median Final mTRE (mm)")
    ax.set_title("(b) Ljubljana Cerebral DSA Accuracy (n=10)")
    ax.set_yscale("log")
    ax.set_ylim(0.06, 65)
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(frameon=False, loc="upper right", fontsize=6.4, ncol=2)

    # Panel C: Ljubljana Cerebral DSA Vessels (n=10) Search Latency with speedup annotations
    ax = axes[2]
    for idx, (m, lbl, col) in enumerate(zip(methods, m_labels, m_colors)):
        vals = [c["methods"][m]["median_registration_s"] for c in lj_cases]
        bars = ax.bar(x_l + (idx - 1) * w_l, vals, w_l, label=lbl, color=col)
        if m == "PoU-FVR+nanodrr-K4-FP32":
            for b, c in zip(bars, lj_cases):
                sp = c["methods"]["nanodrr-C64-FP32"]["median_registration_s"] / b.get_height()
                ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 3.0, f"{sp:.0f}x", ha="center", va="bottom", fontsize=6.3, fontweight="bold", color="#d62728")
    ax.set_xticks(x_l)
    ax.set_xticklabels([f"P{i:02d}" for i in range(1, 11)], fontsize=7.0)
    ax.set_ylabel("Median Search Time (s)")
    ax.set_title("(c) Ljubljana DSA Latency (n=10, 21.8x med)")
    ax.set_ylim(0, 195)
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(frameon=False, loc="upper right", fontsize=6.8)

    out_path = OUT_DIR / "fig_multi_anatomy_transfer.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print("WROTE", out_path)


def make_cpu_edge_figure():
    cpu = json.loads((ROOT / "outputs/coverage-20261130/cpu-edge-benchmark-20261202/cpu_edge_summary.json").read_text())
    ds_list = cpu["datasets"]
    names = ["DeepFluoro\n(128x128)", "Femur\n(128x128)", "Ljubljana\n(128x165)"]
    x = np.arange(len(names))

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.85), constrained_layout=True)

    # Panel A: B=16 Fwd+Bwd Latency on pure CPU (log scale)
    ax = axes[0]
    w = 0.25
    sp_b16 = [d["per_batch"]["B16"]["spatial_fwd_bwd"]["median_ms"] for d in ds_list]
    po_b16 = [d["per_batch"]["B16"]["pou_fwd_bwd"]["median_ms"] for d in ds_list]
    tb_b16 = [d["per_batch"]["B16"]["two_basis_fwd_bwd"]["median_ms"] for d in ds_list]
    ax.bar(x - w, sp_b16, w, label="Spatial DiffDRR", color="#1f77b4")
    b_po = ax.bar(x, po_b16, w, label="PoU-FVR (ours)", color="#d62728")
    ax.bar(x + w, tb_b16, w, label="2-Basis PoU-FVR", color="#ff7f0e")
    for b, spv, pov in zip(b_po, sp_b16, po_b16):
        ax.text(b.get_x() + b.get_width() / 2, pov * 1.18, f"{spv/pov:.0f}x", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#d62728")
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_yscale("log")
    ax.set_ylim(50, 25000)
    ax.set_ylabel("Fwd + Bwd Latency (ms, log)")
    ax.set_title("(a) Pure-CPU B=16 Diff. Pass (i7-1260P)")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(frameon=False, loc="upper left", fontsize=6.6)

    # Panel B: Complete C=16 Multi-Start Search on pure CPU
    ax = axes[1]
    w2 = 0.32
    sp_c16 = [d["cpu_multistart_c16"]["spatial_c16_30step_est_s"] for d in ds_list]
    hy_c16 = [d["cpu_multistart_c16"]["hybrid_total_search_s"] for d in ds_list]
    setup_s = [d["pou_setup_s"] for d in ds_list]
    ax.bar(x - w2 / 2, sp_c16, w2, label="Spatial C=16 (30 steps)", color="#1f77b4")
    ax.bar(x + w2 / 2, hy_c16, w2, label="PoU-FVR+DiffDRR Hybrid", color="#d62728")
    ax.bar(x + w2 / 2, setup_s, w2, bottom=hy_c16, label="1-Time FFT Setup (<0.9s)", color="#ffbb78")
    for i, (s_v, h_v) in enumerate(zip(sp_c16, hy_c16)):
        ax.text(i + w2 / 2, h_v + setup_s[i] + 5, f"{s_v/h_v:.1f}x", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#d62728")
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylim(0, 300)
    ax.set_ylabel("Complete Search Time (s)")
    ax.set_title("(b) Pure-CPU C=16 Search (<3.7 GiB RAM)")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(frameon=False, loc="upper left", fontsize=6.5)

    out_path = OUT_DIR / "fig_cpu_edge.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print("WROTE", out_path)


if __name__ == "__main__":
    make_xvr_learning_figure()
    make_multi_anatomy_transfer_figure()
    make_cpu_edge_figure()
