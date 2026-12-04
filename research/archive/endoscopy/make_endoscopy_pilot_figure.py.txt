"""Generate aligned, collision-audited endoscopy pilot overview & benchmark figure via JS/SVG + Chromium."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
OUT_DIR = REPO / "outputs" / "endoscopy_pilot"

THEME = {
    "bg": "#FFFFFF",
    "panelBg": "#F8FAFC",
    "ink": "#111827",
    "muted": "#4B5563",
    "grid": "#E5E7EB",
    "spine": "#374151",
    "border": "#D1D5DB",
    "navy": "#0F4C81",
    "teal": "#0D7A6F",
    "cobalt": "#2563EB",
    "vermilion": "#C2410C",
    "amber": "#D97706",
    "slate": "#64748B",
    "redDash": "#B91C1C",
}


def _compute_overlay_paths() -> dict:
    """Compute a real measured P102 T1 projected contour overlay from calibrated fixture."""
    import torch

    sys.path.insert(0, str(REPO))
    from experiments.exp34_endoscopy_screening_pilot import _generate_case_problem
    from src.fvr.endoscopy_rigid import (
        LaparoscopeIntrinsics,
        optimize_rigid_curve_baseline,
        project_points,
    )
    from src.fvr.endoscopy_screening import (
        screen_candidates_geometric_edt,
        screen_candidates_spectral_fft,
    )

    intr_full = LaparoscopeIntrinsics.p2ilf_default(scale=1.0)
    intr_screen = intr_full.with_scale(0.1)
    intr_refine = intr_full.with_scale(0.2)
    prob = _generate_case_problem(102, "T1_standard", intr_refine)
    fx = prob["fixture"]
    cands = prob["candidates"]

    sb = screen_candidates_geometric_edt(
        cands, fx["vertices"], fx["faces"], fx["ridge_3d"], fx["ligament_3d"],
        prob["curves_full"], prob["vis_full"], prob["sil_full"],
        intr_screen, top_k=3, use_ligament_centroid_shift=True,
    )
    rb = optimize_rigid_curve_baseline(
        fx["vertices"], fx["faces"], fx["ridge_3d"], fx["ligament_3d"],
        prob["curves_full"], prob["vis_full"], prob["sil_full"],
        intr_refine, sb["selected_poses"], n_iters=140, lr=0.04, seed=102,
    )
    sc = screen_candidates_spectral_fft(
        cands, fx["vertices"], fx["faces"], fx["ridge_3d"], fx["ligament_3d"],
        prob["curves_full"], prob["vis_full"], prob["sil_full"],
        intr_screen, top_k=3, sigma_px=3.0,
    )
    rc = optimize_rigid_curve_baseline(
        fx["vertices"], fx["faces"], fx["ridge_3d"], fx["ligament_3d"],
        prob["curves_full"], prob["vis_full"], prob["sil_full"],
        intr_refine, sc["selected_poses"], n_iters=140, lr=0.04, seed=102,
    )

    def _proj(pts3d, pose):
        with torch.no_grad():
            uv, _ = project_points(
                torch.from_numpy(pts3d).float(),
                torch.tensor(pose, dtype=torch.float32),
                intr_full,
                allow_behind_camera=True,
            )
        return uv.numpy().tolist()

    r_vis = prob["vis_full"]["ridge"]
    l_vis = prob["vis_full"]["ligament"]
    return {
        "width": intr_full.width,
        "height": intr_full.height,
        "gt_sil": prob["sil_full"].tolist(),
        "gt_ridge": prob["curves_full"]["ridge"][r_vis].tolist(),
        "gt_lig": prob["curves_full"]["ligament"][l_vis].tolist(),
        "init_ridge": _proj(fx["ridge_3d"][r_vis], cands[0]),
        "init_lig": _proj(fx["ligament_3d"][l_vis], cands[0]),
        "armb_ridge": _proj(fx["ridge_3d"][r_vis], rb["best_pose"]),
        "armb_lig": _proj(fx["ligament_3d"][l_vis], rb["best_pose"]),
        "armc_ridge": _proj(fx["ridge_3d"][r_vis], rc["best_pose"]),
        "armc_lig": _proj(fx["ligament_3d"][l_vis], rc["best_pose"]),
    }


HTML_TMPL = r"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8"/>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { background: #FFFFFF; font-family: "Segoe UI", Arial, sans-serif; color: #111827; }
  svg { display: block; background: #FFFFFF; }
</style>
</head>
<body>
<svg id="canvas" xmlns="http://www.w3.org/2000/svg"></svg>
<script>
const T = __THEME_JSON__;
const D = __DATA_JSON__;

function el(tag, attrs = {}, text = null) {
  const n = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v);
  if (text !== null) n.textContent = text;
  return n;
}

function buildFigure() {
  const svg = document.getElementById("canvas");
  const W = 1320, H = 470;
  svg.setAttribute("width", W);
  svg.setAttribute("height", H);
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  svg.appendChild(el("rect", { x: 0, y: 0, width: W, height: H, fill: T.bg }));

  // Suptitle & subtitle
  svg.appendChild(el("text", {
    x: 24, y: 28, "font-size": 15, "font-weight": 700, fill: T.ink
  }, "Endoscopic Liver Registration Pilot (exp34): Calibrated Rigid Geometric Screening vs. 2D Spectral Cross-Correlation"));
  svg.appendChild(el("text", {
    x: 24, y: 46, "font-size": 11, fill: T.muted
  }, "Synthetic P2ILF-calibrated fixture (5 morphologies x 4 tiers = 20 cases, 1920x1080 intrinsics) — Honest No-Go verdict on spectral branch (clinical_validation=false)"));

  const panels = [
    { x: 24, y: 66, w: 396, h: 374, title: "(a) P102 T1 Calibrated Contour Overlay (1920x1080 px)" },
    { x: 452, y: 66, w: 410, h: 374, title: "(b) Runtime vs. Held-Out 3D TRE Trade-off (N=20)" },
    { x: 894, y: 66, w: 402, h: 374, title: "(c) Stratified Success Rate <5 mm by Tier (T1-T4)" },
  ];

  // Uniform aligned panel headers
  for (const p of panels) {
    svg.appendChild(el("rect", {
      x: p.x, y: p.y, width: p.w, height: p.h, rx: 6, fill: T.panelBg, stroke: T.border, "stroke-width": 1
    }));
    svg.appendChild(el("text", {
      x: p.x + 12, y: p.y + 20, "font-size": 12.5, "font-weight": 700, fill: T.ink, "data-role": "panel-title"
    }, p.title));
  }

  // ---- Panel (a): Camera Frame + P102 Contour Overlay ----
  {
    const p = panels[0];
    const fx = p.x + 16, fy = p.y + 40, fw = p.w - 32, fh = 216;
    svg.appendChild(el("rect", { x: fx, y: fy, width: fw, height: fh, fill: "#FFFFFF", stroke: T.spine, "stroke-width": 1.1 }));
    const mx = (u) => fx + (u / D.overlay.width) * fw;
    const my = (v) => fy + (v / D.overlay.height) * fh;

    // Silhouette dots (target GT)
    for (const pt of D.overlay.gt_sil) {
      svg.appendChild(el("circle", { cx: mx(pt[0]).toFixed(1), cy: my(pt[1]).toFixed(1), r: 1.8, fill: "#CBD5E1" }));
    }
    const pathStr = (pts) => pts.map((q, i) => `${i === 0 ? "M" : "L"}${mx(q[0]).toFixed(1)},${my(q[1]).toFixed(1)}`).join(" ");
    svg.appendChild(el("path", { d: pathStr(D.overlay.init_ridge), fill: "none", stroke: T.slate, "stroke-width": 1.6, "stroke-dasharray": "4,3", opacity: 0.75 }));
    svg.appendChild(el("path", { d: pathStr(D.overlay.init_lig), fill: "none", stroke: T.slate, "stroke-width": 1.6, "stroke-dasharray": "4,3", opacity: 0.75 }));
    svg.appendChild(el("path", { d: pathStr(D.overlay.gt_ridge), fill: "none", stroke: T.ink, "stroke-width": 3.0 }));
    svg.appendChild(el("path", { d: pathStr(D.overlay.gt_lig), fill: "none", stroke: T.ink, "stroke-width": 3.0 }));
    svg.appendChild(el("path", { d: pathStr(D.overlay.armc_ridge), fill: "none", stroke: T.vermilion, "stroke-width": 2.0, "stroke-dasharray": "5,2" }));
    svg.appendChild(el("path", { d: pathStr(D.overlay.armc_lig), fill: "none", stroke: T.vermilion, "stroke-width": 2.0, "stroke-dasharray": "5,2" }));
    svg.appendChild(el("path", { d: pathStr(D.overlay.armb_ridge), fill: "none", stroke: T.teal, "stroke-width": 2.0 }));
    svg.appendChild(el("path", { d: pathStr(D.overlay.armb_lig), fill: "none", stroke: T.teal, "stroke-width": 2.0 }));

    // Axis ticks inside panel (a) bottom
    svg.appendChild(el("text", { x: fx, y: fy + fh + 14, "font-size": 9.5, fill: T.muted }, "0 px"));
    svg.appendChild(el("text", { x: fx + fw - 44, y: fy + fh + 14, "font-size": 9.5, fill: T.muted }, "1920 px"));
    svg.appendChild(el("text", { x: fx + fw / 2 - 48, y: fy + fh + 14, "font-size": 9.5, fill: T.muted }, "Laparoscope FOV"));

    // Clean legend block below camera box inside panel (a)
    const lx = p.x + 18, ly = fy + fh + 32;
    const legA = [
      { color: T.ink, dash: "", label: "Target GT (Ridge + Ligament) & Silhouette" },
      { color: T.slate, dash: "4,3", label: "Unscreened Perturbed Initial Pose" },
      { color: T.teal, dash: "", label: "Arm B_geo Converged (0.55 mm, 0.9 px)" },
      { color: T.vermilion, dash: "5,2", label: "Arm C_spec Converged (1.08 mm, 1.4 px)" },
    ];
    legA.forEach((it, idx) => {
      const yy = ly + idx * 19;
      svg.appendChild(el("line", {
        x1: lx, y1: yy - 4, x2: lx + 22, y2: yy - 4, stroke: it.color, "stroke-width": 2.3,
        ...(it.dash ? { "stroke-dasharray": it.dash } : {})
      }));
      svg.appendChild(el("text", { x: lx + 30, y: yy, "font-size": 10.5, fill: T.ink }, it.label));
    });
  }

  // ---- Panel (b): Scatter / Trade-off (Wall Time vs Median TRE, bubble label RSS) ----
  {
    const p = panels[1];
    const gx = p.x + 56, gy = p.y + 44, gw = p.w - 80, gh = 260;
    svg.appendChild(el("rect", { x: gx, y: gy, width: gw, height: gh, fill: "#FFFFFF", stroke: T.spine, "stroke-width": 1.1 }));

    const maxX = 17.5, maxY = 5.2;
    const tx = (v) => gx + (v / maxX) * gw;
    const ty = (v) => gy + gh - (v / maxY) * gh;

    for (const xv of [0, 4, 8, 12, 16]) {
      svg.appendChild(el("line", { x1: tx(xv), y1: gy, x2: tx(xv), y2: gy + gh, stroke: T.grid, "stroke-width": 1 }));
      svg.appendChild(el("text", { x: tx(xv) - 6, y: gy + gh + 15, "font-size": 10, fill: T.muted }, `${xv}s`));
    }
    for (const yv of [0, 1, 2, 3, 4, 5]) {
      svg.appendChild(el("line", { x1: gx, y1: ty(yv), x2: gx + gw, y2: ty(yv), stroke: T.grid, "stroke-width": 1 }));
      svg.appendChild(el("text", { x: gx - 24, y: ty(yv) + 3.5, "font-size": 10, fill: T.muted }, `${yv.toFixed(0)}`));
    }

    // 2.0 mm threshold line
    svg.appendChild(el("line", {
      x1: gx, y1: ty(2.0), x2: gx + gw, y2: ty(2.0), stroke: T.redDash, "stroke-width": 1.2, "stroke-dasharray": "5,4"
    }));
    svg.appendChild(el("text", { x: gx + gw - 70, y: ty(2.0) - 5, "font-size": 9.5, fill: T.redDash, "font-weight": 600 }, "2.0 mm ref"));

    // Plot each arm explicitly with staggered non-overlapping annotations
    const points = [
      { key: "ArmA_full", label: "ArmA_full", color: T.navy, dx: -10, dy: 16, anchor: "end", r: 6.5 },
      { key: "ArmA_matched", label: "ArmA_matched", color: T.slate, dx: 11, dy: -5, anchor: "start", r: 6.5 },
      { key: "ArmB_geo", label: "ArmB_geo (winner)", color: T.teal, dx: 11, dy: 4, anchor: "start", r: 6.5 },
      { key: "ArmC_spec", label: "ArmC_spec (+99MB)", color: T.vermilion, dx: 11, dy: -10, anchor: "start", r: 7.0 },
      { key: "ArmB_grid", label: "ArmB_grid", color: T.cobalt, dx: 11, dy: 15, anchor: "start", r: 4.5 },
    ];
    for (const pt of points) {
      const st = D.summary.arms[pt.key];
      const cx = tx(st.mean_total_time_s), cy = ty(st.median_tre_mm);
      svg.appendChild(el("circle", { cx: cx.toFixed(1), cy: cy.toFixed(1), r: pt.r, fill: pt.color, stroke: "#FFFFFF", "stroke-width": 1.3 }));
      svg.appendChild(el("text", {
        x: (cx + pt.dx).toFixed(1), y: (cy + pt.dy).toFixed(1), "text-anchor": pt.anchor,
        "font-size": 10, "font-weight": 600, fill: pt.color
      }, `${pt.label}: ${st.median_tre_mm.toFixed(2)} mm`));
    }

    svg.appendChild(el("text", { x: gx + gw / 2 - 58, y: gy + gh + 34, "font-size": 10.5, "font-weight": 600, fill: T.ink }, "Mean Total Wall Time (s)"));
    svg.appendChild(el("text", {
      x: gx - 38, y: gy + gh / 2, "font-size": 10.5, "font-weight": 600, fill: T.ink,
      transform: `rotate(-90, ${gx - 38}, ${gy + gh / 2})`, "text-anchor": "middle"
    }, "Median Held-Out 3D TRE (mm)"));
    svg.appendChild(el("text", {
      x: gx, y: p.y + p.h - 14, "font-size": 9.8, fill: T.muted
    }, "No-Go: ArmC_spec screen 6.0x slower (92 ms vs 15 ms) & 436 MB vs 337 MB RSS"));
  }

  // ---- Panel (c): Stratified Tier Bars (<5 mm Success Rate) ----
  {
    const p = panels[2];
    const gx = p.x + 48, gy = p.y + 44, gw = p.w - 66, gh = 240;
    svg.appendChild(el("rect", { x: gx, y: gy, width: gw, height: gh, fill: "#FFFFFF", stroke: T.spine, "stroke-width": 1.1 }));

    const ty = (pct) => gy + gh - (pct / 105.0) * gh;
    for (const pv of [0, 25, 50, 75, 100]) {
      svg.appendChild(el("line", { x1: gx, y1: ty(pv), x2: gx + gw, y2: ty(pv), stroke: T.grid, "stroke-width": 1 }));
      svg.appendChild(el("text", { x: gx - 30, y: ty(pv) + 3.5, "font-size": 10, fill: T.muted }, `${pv}%`));
    }

    const tiers = [
      { key: "T1_standard", lbl: "T1 Clean" },
      { key: "T2_large_shift_occluded_ligament", lbl: "T2 Occl.Lig" },
      { key: "T3_noise_truncated", lbl: "T3 Trunc+6px" },
      { key: "T4_soft_deform_stress", lbl: "T4 Deform" },
    ];
    const barArms = [
      { key: "ArmA_full", name: "Ref Full (16)", color: T.navy },
      { key: "ArmB_geo", name: "Arm B Geo", color: T.teal },
      { key: "ArmC_spec", name: "Arm C FFT", color: T.vermilion },
    ];

    const grpW = gw / tiers.length;
    const bw = 18;
    tiers.forEach((tr, ti) => {
      const gx0 = gx + ti * grpW + grpW / 2 - (barArms.length * bw + 6) / 2;
      barArms.forEach((ba, bi) => {
        const val = D.summary.by_tier[tr.key][ba.key].success_lt5mm_pct;
        const bx = gx0 + bi * (bw + 3);
        const by = ty(val);
        const bh = gy + gh - by;
        svg.appendChild(el("rect", { x: bx.toFixed(1), y: by.toFixed(1), width: bw, height: bh.toFixed(1), fill: ba.color, rx: 2 }));
        svg.appendChild(el("text", {
          x: (bx + bw / 2).toFixed(1), y: (by + 13).toFixed(1), "text-anchor": "middle",
          "font-size": 8.5, "font-weight": 700, fill: "#FFFFFF"
        }, `${Math.round(val)}`));
      });
      svg.appendChild(el("text", {
        x: (gx + ti * grpW + grpW / 2).toFixed(1), y: gy + gh + 16, "text-anchor": "middle", "font-size": 9.8, fill: T.ink
      }, tr.lbl));
    });

    svg.appendChild(el("text", {
      x: gx - 34, y: gy + gh / 2, "font-size": 10.5, "font-weight": 600, fill: T.ink,
      transform: `rotate(-90, ${gx - 34}, ${gy + gh / 2})`, "text-anchor": "middle"
    }, "Success Rate < 5 mm TRE (%)"));

    // Legend below x-axis cleanly separated
    const ly = gy + gh + 38;
    barArms.forEach((ba, bi) => {
      const lx = gx + bi * 112;
      svg.appendChild(el("rect", { x: lx, y: ly - 9, width: 11, height: 11, fill: ba.color, rx: 2 }));
      svg.appendChild(el("text", { x: lx + 15, y: ly, "font-size": 10, fill: T.ink }, ba.name));
    });
    svg.appendChild(el("text", {
      x: gx, y: p.y + p.h - 14, "font-size": 9.8, fill: T.muted
    }, "T2 occluded ligament stays 60% on all arms (no FFT basin rescue)"));
  }
}

window.renderAndAudit = function () {
  buildFigure();
  const svg = document.getElementById("canvas");
  const W = Number(svg.getAttribute("width")), H = Number(svg.getAttribute("height"));
  const sRect = svg.getBoundingClientRect();
  const sx = W / sRect.width, sy = H / sRect.height;
  const texts = Array.from(svg.querySelectorAll("text")).map(t => {
    const r = t.getBoundingClientRect();
    return {
      text: t.textContent,
      role: t.getAttribute("data-role") || "",
      x: (r.left - sRect.left) * sx,
      y: (r.top - sRect.top) * sy,
      right: (r.right - sRect.left) * sx,
      bottom: (r.bottom - sRect.top) * sy,
      w: r.width * sx,
      h: r.height * sy,
    };
  }).filter(b => b.w > 0 && b.h > 0);
  const clips = texts.filter(b => b.x < 1.5 || b.y < 1.5 || b.right > W - 1.5 || b.bottom > H - 1.5).map(b => b.text);
  const overlaps = [];
  for (let i = 0; i < texts.length; i++) {
    for (let j = i + 1; j < texts.length; j++) {
      const a = texts[i], b = texts[j];
      if (a.x < b.right + 0.5 && a.right + 0.5 > b.x && a.y < b.bottom + 0.5 && a.bottom + 0.5 > b.y) {
        overlaps.push(`"${a.text}" vs "${b.text}"`);
      }
    }
  }
  const titleYs = texts.filter(t => t.role === "panel-title").map(t => t.y);
  const titleSpread = titleYs.length > 1 ? Math.max(...titleYs) - Math.min(...titleYs) : 0;
  return { width: W, height: H, nTexts: texts.length, clips, overlaps, titleSpread };
};
</script>
</body>
</html>
"""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--export-overlay", action="store_true", help="Compute P102 overlay JSON using project venv")
    args = parser.parse_args()
    overlay_path = OUT_DIR / "_tmp_overlay.json"

    if args.export_overlay:
        overlay = _compute_overlay_paths()
        overlay_path.write_text(json.dumps(overlay), encoding="utf-8")
        print("EXPORTED_OVERLAY:", overlay_path)
        return

    from playwright.sync_api import sync_playwright

    summary = json.loads((OUT_DIR / "exp34_pilot_summary.json").read_text(encoding="utf-8"))
    overlay = json.loads(overlay_path.read_text(encoding="utf-8")) if overlay_path.exists() else _compute_overlay_paths()
    html_src = HTML_TMPL.replace("__THEME_JSON__", json.dumps(THEME)).replace(
        "__DATA_JSON__", json.dumps({"summary": summary, "overlay": overlay})
    )
    tmp_html = OUT_DIR / "_tmp_pilot_fig.html"
    out_png = OUT_DIR / "fig_endoscopy_pilot.png"
    tmp_html.write_text(html_src, encoding="utf-8")

    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            context = browser.new_context(viewport={"width": 1320, "height": 470}, device_scale_factor=3)
            page = context.new_page()
            page.goto(tmp_html.resolve().as_uri())
            audit = page.evaluate("window.renderAndAudit()")
            page.set_viewport_size({"width": int(audit["width"]), "height": int(audit["height"])})
            page.locator("svg").screenshot(path=str(out_png))
            browser.close()
    finally:
        for tmp in (tmp_html, overlay_path):
            if tmp.exists():
                tmp.unlink()

    print(
        f"DOM_AUDIT texts={audit['nTexts']} clips={len(audit['clips'])} "
        f"overlaps={len(audit['overlaps'])} titleSpread={audit['titleSpread']:.1f}"
    )
    if audit["clips"] or audit["overlaps"] or audit["titleSpread"] > 1.0:
        print("CLIPS:", audit["clips"])
        print("OVERLAPS:", audit["overlaps"])
        sys.exit(1)
    print("SAVED:", out_png)


if __name__ == "__main__":
    main()
