> Historical record. Quantitative claims and implementation assumptions are unvalidated; read [the integration erratum](ARCHIVE_STATUS.md) before use. The original wording below is retained for provenance.

# Phase 3 & Phase 5 Stage Decision: Rigid Laparoscopic Liver Registration Pilot (`exp34`)

Assessed: 17 November 2026  
Branch: `codex/endoscopy-pilot` (`target_source = synthetic_p2ilf_calibrated`, `clinical_validation = false`)  
Artifact ledger: `outputs/endoscopy_pilot/exp34_pilot_cases.csv`, `outputs/endoscopy_pilot/exp34_pilot_summary.json`

---

## 1. Executive Decision (Pre-Declared Gate Evaluation)

- **Proposed Spectral Branch (`Arm C_spec`: Band-limited 2D FFT Shift-Marginalized Screen): NO-GO (Rejected & Terminated).**
  - Under controlled multi-start evaluation against shared candidate pools (`B=16`, `K=3`, `N=20` cases across 5 synthetic liver morphologies × 4 difficulty tiers), the pure geometric screen (`Arm B_geo`: ligament centroid shift + precomputed 2D EDT lookup, zero FFTs) ran **6.0× faster in screening** (`0.015 s` vs `0.092 s`), used **98.9 MB less peak host RSS** (`336.8 MB` vs `435.7 MB`), ran **faster end-to-end** (`2.94 s` vs `3.24 s`), achieved **better overall median TRE (`2.21 mm` vs `3.00 mm`)**, and **outperformed `Arm C_spec` on held-out morphologies (`P104–P105`)** (`1.96 mm` vs `2.27 mm` median TRE, `87.5% < 5 mm` tied, `50.0% < 2 mm` tied).
  - Crucially, on the `T2_large_shift_occluded_ligament` tier where `Arm C_spec` was hypothesized to shine via shift-equivariant cross-correlation, `Arm C_spec` tied `Arm B_geo` at **`60.0% < 5 mm`** (`0.90 mm` / `3.70 px` vs `0.80 mm` / `2.15 px`), failing on the exact same two `P101`/`P104` rotational basins (`15.01 mm`, `13.43 mm`).
  - As derived prior to implementation (`docs/endoscopy/spectral_hypothesis.md`), 2D spectral cross-correlation is mathematically equivalent by Parseval's Theorem to Gaussian-blurred spatial correlation and adds `O(hw log hw)` splat+FFT overhead without solving perspective self-occlusion.

- **Secondary Engineering Finding (`Arm B_geo` vs Unscreened References):**
  - Geometric candidate screening (`Arm B_geo`) recovers most of the full unscreened reference ceiling (`Arm A_full`: `1.88 mm` median TRE, `80.0% < 5 mm`) in **`2.94 s` vs `15.72 s` (`5.3×` total wall-time reduction)** and beats equal-time random starts (`Arm A_matched`: `4.32 mm` median TRE, `60.0% < 5 mm`, `3.30 s`). This is useful engineering triage on CPU, **not** a novel Fourier method.

- **Phase 5 Scope Gate (Deformation / 3D–3D / Separate LaTeX Paper): STOP AT PILOT.**
  - Consistent with `GEMINI_ENDOSCOPY_PLAN.md` §Phase 5, because the spectral hypothesis failed pre-declared Phase 3 criteria and patient P2ILF data remains gated on Synapse `syn63704392` (`HTTP 403`), **do not** expand into soft-tissue biomechanics, segmentation training, 3D–3D liver registration, or a separate manuscript unless real patient access is authorized later. Keep all approved X-ray manuscripts (`codex/journal-submission`) and submission archives untouched.

---

## 2. Quantitative Results (`exp34`, `N=20` Cases: `P101–P103` Dev, `P104–P105` Held-Out)

### Table 1: Overall Controlled Comparison (`target_source = synthetic_p2ilf_calibrated`, CPU Windows Workstation)

| Arm | Pool → `K` | Prep+Screen (s) | Total Time (s) | Peak RSS (MB) | Retention (%) | Median / Mean TRE (mm) | Median RPE (px) | `< 5 mm` (%) | `< 2 mm` (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`ArmA_full`** (Unscreened ref) | 16 → 16 | 0.000 | 15.72 | 337.1 | 55.0% | **1.88** / 4.48 | 6.87 | 80.0% | **50.0%** |
| **`ArmA_matched`** (Matched random) | 16 → 3 | 0.000 | 3.30 | 337.2 | 10.0% | 4.32 / 8.08 | 7.77 | 60.0% | 30.0% |
| **`ArmB_geo`** (EDT + Centroid) | 16 → 3 | **0.015** | **2.94** | **336.8** | 75.0% | **2.21** / 3.83 | 6.92 | 75.0% | **50.0%** |
| **`ArmB_grid`** (EDT 5×5 shift grid) | 16 → 3 | 0.024 | 3.06 | 337.5 | 80.0% | 2.98 / 4.43 | 7.62 | 70.0% | 40.0% |
| **`ArmC_spec`** (2D FFT cross-corr) | 16 → 3 | 0.092 | 3.24 | 435.7 | **90.0%** | 3.00 / **3.50** | **6.74** | **85.0%** | 45.0% |

### Table 2: Patient Split Check (`Dev P101–P103`, `n=12` vs `Held-Out P104–P105`, `n=8`)

| Arm | Dev Median TRE | Dev `< 5 mm` | Held-Out Median TRE | Held-Out `< 5 mm` | Held-Out Time (s) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `ArmA_full` | 2.04 mm | 83.3% | **1.84 mm** | 75.0% | 15.79 s |
| `ArmA_matched` | 4.54 mm | 58.3% | 3.32 mm | 62.5% | 3.28 s |
| `ArmB_geo` | 2.42 mm | 66.7% | **1.96 mm** | **87.5%** | **2.92 s** |
| `ArmB_grid` | 3.40 mm | 66.7% | 2.60 mm | 75.0% | 3.04 s |
| `ArmC_spec` | 3.21 mm | 83.3% | 2.27 mm | **87.5%** | 3.16 s |

### Table 3: Stratified Difficulty Breakdown (`n=5` Cases per Tier)

| Tier | `ArmB_geo` TRE / `<5 mm` | `ArmB_grid` TRE / `<5 mm` | `ArmC_spec` TRE / `<5 mm` | `ArmA_full` TRE / `<5 mm` |
| :--- | :---: | :---: | :---: | :---: |
| `T1_standard` | **0.55 mm** / 100.0% | 0.80 mm / 100.0% | 1.01 mm / 100.0% | 0.77 mm / 100.0% |
| `T2_large_shift_occluded_ligament` | **0.80 mm** / 60.0% | 0.95 mm / 60.0% | 0.90 mm / 60.0% | 0.96 mm / 60.0% |
| `T3_noise_truncated` | **2.45 mm** / 80.0% | 3.56 mm / 60.0% | 3.36 mm / **100.0%** | 2.80 mm / 80.0% |
| `T4_soft_deform_stress` | 4.00 mm / 60.0% | 4.30 mm / 60.0% | **3.56 mm** / **80.0%** | 3.90 mm / 80.0% |

---

## 3. Preserved Failure Modes & Honest Boundaries

1. **Rotational local minima when ligament cue is occluded (`T2`):** Across ALL five arms (including full 16-start `ArmA_full`), `P101` (`20.68 mm` `ArmB_geo` / `15.01 mm` `ArmC_spec`) and `P104` (`13.41 mm` / `13.43 mm`) converged to wrong rotational orientations because curved ridge + silhouette alone exhibit multi-modal depth/yaw ambiguity without ligament orientation cues.
2. **Rigid deformation floor (`T4`):** Under an unmodeled `~4.5 mm` smooth pneumoperitoneum surface warp, all rigid arms hit an irreducible `~3.5–4.3 mm` residual floor (`P101 T4`: `5.09–5.50 mm`).
3. **Synthetic vs Clinical Scope:** All `exp34` fixtures are synthetic asymmetric liver surfaces rendered with P2ILF intrinsics and calibrated contours (`target_source = synthetic_p2ilf_calibrated`). **No clinical laparoscopic liver accuracy is claimed.**
