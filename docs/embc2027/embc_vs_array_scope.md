# EMBC 2027 vs. Array (`ARRAY-D-26-08644`) Scope & Originality Boundary

**Updated:** 1 December 2026  
**Target venue:** 49th Annual International Conference of the IEEE Engineering in Medicine and Biology Society (EMBC 2027), Singapore, 11–15 July 2027  
**Deadline:** 24 January 2027, 23:59 AoE (25 January 2027, 12:59 CET)  
**Format limits:** 4 technical pages + 1 optional references-only page (max 5 pages total), at most 20 references, IEEE double-column `ieeeconf` template.

---

## 1. Originality & Non-Overlap Matrix

IEEE EMBC requires original work not published or simultaneously under review elsewhere. The EMBC 2027 manuscript **must not** be a shortened re-submission of *Array* manuscript `ARRAY-D-26-08644`.

| Dimension | Active *Array* Manuscript (`ARRAY-D-26-08644`) | Proposed **EMBC 2027** Manuscript |
|---|---|---|
| **Core problem** | Gradient-based 6-DoF rigid optimization & multi-start screening (`PoU-FVR` + spatial polish) | **Differentiable Fourier rendering inside patient-specific pose-regression neural training (XVR)** + external anatomy transfer |
| **Algorithmic novelty** | Smooth Partition-of-Unity cone-beam FVR + SE(3)-invariant Triton warp kernel | **Exact Two-Basis Contrast-Decomposed PoU-FVR** enabling exact per-step XVR bone-contrast augmentation (`c ~ Uniform(1, 10)`) with zero per-step 3D FFT recomputation; device-agnostic CPU/GPU training path |
| **Experimental paradigm** | Reference-centered perturbation capture-range study on DeepFluoro pelvis + synthetic spine CT | (1) Controlled matched-target XVR pose-regression training benchmark (`spatial_ncc_geo` vs. `fourier_ncc_geo` vs. `spatial_full_mask`) measuring wall-time-to-accuracy and held-out acquired-X-ray initialization; (2) External cadaveric Femur transfer (`subjects 01–05`, including prospective linearized `subject04` adapter) + random-four control; (3) Optional ETH knee single-plane evaluation (run locally by collaborator if restricted) |
| **Reused foundation (cited, not re-claimed)** | Core PoU-FVR mathematical derivation & J34 DeepFluoro baseline | Explicitly cites `ARRAY-D-26-08644` / v1.2.0 software release for the base PoU-FVR slice operator; presents **only new methods, new learning experiments, and new external-anatomy evidence** |

---

## 2. Primary Hypothesis & Fallback

- **Primary Hypothesis (H1 — Learning Speed–Accuracy Tradeoff):**  
  Holding spatially rendered training targets, pose/contrast draws, augmentations, network architecture (`ResNet-34`, `quaternion_adjugate`), and active loss terms (`mNCC + 0.01 * DoubleGeodesicSE3`) strictly identical, replacing the differentiable spatial predicted-image renderer with **Two-Basis Contrast-Decomposed PoU-FVR** reduces per-step predicted-image rendering latency and wall-clock time to a fixed pose-error target without degrading held-out acquired-radiograph initialization accuracy.
- **Fallback Hypothesis (H2 — Learned-Initializer + Fourier Hybrid Refinement Pipeline):**  
  If per-step target generation or mask-loss sensitivity limits end-to-end training speedup on 128×128 inputs, evaluate **identical saved XVR learned initial poses** fed into spatial refinement vs. PoU-FVR hybrid refinement across DeepFluoro and external Femur cohorts (including CPU/GPU wall-time + memory breakdowns and ETH single-plane knee data).

---

## 3. Compact 3-Figure Plan (4-Page Budget) — Completed

1. **Fig. 1 (`paper/embc2027/fig_xvr_learning.png`) — 1,000-Step XVR Convergence vs. Wall Time & Per-Step Breakdown:** Paired 1,000-step curves (`spatial_ncc_geo` vs. `fourier_ncc_geo`) across all three modalities (DeepFluoro pelvis, Cadaveric Femur, Ljubljana cerebral 3D-RA vessels) showing equal-wall-time mTRE gains and the Amdahl's-law per-step latency breakdown.
2. **Fig. 2 (`paper/embc2027/fig_multi_anatomy_transfer.png`) — External Multi-Anatomy & Cross-Modality Transfer ($n=15$ Specimens):** Cadaveric Femur (`n=5`, $H=256$, `9.1×–11.6×` speedup) and Ljubljana clinical cerebral DSA vessels (`n=10`, rectangular detectors, `33/40` < 2 mm, `20/20` bounded, `21.8×` median speedup) vs. `nanodrr-C64` and `Random-K4` control.
3. **Fig. 3 (`paper/embc2027/fig_cpu_edge.png`) — Surgical-Edge Pure-CPU Benchmark (`Intel Core i7-1260P`, zero GPU):** `B=16` differentiable forward+backward latency (`21.7×–52.8×` speedup) and complete `C=16` multi-start CPU search (`22.9–29.7 s`, `7.2×–8.4×` faster, `<3.7 GiB` RAM) across all three modalities.

---

## 4. IEEE EMBC 2027 Compliance Checklist

- [x] Official IEEE `ieeeconf` 2-column US Letter template (`paper/embc2027/main.tex`).
- [ ] Verify compiled PDF is strictly ≤ 4 technical pages + 1 reference page (7 references ≤ 20 limit) on Overleaf (`pdflatex` not installed locally).
- [x] All numerical claims bound directly to frozen experiment JSON outputs (`outputs/coverage-20261130/`).
- [x] AI-assistance disclosure included in `paper/embc2027/main.tex` per IEEE / EMBC 2027 guidelines.
- [ ] Explicit co-author verification & approval (Pareel Amre, Jinhao Wang, ETH supervisors) before submission.
- [x] No raw clinical images/volumes committed to Git or Overleaf.
