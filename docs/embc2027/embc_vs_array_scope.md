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

## 3. Compact 3-Figure Plan (4-Page Budget)

1. **Fig. 1 — System & Two-Basis Contrast Decomposition Diagram:** Shows XVR's dual rendering roles (fixed spatial targets vs. differentiable predicted-image branch), exact algebraic HU decomposition $\rho(c) = V_{\max}(c)^{-1}(B_0 + c\,B_1)$, and explicit timing boundaries (setup/FFT, warmup, per-step forward/backward, and inference/refinement).
2. **Fig. 2 — Learning Convergence vs. Wall Time & Updates:** Paired curves (`spatial_ncc_geo`, `fourier_ncc_geo`, `spatial_full_mask`) showing validation mTRE / rotation error vs. elapsed wall time and vs. update count on DeepFluoro01 & Femur01, plus acquired-X-ray initialization accuracy before refinement.
3. **Fig. 3 — Multi-Anatomy External Transfer & Ablation (DeepFluoro + External Femur `02–05`):** Per-specimen accuracy (`< 2 mm` success & mTRE) vs. complete registration search time on matched Tesla T4 hardware, comparing `nanodrr-C64`, `PoU-FVR+nanodrr-K4`, and `Random-nanodrr-K4` control (retaining all failures and setup costs).

---

## 4. IEEE EMBC 2027 Compliance Checklist

- [ ] Official IEEE `ieeeconf` 2-column US Letter template (`paper/embc2027/main.tex`).
- [ ] Technical body strictly ≤ 4 pages; references on page 5 only; ≤ 20 references total.
- [ ] All numerical claims bound by SHA-256 to frozen experiment outputs (`outputs/coverage-20261130/`, `outputs/xvr-learning-20261201/`).
- [ ] AI-assistance disclosure included per IEEE / EMBC 2027 published author guidelines.
- [ ] Explicit co-author verification & approval (Pareel Amre, Jinhao Wang, ETH supervisors) before submission.
- [ ] No raw clinical images/volumes committed to Git or Overleaf.
