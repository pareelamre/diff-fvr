# Technical Clarification & Collaboration Update — Diff-FVR × EMBC 2027

**Draft for owner review before sending to Jinhao Wang** (not sent automatically).  
**Date:** 1 December 2026

---

Hi Jinhao,

Thanks again for the discussion today. As promised, I audited the exact provenance of our initialization, metrics, and runtime numbers from source, and started running the XVR open-dataset benchmarks and learning integration. Here is a concise summary of where everything stands:

### 1. Provenance of the `1.069 mm` Number & Initialization Protocol

- **Where `1.069 mm` comes from:** It is the earlier `exp31` all-six-specimen mean **world-frame fiducial mTRE** on DeepFluoro (18 starts nested across 6 specimens, using `PoU-FVR` Triton screening + `DiffDRR` polish on an A100 GPU; `outputs/exp31_deepfluoro_gpu_summary.csv`). It is **not** a full XVR learned-initialization pipeline result.
- **How starts were generated (`exp31`, `J34`, `J35`):** All current rigid-registration runs are **reference-centered perturbation / capture-range studies** with known relative biplanar geometry from dataset annotations (not automatic single-view initialization):
  - `exp31`: 1 start within ±0.055 rad / ±7 mm, 2 starts within ±0.11 rad / ±12 mm.
  - `J34` / `J35`: 4 starts per pair (2 bounded, 2 wide-basin), 64-candidate multi-start pool, `H = 256`, shared across all arms.
- **Metric distinction:** Our `mTRE` is the world-frame mean fiducial displacement `||T_est^{-1}(p) - T_gt^{-1}(p)||_2`. Upstream XVR (`eigenvivek/xvr@e5d135c`) reports both world-frame and camera-frame metrics; we will keep metric definitions explicitly matched in every comparison.
- **Runtime distinction ("complete registration search"):** The 100 s vs. ~1,000 s figures discussed on the call refer to **complete multi-start optimization searches** across full candidate pools (including iterative forward + backward passes), not a single forward DRR pass (which takes a few ms on GPU). We now report setup/FFT preparation, JIT warmup, timed registration search, total worker wall time, and NVML process GPU memory separately.

### 2. Multi-Anatomy XVR Dataset Expansion (Live Update)

We acquired and SHA-256 verified the pinned `eigenvivek/xvr-data` datasets (`DeepFluoro`, `Femur`, and `Ljubljana` inventory) and completed our first **Tesla T4 GPU pilot** on `femur_subject01` (pair `04+19`, 89.7° separation, commit `421e1c5`, canonical geometry NCC = `0.9960`):

| Method (`femur_subject01_04-19`, T4, `H=256`) | `< 2 mm` | Bounded mTRE (mm) | Wide mTRE (mm) | Median Reg Search | Setup / Warmup |
|---|---:|---:|---:|---:|---:|
| `nanodrr-C64-FP32` (64 cand., 50 steps) | 3/4 | 0.57, 0.57 | 0.56, 21.41 | 35.35 s | 21.1 s / 35.3 s |
| `PoU-FVR+nanodrr-K4-FP32` (64 screen → 4 polish) | 2/4 | 1.04, 0.63 | 11.07, 11.70 | **3.89 s** (9.1×) | 31.6 s / 10.5 s |
| `Random-nanodrr-K4-FP32` (random 4 → 20 polish) | 0/4 | 8.13, 6.88 | 20.06, 30.75 | 0.95 s | 18.8 s / 1.5 s |

- External Femur specimens (`subject02`, `subject03`, `subject05`) are now running under a frozen operator protocol, and we implemented a prospective linearized intensity adapter for `femur_subject04` (which upstream XVR documents as already linearized via `--no-linearize`).
- Ljubljana (2D/3D cerebral DSA, predominantly rectangular detectors) is cataloged separately and will not be forced through the square-detector bone adapter without dedicated qualification.

### 3. Distinct EMBC 2027 Contribution: XVR Learning Integration

To ensure the EMBC 2027 paper is **genuinely original and distinct** from our active *Array* journal submission (`ARRAY-D-26-08644`, which focuses purely on optimization-based rigid screening), we propose focusing EMBC 2027 on integrating Diff-FVR into **patient-specific pose-regression training (XVR)** plus multi-anatomy validation:

- **Key algorithmic finding (Exact Two-Basis Contrast Decomposition):** XVR randomizes bone attenuation contrast `c ~ Uniform(1, 10)` every step via `transform_hu_to_density(vol, c)`, which naively invalidates a cached 3D FFT. We showed that `transform_hu_to_density(vol, c)` is strictly affine in `c`:
  $$\rho(x; c) = \frac{1}{V_{\max}(c)}\big(B_0(x) + c\,B_1(x)\big).$$
  Caching two aligned PoU-FVR 3D Fourier bases $(\hat{B}_0, \hat{B}_1)$ once per patient CT reproduces exact contrast-augmented projections (`< 1e-6` algebraic error, `0.99999` 6-DoF finite-difference gradient agreement, `0.989` global-NCC gradient alignment with spatial ray-marching) with **zero per-step 3D FFTs**.
- **Controlled experiment underway:** Holding spatially rendered targets, pose draws, contrast draws, augmentations, and initial ResNet-34 weights identical across arms, we are benchmarking `spatial_ncc_geo` vs. `fourier_ncc_geo` (plus full-loss `spatial_full_mask` reference) on DeepFluoro and Femur development subjects for training wall-time to target accuracy, memory, and held-out acquired-X-ray initialization error.

### 4. Next Items Needed From Your Side

1. **Scope confirmation:** Does this EMBC 2027 framing (two-basis contrast-decomposed Fourier rendering for XVR patient-specific learning + multi-anatomy transfer) look like the right distinct contribution?
2. **ETH example cases (when approved):** ~5 permitted example single-plane cases with coordinate-frame / intrinsics / ground-truth pose documentation — or if offline-only, we will package a self-contained script so you can run the exact benchmark locally on ETH's cluster and share numerical summaries.
3. **Co-author & Overleaf details:** Confirmed co-author names/affiliations (including supervisors) and the email address to invite once I create the private EMBC 2027 Overleaf Git project.

Best,  
Pareel
