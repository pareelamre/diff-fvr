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

### 2. Multi-Anatomy XVR Dataset Expansion (All 5 Cadaveric Femur Specimens Completed!)

We acquired and SHA-256 verified the pinned `eigenvivek/xvr-data` datasets (`DeepFluoro`, `Femur`, and `Ljubljana` inventory) and completed **all five cadaveric Femur specimens** on a single Colab Tesla T4 GPU (`H=256`, isolated per-process NVML telemetry, canonical calibration NCC `0.9893–0.9960`, zero invalid workers; `subject04` evaluated under a prospective linearized-intensity amendment matching upstream `--no-linearize`):

| Specimen (Angle) | `nanodrr-C64-FP32` | `PoU-FVR+nanodrr-K4-FP32` | `Random-nanodrr-K4-FP32` | Speedup |
|---|---|---|---|---:|
| `femur_subject01` (dev, 89.7°) | 3/4 (B: 2/2, W: 1/2), `0.57 mm`, `35.35 s` | 2/4 (B: 2/2, W: 0/2), `6.05 mm`, **`3.89 s`** | 0/4, `14.09 mm` | **9.1×** |
| `femur_subject02` (ext, 90.5°) | 2/4 (B: 2/2, W: 0/2), `1.61 mm`, `40.79 s` | 2/4 (B: 2/2, W: 0/2), `4.97 mm`, **`4.04 s`** | 0/4, `17.01 mm` | **10.1×** |
| `femur_subject03` (ext, 71.8°) | 3/4 (B: 2/2, W: 1/2), `0.90 mm`, `51.67 s` | 3/4 (B: 2/2, W: 1/2), `1.21 mm`, **`4.44 s`** | 0/4, `25.56 mm` | **11.6×** |
| `femur_subject04` (lin, 72.3°) | 3/4 (B: 2/2, W: 1/2), `1.94 mm`, `41.73 s` | 2/4 (B: 1/2*, W: 1/2), `1.99 mm`, **`4.08 s`** | 0/4, `14.47 mm` | **10.2×** |
| `femur_subject05` (ext, 91.1°) | 3/4 (B: 2/2, W: 1/2), `0.83 mm`, `53.55 s` | 2/4 (B: 2/2, W: 0/2), `4.05 mm`, **`4.70 s`** | 0/4, `19.92 mm` | **11.4×** |

*\*`femur_subject04` bounded#2 converged to `2.12 mm` (0.12 mm above the 2 mm threshold).*  
- **Takeaway:** On bounded starts across all 5 cadaveric Femur specimens, `PoU-FVR+nanodrr-K4` hits **`9/10` < 2 mm** (plus one at `2.12 mm`) at **9.1×–11.6× lower search latency**, whereas the `Random-K4` control hits **`0/20`**, confirming the Fourier screening stage provides the capture basin. On wide starts (`15–31 mm`), both optimization methods degrade (`4/10` vs. `2/10`), motivating XVR learned initialization.
- Ljubljana (2D/3D cerebral DSA, predominantly rectangular detectors) is cataloged separately and will not be forced through the square-detector bone adapter without dedicated qualification.

### 3. Distinct EMBC 2027 Contribution: Controlled XVR Learning Integration (First GPU Results!)

To ensure the EMBC 2027 paper is **genuinely original and distinct** from our active *Array* journal submission (`ARRAY-D-26-08644`, which focuses purely on optimization-based rigid screening), we integrated Diff-FVR directly into **patient-specific XVR pose-regression training**:

- **Key algorithmic finding (Exact Two-Basis Contrast Decomposition):** XVR randomizes bone attenuation contrast `c ~ Uniform(1, 10)` every step via `transform_hu_to_density(vol, c)`, which naively invalidates a cached 3D FFT. We showed that `transform_hu_to_density(vol, c)` is strictly affine in `c`:
  $$\rho(x; c) = \frac{1}{V_{\max}(c)}\big(B_0(x) + c\,B_1(x)\big).$$
  Caching two aligned PoU-FVR 3D Fourier bases $(\hat{B}_0, \hat{B}_1)$ once per patient CT reproduces exact contrast-augmented projections (`< 1e-6` algebraic error, `0.99999` 6-DoF finite-difference gradient agreement, `0.989` global-NCC gradient alignment with spatial ray-marching) with **zero per-step 3D FFTs**.
- **Controlled 250-step ResNet-34 XVR training results (Tesla T4, `H=128`, `B=24`, `n_samples=200`, fixed spatial targets & identical seeds/weights):**
  - **DeepFluoro `subject01`:** Predicted-image forward drops `26.9 → 11.1 ms` (**2.42×**), backward+step drops `129.9 → 80.1 ms` (**1.62×**), end-to-end step (including shared `50.5 ms` spatial target gen) drops `228.1 → 162.1 ms` (**1.41×**, amortizing `5.39 s` FFT setup in 82 steps), VRAM drops `3733 → 2808 MiB` (**-24.8%**), and validation rotation error improves (`26.1° → 21.7°`; acquired-view rotation `43.8° → 42.5°`).
  - **Femur `subject01`:** Predicted-image forward drops `32.8 → 10.7 ms` (**3.07×**), backward+step drops `140.0 → 79.7 ms` (**1.76×**), end-to-end step drops `283.3 → 201.0 ms` (**1.41×**, amortizing `10.32 s` setup in 125 steps), VRAM drops `4922 → 4594 MiB`, validation rotation improves (`10.1° → 8.1°`), and acquired-view initialization mTRE improves (`107.9 → 99.9 mm` across 9 real Femur radiographs).
  - The full-loss `spatial_full_mask` reference arm (with multi-label projected mask Dice) is reported separately (`284.7 ms/step` DeepFluoro, `427.0 ms/step` Femur).

### 4. Next Items Needed From Your Side

1. **Scope confirmation:** Does this EMBC 2027 framing (two-basis contrast-decomposed Fourier rendering for XVR patient-specific learning + multi-anatomy transfer) look like the right distinct contribution?
2. **ETH example cases (when approved):** ~5 permitted example single-plane cases with coordinate-frame / intrinsics / ground-truth pose documentation — or if offline-only, we will package a self-contained script so you can run the exact benchmark locally on ETH's cluster and share numerical summaries.
3. **Co-author & Overleaf details:** Confirmed co-author names/affiliations (including supervisors) and the email address to invite once I create the private EMBC 2027 Overleaf Git project.

Best,  
Pareel
