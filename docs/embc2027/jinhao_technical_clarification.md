# Technical Clarification & Collaboration Update — Diff-FVR × EMBC 2027

**Draft for owner review before sending to Jinhao Wang** (not sent automatically).  
**Date:** 2 December 2026

---

Hi Jinhao,

Thanks again for the discussion. I audited the provenance of our initialization, metrics, and runtime figures from source, completed GPU evaluations across **all 21 public specimens of the XVR dataset suite** (DeepFluoro pelvis, Cadaveric Femur, and Ljubljana cerebral DSA vessels), completed **1,000-step controlled XVR deep-learning initialization benchmarks across all three modalities**, ran a **pure-CPU surgical-edge benchmark**, and packaged an **offline single-plane evaluation runner** ready for your ETH knee data. Here is a summary of everything completed:

### 1. Provenance of the `1.069 mm` Number & Initialization Protocol

- **Where `1.069 mm` comes from:** It is the earlier `exp31` all-six-specimen mean **world-frame fiducial mTRE** on DeepFluoro (18 starts nested across 6 specimens, using `PoU-FVR` Triton screening + `DiffDRR` polish on an A100 GPU; `outputs/exp31_deepfluoro_gpu_summary.csv`). It is **not** a full XVR learned-initialization pipeline result.
- **How starts were generated (`exp31`, `J34`, `J35`, `exp37`):** All rigid multi-start registration runs are **reference-centered perturbation / capture-range studies** with known relative biplanar geometry from dataset annotations (not automatic single-view initialization):
  - `J34` / `J35` / `exp37`: 4 starts per specimen (2 bounded, 2 wide-basin), 64-candidate multi-start pool, shared across all arms.
- **Metric distinction:** Our `mTRE` is the world-frame mean fiducial displacement `||T_est^{-1}(p) - T_gt^{-1}(p)||_2`. Upstream XVR (`eigenvivek/xvr@e5d135c`) reports both world-frame and camera-frame metrics; all comparisons match metric definitions explicitly.
- **Runtime distinction ("complete registration search"):** The ~100 s vs. ~1,000 s figures refer to **complete multi-start optimization searches** (all candidates and gradient iterations), not a single forward DRR pass (which takes a few ms). Every experiment reports one-time FFT setup, warmup, timed registration search, and RAM/VRAM separately.

### 2. Complete Public XVR Dataset Coverage (All 21 Specimens Across 3 Modalities)

We audited all public paired 2D/3D registration benchmarks (confirming that legacy LIT Ljubljana Spine `2D-3D-GS` and Vienna porcine head are request-gated, while `eigenvivek/xvr-data@7a46053` provides the complete open-access suite) and evaluated **all 15 external specimens** alongside the existing 6-specimen DeepFluoro baseline on Tesla T4:

#### A. All 10 Clinical Ljubljana Cerebral DSA Vessel Patients (40 starts, rectangular detectors)
We upgraded PoU-FVR for arbitrary LAS/LPS affine signs and rectangular detectors (`128×165` / `165×128` / `128×128`, exact upstream XVR DSA preprocessing) and calibrated Triton `nanodrr` air-background mapping (`0 → -1000 HU`, achieving `NCC = 0.9915–0.9984` vs. `DiffDRR` across all 20 frontal/lateral views; `DiffDRR` vs. real DSA `NCC = 0.7408–0.9109`):
- **`nanodrr-C64-FP32`:** `34/40` (`85.0%`; `20/20` bounded, `14/20` wide), median mTRE `0.230 mm`, median search `129.49 s`.
- **`PoU-FVR+nanodrr-K4-FP32` (ours):** **`33/40` (`82.5%`; `20/20` = 100% bounded, `13/20` wide)**, median mTRE **`0.261 mm`**, median search **`6.13 s` (`21.8×` median speedup, range `20.0×–23.4×` across all 10 patients)**, one-time FFT setup `3.94 s` (amortizes on the very first registration: `10.1 s` vs. `129.5 s`).
- **`Random-nanodrr-K4-FP32` control:** **`2/40` (`5.0%`)**, median mTRE `18.913 mm`.

#### B. All 5 Cadaveric Femur Specimens (`H=256`, 20 starts, canonical calibration `NCC 0.9893–0.9960`)
Including the prospective linearized-intensity adapter for `subject04` matching upstream `--no-linearize`:
- **`nanodrr-C64-FP32`:** `14/20` (`10/10` bounded, `4/10` wide), median search `35.35–53.55 s`.
- **`PoU-FVR+nanodrr-K4-FP32` (ours):** **`9/10` bounded < 2 mm** (tenth at `2.12 mm` on `subject04`), `11/20` overall, median search **`3.89–4.70 s` (`9.1×–11.6×` faster)**.
- **`Random-nanodrr-K4-FP32` control:** **`0/20` (`0%`)**, medians `14.09–25.56 mm`.

### 3. Distinct EMBC 2027 Contribution: Exact Two-Basis PoU-FVR for XVR Deep Learning Initialization (1,000 Steps × 3 Datasets)

To ensure our EMBC 2027 submission is **strictly original and distinct** from our active *Array* journal submission (`ARRAY-D-26-08644`), we solved XVR's stochastic bone-contrast caching obstacle (`c ~ Uniform(1, 10)` every step) via an exact algebraic decomposition:
$$\rho(x; c) = \frac{1}{V_{\max}(c)}\big(B_0(x) + c\,B_1(x)\big),$$
enabling exact contrast-augmented differentiable Fourier rendering with **zero per-step 3D FFTs** (`< 1e-6` density error, `0.99999` 6-DoF finite-difference cosine agreement).

Controlled **1,000-step ResNet-34 XVR training benchmarks on Tesla T4** (`H=128`, `B=24`, `n_samples=200`, identical shared spatial targets, poses, contrasts, and initial weights):

| Dataset | Arm | Setup (s) | Step / Pred (ms) | Peak VRAM (MiB) | Equal-Wall-Time Val mTRE / Rot | Step-1,000 Val mTRE / Rot |
|---|---|---:|---:|---:|---:|---:|
| DeepFluoro01 | Spatial | 0.13 | 228.1 / 28.4 | 3,731 | 41.9 mm / 9.49° | 32.4 mm / 8.43° |
| DeepFluoro01 | **2-Basis PoU-FVR** | 5.63 | **160.4 / 10.9** (`2.61×` pred) | **2,803** (`-24.9%`) | **27.1 mm / 6.25°** (`-35.2%`) | **27.1 mm / 6.25°** |
| Femur01 | Spatial | 0.45 | 282.7 / 34.2 | 4,920 | 30.0 mm / 3.96° | 25.7 mm / 4.27° |
| Femur01 | **2-Basis PoU-FVR** | 9.73 | **197.8 / 10.5** (`3.25×` pred) | **4,589** | **14.6 mm / 3.52°** (`-51.3%`) | **14.6 mm / 3.52°** |
| Ljubljana01 | Spatial | 0.30 | 310.2 / 33.8 | 5,446 | 42.6 mm / 4.60° | 33.0 mm / 4.82° |
| Ljubljana01 | **2-Basis PoU-FVR** | 22.28 | **233.0 / 10.9** (`3.09×` pred) | 5,573 | **39.9 mm / 4.64°** | 39.9 mm / **4.64°** |

*(On Femur01 held-out real acquired radiographs, 2-Basis PoU-FVR also improved median initialization mTRE from `68.1 → 53.3 mm` across 8 real views. Shared spatial target synthesis takes `50–126 ms/step` = 31%–54% of the Fourier step; caching targets unlocks `>2.5×` end-to-end training speedup.)*

### 4. Surgical-Edge Pure-CPU Benchmark & Offline ETH Single-Plane Runner

On a standard 12-core laptop CPU (`Intel Core i7-1260P`, `15.7 GB` RAM, **zero GPU**):
- **One-time FFT setup:** `0.53–0.88 s` (`1.70–6.83 s` for two-basis).
- **Single-view (`B=1`) forward DRR:** **`5.88 ms`** DeepFluoro (`52.2×`), **`17.40 ms`** Femur (`31.6×`), **`5.74 ms`** Ljubljana `128×165` (`128.3×`).
- **Differentiable forward+backward:** **`10.0×–92.6×`** faster at `B=1` (`15.8–149.5 ms`), **`21.7×–52.8×`** faster at `B=16` (`139.2–253.9 ms`; two-basis `15.9×–39.1×`).
- **Complete `C=16` multi-start hybrid search on CPU:** **`22.9–29.7 s`** vs. `180.2–248.0 s` spatial (`7.2×–8.4×` faster) using `< 3.7 GiB` RAM.
- **Offline ETH Knee Runner:** Packaged in `experiments/exp40_eth_single_plane_runner.py` (100% offline, CPU or CUDA, outputs **only de-identified scalar metrics JSON** with zero image exports).

### 5. Next Items Needed From Your Side

1. **Manuscript & scope review:** Full 4-page IEEE `ieeeconf` draft (`paper/embc2027/main.tex`) and 3 publication figures are ready to upload to a private Overleaf Git project.
2. **ETH example cases (when approved):** Either ~5 permitted single-plane knee examples with camera/pose specs, or run `experiments/exp40_eth_single_plane_runner.py` locally on ETH's cluster and share the scalar JSON output.
3. **Co-author & Overleaf details:** Confirmed co-author names/affiliations (including supervisors) and your preferred Overleaf email.

Best,  
Pareel
