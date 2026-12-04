> Historical record. Quantitative claims and implementation assumptions are unvalidated; read [the integration erratum](ARCHIVE_STATUS.md) before use. The original wording below is retained for provenance.

# Endoscopic Pilot (`codex/endoscopy-pilot`): Phase 0 & Phase 1 Data, Prior-Work, and Access Status

Assessed: 17 November 2026  
Branch: `codex/endoscopy-pilot` (based cleanly on `6968f16`, preserving `codex/journal-submission`)  
Worktree: `C:/Users/paree/.codex/worktrees/diff-fvr-endoscopy/fft-drr-project`

---

## 1. Environment & Dependency Inventory (Phase 0)

- **Python interpreter tested:** `C:/Users/paree/.gemini/antigravity/scratch/fft-drr-project/.venv/Scripts/python.exe` (`Python 3.12.8`, CPU-only workstation; `nvidia-smi` unavailable, `torch.cuda.is_available() == False`)
- **Installed scientific stack:** `numpy 2.5.4`, `scipy 1.18.1`, `torch 2.15.0+cpu`, `kornia 0.9.0`, `scikit-image 0.26.0`, `Pillow 13.0.0`, `matplotlib 3.11.2`, `nibabel 5.5.0`, `pydicom 3.0.2`, `unittest`
- **Mesh/rendering libraries NOT installed locally:** `trimesh`, `open3d`, `pyrender`, `pytorch3d`, `nvdiffrast`, `cv2`, `shapely`, `pytest`
  - **Engineering consequence:** Phase 2–3 baseline and ablations are designed cleanly in pure PyTorch + NumPy/SciPy without adding unpinned C++/CUDA build dependencies.
- **Reusable repository utilities verified:**
  - `experiments/process_resources.py` (`ResourceAccumulator`, `run_profiled`) for contemporaneous host process-tree RSS and wall-time tracking.
  - `tests/test_parallel_geometry.py` & `experiments/validate_independent_parallel.py` for physical coordinate, SE(3) composition, finite-difference gradient, and independent forward-model verification discipline.
  - Explicit caveat preserved from `outputs/paper_figures/README.md`: `src/fvr/articulated_spine.py` and historical `exp15`/`exp23` synthetic X-ray scripts are **not** reused for soft-tissue laparoscopic registration.

---

## 2. Correspondence & Prior-Work Synthesis

- **Micha Pfeiffer email (`2026-11-17 10:39 UTC`):** NCT Dresden targets endoscopic video images and predominantly 3D–3D registration, cannot redistribute private patient video due to privacy restrictions, and suggested evaluating 2D–3D monocular endoscopic registration on **P2ILF** (`https://p2ilf.grand-challenge.org/`).
- **Primary P2ILF reference:** Ali et al., *"An objective comparison of methods for augmented reality in laparoscopic liver resection by preoperative-to-intraoperative image fusion"* (`arXiv:2401.15753v2`, *Medical Image Analysis* 99:103371, 2025, `doi:10.1016/j.media.2024.103371`).
- **Task & Baseline Landscape (`arXiv:2401.15753v2`):**
  - **Dataset structure described in paper:** 11 total patients (9 training / 167 laparoscopic images; 2 hidden test / 16 images), with preoperative 3D CT/MRI liver surface `.obj` meshes (MITK), calibrated monocular laparoscope intrinsics (Metashape checkerboard), and manually annotated curves (`Ridge`, `Falciform Ligament`, `Silhouette` in 2D; `Ridge`, `Ligament` vertex indices on 3D meshes, 5 px annotation tolerance).
  - **Existing P2ILF differentiable rendering precedent (Team 5 — NCT Dresden: Liu, Güttner, Pfeiffer):** Ranked #1 in Task 2 (**389.35 px** mean reprojection error across ridge + ligament, vs. UCL 655.14 px and GRASP 657.25 px). Used `nnUNet` (2D) + `MeshCNN` (3D) for segmentation, followed by **PyTorch3D differentiable rendering** optimizing rigid $(R, t)$ at $1/5$ image scale over **150 SGD iterations × 30 random starts** (`<90°` random rotation + positive $+Z$ camera depth + initial 2D/3D ligament centroid alignment), minimizing pixel MSE with weights **5 (ligament), 1 (ridge), 0.5 (silhouette)**.
  - **Identified open limitations in P2ILF:** Initialization basin sensitivity (large multi-start failures / VOR leaving FOV), noisy 3D landmark predictions (`MeshCNN` trained on synthetic FEM deformations), and unmodeled soft-tissue deformation between CT/MRI and pneumoperitoneum laparoscopy.

---

## 3. Verified Current Access, Terms & Licensing (`2026-11-17`)

| Source | Checked URL / ID | Live Status (`2026-11-17`) | Terms & Findings |
| :--- | :--- | :--- | :--- |
| **Grand Challenge Portal** | `https://p2ilf.grand-challenge.org/` | Public HTML `200`; `/Data/` `403` | Challenge data download banner explicitly states: *"Training data download open till 21st July 2022 NO LONGER ACCEPTING ANY DATA REQUEST!!!"* Test evaluation requires container upload to closed challenge phase. |
| **Synapse Dataset Archive** | `https://www.synapse.org/Synapse:syn63689257` | Project metadata `200`; File download `403` | Synapse project `P2ILF_challenge_dataset` contains only 1 visible child file: `syn63704392` (`readme_datasetAccess.zip`). Unauthenticated download returns `HTTP 403 ("Anonymous users have only READ access permission.")`. Requires Synapse login and organizer dataset access request. |
| **Ethical & Reuse License** | `arXiv:2401.15753v2` | Public paper text `200` | Data collected at CHU Clermont-Ferrand under ethics approval `IRB00008526-2019-CE58` (CPP Sud-Est VI) with patient consent. Redistribution strictly prohibited without organizer agreement; public-release license specified as `CC-BY-NC-SA 4.0`. |
| **Zenodo Record Link** | `https://zenodo.org/record/6362162` | HTTP `403` from CLI client | Referenced by Grand Challenge documentation; blocked to non-browser clients here (`403`). |
| **Official GitHub Repo** | `https://github.com/sharib-vision/P2ILF` | Public API/raw `200` | **MIT License** covers evaluation scripts, XML/JSON schemas, camera intrinsics, and sparse schema sample files (`acquisition-camera-metadata.json`, `patient2_1_2D-contours.json`, `patient2_1_3D-contours.json`, `metrics_reprejectionError.py`). Patient images bundled in repo directories (`P2ILF22_patient1_12.jpg`) are **not** redistributed or committed to this repo. |

---

## 4. Extracted Camera & Metric Contract (Public MIT GitHub Files)

- **Camera Intrinsics (`cameraparams/acquisition-camera-metadata.json`):**
  - Resolution: $1920 \times 1080$ px
  - Focal lengths: $f_x = 952.069676$, $f_y = 952.069676$ px
  - Principal point: $c_x = 884.473923$, $c_y = 553.687487$ px, skew $= 0$
  - Radial distortion: $k_1 = -0.231849$, $k_2 = 0.340513$, $k_3 = -0.238600$, tangential $p_1 = p_2 = 0$
  - Image axes: Top-left origin `(1, 1)` in XML annotations (`x` horizontal, `y` vertical), right-handed camera $(+X\text{ right}, +Y\text{ down}, +Z\text{ optical depth})$.
- **Sample Mesh Physical Scale (`evaluation_GT/3d-liver-model.obj`):**
  - $4{,}002$ vertices, $8{,}000$ faces; axis bounds $[-85.2, 84.5] \times [-98.9, 98.9] \times [-107.1, 107.7]\text{ mm}$ ($\approx 337.8\text{ mm}$ bounding diagonal -> **millimeters**).
- **Official Task 2 Metric (`teamEvaluations/metric_reprejectionError.py`):**
  - Projects 3D annotated vertex polylines (`Ridge`, `Ligament`) with `cv2.projectPoints(..., K, distCoeffs=[])` (note: official evaluation script passes empty distortion vector once mesh is registered in camera space) and evaluates mean polyline **Hausdorff distance** in pixels (`LineString.hausdorff_distance`).

---

## 5. Phase 1 Go / Access Decision

- **Dataset Access Status:** **BLOCKED on full patient cohort** (Synapse `syn63704392` requires authenticated Synapse account + Owner/organizer access request; Grand Challenge portal closed 21 July 2022; default policy forbids unauthorized authentication, accepting binding DUAs, or sending external requests).
- **Safe Continuation Path (Plan Section 1.7 / Phase 1):** Proceed immediately with **Phase 2 & Phase 3** using an **independently generated asymmetric 3D liver-like mesh, anatomical curves (ridge, falciform ligament, view-dependent occluding silhouette), and P2ILF-calibrated pinhole camera fixture** (with optional radial distortion & held-out 3D TRE ground truth). Zero clinical patient data is stored or committed, and synthetic fixture results will **never** be claimed as clinical patient validation.
