# Diff-FVR

**Differentiable Fourier volume rendering for rigid CT-to-X-ray registration.**

[![CI](https://github.com/pareelamre/diff-fvr/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/pareelamre/diff-fvr/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/diff-fvr.svg)](https://pypi.org/project/diff-fvr/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Diff-FVR reuses a volume's Fourier representation to evaluate projections and optimize rigid poses. It provides direct spectral matching for parallel geometry and **PoU-FVR**, a partition-of-unity approximation for perspective projection. Fourier candidate screening can be followed by spatial refinement with DiffDRR or NanoDRR.

This is research software. Clinical accuracy and suitability for surgical navigation have not been established. Current experiments distinguish simulations, exposed development anatomies and acquired-image evaluation; repeated starts are not independent patients.

## Methods

| Component | Geometry | Purpose |
|---|---|---|
| Diff-FVR-Spectral | Parallel | Compare phase-sensitive Fourier slices and target spectra without reconstructing each candidate image. |
| PoU-FVR | Approximate perspective | Combine overlapping weighted volume blocks on a pinhole detector. |
| PoU-FVR with spatial refinement | Perspective | Screen candidate poses, then refine selected candidates using a spatial projector. |

See [method naming](docs/METHOD_NAMING.md), [parallel geometry](docs/PARALLEL_GEOMETRY.md) and [physical-coordinate conventions](#geometry-and-inputs). Hybrid results include both screening and spatial refinement.

## Installation

Requires Python 3.10 or later. NumPy/SciPy support the CPU implementation; PyTorch provides tensor implementations. Triton kernels require a compatible Linux NVIDIA GPU environment.

```bash
git clone --branch main https://github.com/pareelamre/diff-fvr.git
cd diff-fvr
python -m pip install -e .

# Optional backends
python -m pip install -e ".[torch]"
python -m pip install -e ".[gpu]"   # Triton on Linux
```

Use a virtual environment. Packaged releases are available on [PyPI](https://pypi.org/project/diff-fvr/); source `main` can contain research changes beyond a released package. Pin the exact commit when reproducing a result. Branch consolidation does not create a new package release.

## Quick start

The CLI uses parallel-beam geometry. Replace `path/to/ct-dicom` with a single regular CT DICOM series, or supply a CT array in `.npy` format.

```bash
# Generate synthetic targets at a shared pose.
fvr-render --ct path/to/ct-dicom --res 96 --view ap --tx 4 --ty 2 --tz 3 --out outputs/example_ap.png
fvr-render --ct path/to/ct-dicom --res 96 --view lateral --tx 4 --ty 2 --tz 3 --out outputs/example_lat.png

# Estimate the rigid pose from those targets.
fvr-register --ct path/to/ct-dicom --res 96 --ap outputs/example_ap.png --lat outputs/example_lat.png --out outputs/example_pose.json
```

### Geometry and inputs

Rotations are in degrees and CLI translations are in millimetres. For NumPy input, pass the measured spacing with `--spacing-mm Z Y X`; the default is 1 mm per voxel. DICOM input must have valid, regular geometry and supported pixel encoding. Low-level NumPy engines retain their documented voxel-coordinate conventions.

The parallel-beam CLI does not directly register acquired cone-beam images. Perspective studies use PoU-FVR with calibrated camera geometry and their own frozen protocols. Dataset-specific preprocessing matters: pelvic fluoroscopy, femur radiographs and vessel angiograms are evaluated separately.

## Register two X-rays

`register_two_views` takes a CT, two X-rays with their camera data and a rough starting pose, and returns the pose of the first view. It runs a candidate search and screen with PoU-FVR, then refines the best candidates with NanoDRR.

```bash
python -m pip install -e ".[registration]"
python examples/register_two_xrays.py   # makes its own phantom, no downloads
```

```python
from fvr import CameraView, register_two_views

view_a = CameraView(image=xray_a, sdd=1020.0, delx=1.5, pose=camera_a)  # line integrals, mm, 4x4 camera-to-world
view_b = CameraView(image=xray_b, sdd=1020.0, delx=1.5, pose=camera_b)
result = register_two_views("ct.nii.gz", view_a, view_b, initial_pose)
print(result.pose, result.loss)
```

Read the conventions in [`src/fvr/registration.py`](src/fvr/registration.py) before using your own images: the pose direction, the image polarity and left-right order, and the need for a known pose between the two views. CT voxels must be isotropic. A CPU works but is slow; Triton is optional. The function always returns a pose, so check `result.loss`: on our real X-rays good registrations ended at 0.14 to 0.41, but a few failed ones reached 0.24 too.

The method was tested, with this repository's experiment code, on nine specimens (five pelves and four femurs) with known geometry between the two views. It is not for clinical use. The shorter search (`search="short"`) was tested on the pelvis only.

## Train XVR with Fourier images

`use_fourier_images(trainer, "ct.nii.gz")` makes [XVR](https://github.com/eigenvivek/xvr)'s own trainer render its training images with PoU-FVR. The trainer must use one CT and train on the pose term only (`geodesic_only=True`). It was written for XVR commit `e5d135ca1aa3deb8eb4989dbbbd12d8277128b6c`; see [`examples/train_xvr_fourier_images.py`](examples/train_xvr_fourier_images.py).

What it gains depends on the batch size. On one pelvis CT and a Tesla T4 (15 GB), an update with 16 images took 0.12 s, against 0.13 s with XVR's own renderer. With XVR's default batch of 116 images it took 0.45 s and 8.5 GB, while XVR's own renderer ran out of memory ([record](outputs/registration-tool-20261229/README.md)). In a test on three CTs with batches of 16, as many X-rays were registered after training on PoU-FVR images as with XVR's own (13 of 30 against 11 of 30), and NanoDRR's images did as well ([record](outputs/refinement-budget-20261205/three-patients-2000-training-images/README.md)).

## Evidence and limitations

**Training times:** the training comparisons below ran in PyTorch's reproducibility mode, which makes XVR's own renderer about eight times slower. In a check on one pelvis CT without it, replacing the render of the predicted poses made an update 1.5 to 1.6 times faster, not 1.8 ([record](outputs/registration-tool-20261229/README.md)).

| Study | Scope and finding | Reproducible record |
|---|---|---|
| Frozen journal replication | Six methods, six cadaveric pelvic development specimens, four shared starts: 144 registrations. Accuracy and resource comparisons have separate cohort/timing boundaries. | [Device-stratified analysis](docs/JOURNAL_SESSION_ANALYSIS.md), [protocol](docs/JOURNAL_REPLICATION.md), [results](outputs/journal_j34/) |
| EMBC registration studies | Additional acquired-view pelvic pairs, femur transfer and repaired vessel evaluation. Screening reduces execution cost with a capture-range tradeoff; new views do not add pelvic anatomies. | [Registration tradeoffs](docs/evidence/2026-12-03-tradeoff-summary.json), [vessel cohort](docs/evidence/2026-12-02-ljubljana-repaired.json) |
| Fourier learning qualification | Local FP64 diagnostics identify probe-range sensitivity in six selected native group failures:8/8 local group checks pass, while only5/8 resolve all six coordinates. This explains part of the verification discrepancy; a quality-preserving Fourier-loss learning improvement remains unestablished. Fourier-input augmentation did not improve acquired-view initialization in its pilot. | [Derivative controls](docs/evidence/2026-12-03-derivative-controls.json), [input-augmentation results](docs/reviews/2026-12-03-learning-input-results.md), [frequency diagnostic](docs/reviews/2026-12-04-fourier-frequency-results.md), [independent resolution study](docs/reviews/2026-12-04-fourier-resolution-results.md), [precision intervention](docs/reviews/2026-12-04-native-precision-results.md), [localization results and figure](docs/reviews/2026-12-04-native-localization-results.md) |
| Default-CUDA contrast caching | Ten 500-update jobs on two development CTs: 3.8–11.0% lower setup-inclusive complete-loop time, but prediction-preservation criteria and native-repeat stability failed. That study did not establish a quality-preserving learning gain. | [Complete results and graph](docs/reviews/2026-12-04-native-cache-results.md), [evidence](docs/evidence/2026-12-04-native-cache.json) |
| Controlled native follow-up | Six 500-update jobs on two exposed CTs, one predefined seed: native repeats and native/cache model weights, metric/input streams and evaluations match exactly. Setup-plus-loop savings 5.7% / 7.2%; the original two-seed criterion remains untested. This is native contrast preprocessing; Fourier-loss qualification is unchanged. | [Measured result and limits](docs/reviews/2026-12-04-native-repro-results.md), [evidence](docs/evidence/2026-12-04-native-repro.json) |
| Fourier training-loss speed pilot | Paired 32-update runs on two exposed CTs: Fourier2 (2×2×2 blocks) steady steps were 1.86x faster than cached native XVR on pelvis and 2.04x faster than uncached native XVR on femur. Median setup-plus-loop savings were 20.1% / 14.8%. Fourier prediction variability and failed femur configurations prevented a quality-preserving training claim and 500-update admission. | [Results, graph and failures](docs/reviews/2026-12-05-fourier-training-speed-results.md), [raw evidence](docs/evidence/2026-12-04-fourier-training-speed.json), [separate allocator recovery](docs/evidence/2026-12-05-fourier-training-allocator-probe.json) |
| Allocator-controlled 500-update Fourier comparison | Eight complete main runs on two exposed CTs, with cached native controls and cold compilation caches throughout: Fourier2 reduced setup-inclusive training time by **42.7% on pelvis and 41.6% on femur** (1.745× / 1.712×). Native repeats match exactly; Fourier median errors improved, but per-view regressions and repeat variability prevent a general quality-preservation or faster-convergence claim. | [Complete results and learning curves](docs/reviews/2026-12-05-fourier-500-results.md), [verified evidence](docs/evidence/2026-12-05-fourier-500-comparison.json), [frozen protocol](docs/plans/2026-12-05-fourier-500-comparison.md) |

The J34 PoU-FVR–NanoDRR hybrid showed lower timing costs within matched physical-GPU cohorts, without a general memory reduction. Complete job time includes startup, preparation, warm-up and multiple registrations; it is not single-image latency. See the linked analysis for all methods, failures, memory peaks and descriptive comparisons.

The retired [synthetic endoscopy pilot](docs/endoscopy/ARCHIVE_STATUS.md) is archived with known numerical/provenance defects. Its historical no-go decision is retained, but its quantitative comparisons are not validated. Source and tests are preserved as non-executable text outside the supported package. Earlier benchmark tables remain in [historical results](benchmarks/historical-results.md), with their original limitations; they do not supersede corrected measurements.

The active EMBC manuscript is maintained in the separate [manuscript repository](https://github.com/pareelamre/diff-fvr-embc2027-paper), which requires collaborator access. The local [paper directory](paper/README.md) contains historical drafts and export material, not the authoritative Overleaf source.

## Development and reproduction

`main` is the integration branch. Existing topic branches remain as provenance; [the consolidation record](docs/reviews/2026-12-04-branch-consolidation.md) identifies their frozen tips and resolution choices. Uncommitted work in other checkouts is not part of a branch merge.

Install the optional test dependencies before running the complete suite:

```bash
python -m pip install -e ".[torch,test]"
python -m unittest discover -s tests -p "test_*.py" -v
python tests/test_core_engine.py
```

GPU-specific tests can skip on CPU-only machines. Research training needs additional pinned upstream code, data permissions and dependencies described in its protocol; the `test` extra is not a complete XVR training environment. GPU experiments should use an explicitly configured environment and report actual device identity, setup, timing and memory boundaries.

Please read [CONTRIBUTING.md](CONTRIBUTING.md) for change preparation, checks and experimental evidence requirements. Use [issues](https://github.com/pareelamre/diff-fvr/issues) for reproducible bugs and questions, and [SECURITY.md](SECURITY.md) for sensitive reports. Do not put credentials, private scans or model checkpoints in issues or pull requests.

## Repository map

| Path | Contents |
|---|---|
| `src/fvr/` | Fourier renderers, rigid registration, physical-coordinate handling and CLI. |
| `tests/` | Geometry, gradients, registration, numerical parity and measurement checks. |
| `experiments/` | Frozen study drivers, resource accounting and figure generation. |
| `docs/plans/`, `docs/evidence/`, `docs/reviews/` | Protocols, numerical summaries and interpretation/provenance records. |
| `outputs/` | Derived measurements, figures and small numerical/source archives. |
| `benchmarks/`, `paper/` | Historical benchmark reports and manuscript drafts. |
| `research/archive/` | Retired, unvalidated research snapshots and their known limitations. |

The [browser demonstration](https://pareelamre.github.io/diff-fvr/) uses synthetic images and a scripted convergence animation; it does not execute the Python registration engine.

## Citation, license and data

Use [CITATION.cff](CITATION.cff) and identify the exact source revision used. Cite the original datasets and spatial comparison methods separately; no conference acceptance or publication DOI is implied.

The software is [MIT licensed](LICENSE). Medical datasets, third-party images and template material retain their own terms. Obtain data from the original sources: [DeepFluoro](https://github.com/rg2/DeepFluoroLabeling-IPCAI2020), [Femur](https://huggingface.co/datasets/eigenvivek/xvr-data/tree/main/femur), [Ljubljana](https://lit.fe.uni-lj.si/en/research/resources/3D-2D-GS-CA/) and [VerSe](https://github.com/anjany/verse). The software license does not grant dataset redistribution or figure-publication permission.

Maintainer: [Pareel Amre](https://github.com/pareelamre), TU Dresden alumnus.
