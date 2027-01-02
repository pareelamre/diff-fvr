# Diff-FVR

**Find where a CT volume sits in two X-ray images, fast.** Diff-FVR draws simulated X-rays from the Fourier transform of a CT. That makes it cheap to try hundreds of candidate poses before a slower, more exact renderer does the final alignment.

[![CI](https://github.com/pareelamre/diff-fvr/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/pareelamre/diff-fvr/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/diff-fvr.svg)](https://pypi.org/project/diff-fvr/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](https://github.com/pareelamre/diff-fvr/blob/main/LICENSE)

![An X-ray of a phantom with the outline of the CT's bones drawn on it, at the rough start and after registration](https://raw.githubusercontent.com/pareelamre/diff-fvr/main/docs/images/two-xray-example.png)

*Output of the example below: simulated X-rays of a small phantom. Orange is the outline of the CT's bones at the estimated pose.*

> Research software, not for clinical use. It handles rigid motion only. See [what it cannot do](#what-it-cannot-do).

## What do you want to do?

| Goal | Start here |
|---|---|
| Try it without data or a GPU | [Try it](#try-it) |
| Register your own CT to two X-rays | [Use your own images](#use-your-own-images) |
| Train an [XVR](https://github.com/eigenvivek/xvr) pose network with Fourier images | [Train XVR](#train-xvr-with-fourier-images) |
| Work with parallel-beam images on the command line | [Command line](#command-line-parallel-beam) |
| Check the numbers | [Results](#results) and [all studies](https://github.com/pareelamre/diff-fvr/blob/main/docs/STUDIES.md) |

## Try it

You need Python 3.10 or later. In a virtual environment:

```bash
python -m pip install "diff-fvr[registration]==1.3.1"
curl -LO https://raw.githubusercontent.com/pareelamre/diff-fvr/v1.3.1/examples/register_two_xrays.py
python register_two_xrays.py --picture result.png
```

On Windows, write `curl.exe` instead of `curl`.

The script makes a small phantom CT and two X-rays of it, starts from a wrong pose and registers them. It takes one to three minutes and 1.5 GB of memory on a CPU, and prints the error before and after.

**Coming from version 1.2.0?** The parallel-beam renderer gives different results, so do not mix them with older ones. The DICOM reader refuses folders that it cannot read safely. See the [changelog](https://github.com/pareelamre/diff-fvr/blob/main/CHANGELOG.md).

## Use your own images

You need:

1. **A CT** as a file such as `ct.nii.gz`, with voxels of equal size in all directions.
2. **Two X-rays** as square images in which more attenuation means a larger value.
3. **The camera geometry**: source-to-detector distance, pixel size, and the exact pose of one view relative to the other. The patient must not move between the two.
4. **A rough starting pose**, at most about 15 degrees off around each axis. A pose network such as XVR can supply it.

```python
from fvr import CameraView, register_two_views

view_a = CameraView(image=xray_a, sdd=1020.0, delx=1.5, pose=camera_a)  # mm; pose is a 4x4 camera-to-world matrix
view_b = CameraView(image=xray_b, sdd=1020.0, delx=1.5, pose=camera_b)
result = register_two_views("ct.nii.gz", view_a, view_b, initial_pose)
print(result.pose, result.loss)
```

- **Conventions matter.** Pose direction, image polarity and left-right order are described at the top of [`registration.py`](https://github.com/pareelamre/diff-fvr/blob/main/src/fvr/registration.py). A wrong one gives a wrong result without an error message.
- **Use a CUDA GPU** for real image sizes. A CPU works but is slow.
- **Check every result.** The function always returns a pose. On our real X-rays, good registrations ended with a loss of 0.14 to 0.41, but a few failed ones reached 0.24 too.
- **`search="short"`** is about 2.7 times faster. It was tested on the pelvis only.

Stuck? [Open an issue](https://github.com/pareelamre/diff-fvr/issues) with your geometry and the command you ran, but no patient data.

## Train XVR with Fourier images

`use_fourier_images(trainer, "ct.nii.gz")` makes [XVR](https://github.com/eigenvivek/xvr)'s own trainer render its training images with PoU-FVR. The trainer must use one CT and train on the pose term only (`geodesic_only=True`). It was written for XVR commit `e5d135ca1aa3deb8eb4989dbbbd12d8277128b6c`; see [`examples/train_xvr_fourier_images.py`](https://github.com/pareelamre/diff-fvr/blob/main/examples/train_xvr_fourier_images.py).

What it gains depends on the batch size. On one pelvis CT and a Tesla T4 (15 GB), an update with 16 images took 0.12 s, against 0.13 s with XVR's own renderer. With XVR's default batch of 116 images it took 0.45 s and 8.5 GB, while XVR's own renderer ran out of memory ([record](https://github.com/pareelamre/diff-fvr/blob/main/outputs/registration-tool-20261229/README.md)). In a test on three CTs with batches of 16, as many X-rays were registered after training on PoU-FVR images as with XVR's own (13 of 30 against 11 of 30), and NanoDRR's images did as well ([record](https://github.com/pareelamre/diff-fvr/blob/main/outputs/refinement-budget-20261205/three-patients-2000-training-images/README.md)).

## Results

Measured on one Tesla T4, with two X-rays of known relative geometry. "Solved" means a mean target error below 2 mm. The spatial search tries 64 candidates with a conventional renderer.

| Test | Diff-FVR | Comparison | Record |
|---|---|---|---|
| Pelvis and femur, starts predicted by a network (9 specimens, 180 starts) | **166 solved** | Spatial search: 96 | [exp71](https://github.com/pareelamre/diff-fvr/blob/main/outputs/refinement-budget-20261205/femur04-repeat/README.md) |
| New pelvis X-rays, short search (143 pairs) | **143 solved, 3.3 s each** | Same search with NanoDRR (timed on 10 pairs): 6.7 s with 500 samples per ray, as fast as ours with fast settings | [exp75](https://github.com/pareelamre/diff-fvr/blob/main/outputs/refinement-budget-20261205/new-xrays/README.md), [speed check](https://github.com/pareelamre/diff-fvr/blob/main/docs/plans/2026-12-31-exp78-speed-check.md) |
| Same search with DiffDRR (9 pairs, fast settings) | **2.9 times faster** (full search: 5.7 times) without setup, same pairs solved | DiffDRR as the renderer | [exp82](https://github.com/pareelamre/diff-fvr/blob/main/docs/plans/2027-01-02-exp82-diffdrr-speed.md) |
| Brain vessels, starts near the reference (9 subjects, 36 starts) | **36 solved, about 7 times faster** | Spatial search: 29 | [numbers](https://github.com/pareelamre/diff-fvr/blob/main/docs/evidence/2026-12-30-pipeline-numbers.json) |
| Fine-tuning XVR with PoU-FVR in the image loss (9 specimens) | **1.5 to 1.6 times faster**, matched success | XVR's own renderer | [exp77](https://github.com/pareelamre/diff-fvr/blob/main/outputs/refinement-budget-20261205/training-times/README.md) |

Training times published here before 30 December 2026 were too favourable (1.7 to 1.8 times). They came from a PyTorch mode that slows XVR's renderer; the [correction](https://github.com/pareelamre/diff-fvr/blob/main/docs/evidence/README.md) lists what to use instead.

## What it cannot do

- **Only rigid motion.** Deforming anatomy, such as the aorta or a bending spine, is not modelled, and the aorta was never tested.
- **It needs two views** with known relative geometry, and a start within reach of the search.
- **The Fourier images are approximate.** They find the right neighbourhood; the last step uses NanoDRR.
- **Instruments in the X-ray break it.** With simulated wires and tools, 5 of 52 pairs were solved instead of 51 ([exp81](https://github.com/pareelamre/diff-fvr/blob/main/outputs/refinement-budget-20261205/instruments/README.md)).
- **One femur is unsolved at 2 mm.** On Femur04 only 4 of 18 starts ended below 2 mm, and all within 2.6 mm. Its archived reference pose is the [likely cause](https://github.com/pareelamre/diff-fvr/blob/main/outputs/refinement-budget-20261205/reference-check/README.md).
- **Faster training is not better training.** Training without the image loss reached the same success and is faster still ([exp77](https://github.com/pareelamre/diff-fvr/blob/main/outputs/refinement-budget-20261205/training-times/README.md)).
- **Small samples.** Repeated starts and views of one specimen are not independent patients.

## How it works

1. The 3D Fourier transform of the CT is computed once. By the projection-slice theorem, a slice through it is a parallel-beam X-ray.
2. **PoU-FVR** splits the volume into overlapping blocks, so that these slices approximate the diverging beam of a real C-arm.
3. A grid of rotations is compared with both X-rays, and the best candidates are optimised with PoU-FVR.
4. The few that remain are refined with [NanoDRR](https://pypi.org/project/nanodrr/), a conventional renderer.

Names and configurations are explained in [method naming](https://github.com/pareelamre/diff-fvr/blob/main/docs/METHOD_NAMING.md).

## Command line (parallel beam)

The commands `fvr-render` and `fvr-register` use parallel-beam geometry, so they do **not** register images from a real C-arm. They come with the base package and need no GPU.

```bash
# Two simulated X-rays at a known pose, then the pose estimated from them
fvr-render --ct path/to/ct-dicom --res 96 --view ap --tx 4 --ty 2 --tz 3 --out ap.png
fvr-render --ct path/to/ct-dicom --res 96 --view lateral --tx 4 --ty 2 --tz 3 --out lat.png
fvr-register --ct path/to/ct-dicom --res 96 --ap ap.png --lat lat.png --out pose.json
```

`--ct` takes a folder with one regular DICOM series or an `.npy` array. Rotations are in degrees and translations in millimetres. For `.npy`, give the voxel size with `--spacing-mm Z Y X` (default 1 mm). Details: [parallel geometry](https://github.com/pareelamre/diff-fvr/blob/main/docs/PARALLEL_GEOMETRY.md).

## Find your way around

| Path | Contents |
|---|---|
| `examples/` | Scripts to start from |
| `src/fvr/` | The package: renderers, registration, XVR add-on, command line |
| `tests/` | Tests that run without a GPU; GPU tests skip themselves |
| `CHANGELOG.md` | What changed between versions |
| `docs/STUDIES.md` | Every study with its finding and record |
| `docs/plans/`, `docs/evidence/`, `docs/reviews/` | Plans fixed before the runs, numbers, and reviews |
| `experiments/`, `outputs/` | Study scripts and their results |
| [`benchmarks/fixed-starts/`](https://github.com/pareelamre/diff-fvr/tree/main/benchmarks/fixed-starts) | Shared test set: 312 fixed starting poses and one scoring script, for comparing registration methods |
| `benchmarks/historical-results.md`, `paper/`, `research/archive/` | Older reports and retired work, kept for the record |

The [browser demo](https://pareelamre.github.io/diff-fvr/) is an illustration with a scripted animation; it does not run the registration.

## Contribute

```bash
git clone --depth 1 https://github.com/pareelamre/diff-fvr.git   # about 190 MB, with all study results
cd diff-fvr
python -m pip install -e ".[torch,test]"
python -m unittest discover -s tests -p "test_*.py"
```

Bug reports and questions are welcome as [issues](https://github.com/pareelamre/diff-fvr/issues). Please read [CONTRIBUTING.md](https://github.com/pareelamre/diff-fvr/blob/main/CONTRIBUTING.md) before a pull request and [SECURITY.md](https://github.com/pareelamre/diff-fvr/blob/main/SECURITY.md) for sensitive reports.

## Cite, license and data

To cite the software, use [CITATION.cff](https://github.com/pareelamre/diff-fvr/blob/main/CITATION.cff) and name the commit you used. An EMBC 2027 paper on these results is in preparation.

The code is [MIT licensed](https://github.com/pareelamre/diff-fvr/blob/main/LICENSE). The datasets keep their own terms and are not included: [DeepFluoro](https://github.com/rg2/DeepFluoroLabeling-IPCAI2020), [femur](https://huggingface.co/datasets/eigenvivek/xvr-data/tree/main/femur), [Ljubljana vessels](https://lit.fe.uni-lj.si/en/research/resources/3D-2D-GS-CA/) and [VerSe](https://github.com/anjany/verse).

Maintainer: [Pareel Amre](https://github.com/pareelamre)
