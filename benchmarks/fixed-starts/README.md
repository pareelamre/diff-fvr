# Fixed starts: compare CT-to-X-ray registration on the same cases

Success rates of 2D/3D registration methods are hard to compare, because most studies choose their own X-ray pairs and starting poses. Here both are fixed: **312 starting poses on public pelvis and femur X-rays, and one script that scores a method's results.** Scoring needs no GPU and no images.

| Part | Specimens | X-ray pairs | Starts | Start error | Use |
|---|---|---:|---:|---|---|
| `near` | DeepFluoro 02-06, Femur 02-05 | 90 | 180 | 2 to 93 mm, median 26 | Test: poses predicted by a network |
| `far` | the same nine | 9 | 108 | 18 to 123 mm, median 50 | Test: random shifts of up to 0.60 rad and 60 mm per axis |
| `practice` | DeepFluoro 01, Femur 01 | 2 | 24 | 20 to 101 mm, median 45 | Tune on these only |

## Results so far

Starts that end below 2 mm (and below 5 mm in brackets):

| Method | X-rays | `near` (180) | `far` (108) | `practice` (24) |
|---|---:|---:|---:|---:|
| XVR's own refinement (paper) | 1 | 105 (158) | not run | not run |
| Spatial search (paper) | 2 | 96 (104) | not run | not run |
| Spatial search, wider cloud (paper) | 2 | 69 (77) | not run | not run |
| Spatial search, box fitted to each level | 2 | not run | 17 (25) | 3 (3) |
| Fourier-first search (paper) | 2 | 166 (180) | 87 (88) | 18 (19) |
| Diff-FVR 1.3.0, public function | 2 | 166 (180) | 88 (90) | 18 (19) |

Files: [`results/`](results), scores: [`scores.json`](scores.json). The first five rows are the archived runs of our EMBC 2027 study. In the row "box fitted to each level" the search knew how large the shift could be, which favours it. The last row is [`example_diff_fvr.py`](example_diff_fvr.py) with the public package, which leaves out a half-voxel shift of the CT in our study's pelvis runs.

## Test your method

You need Python 3.10 or newer, about 1.4 GB for the data, and these packages: `pip install numpy torch pydicom huggingface_hub`.

To get only this folder, about 5 MB instead of the whole repository with about 190 MB:

```bash
git clone --depth 1 --filter=blob:none --sparse https://github.com/pareelamre/diff-fvr.git
cd diff-fvr
git sparse-checkout set benchmarks/fixed-starts
cd benchmarks/fixed-starts
```

Then, in this folder:

**1. Get the data.** 256 files of [`eigenvivek/xvr-data`](https://huggingface.co/datasets/eigenvivek/xvr-data), at the version used here. Please read [the licenses](#licenses-and-citation) first.

```bash
python fixed_starts.py download --data DATA
```

**2. Write the list of cases.** This compares every file with the version used here and writes what a method needs for each start into `cases.json`.

```bash
python fixed_starts.py prepare --data DATA --out cases.json
```

**3. Run your method** on every case and save one pose for each start. [`example_diff_fvr.py`](example_diff_fvr.py) is a complete example; only its function `register` is specific to our method. It took 1 hour 47 minutes for all starts on a Tesla T4.

**4. Score it**, next to the results above. This reads the cameras and landmarks only, so it needs no images or CTs:

```bash
python fixed_starts.py score --data DATA mine.json results/*.json
```

## What is in a case

| Key | Meaning |
|---|---|
| `start` | Name of the start; use it in your result file |
| `ct` | The CT file, in Hounsfield units |
| `start_pose` | Rough pose of the **first** X-ray: 4x4 camera-to-CT matrix, in mm |
| `xrays` | First and second X-ray: image file, `size` in pixels of the calibrated square, `sdd` (source to detector, mm), `delx` (mm per pixel), `x0`, `y0` (principal point, mm), `stored_as` |
| `second_from_first` | Relative pose: pose of the second X-ray = pose of the first @ `second_from_first`. It comes from the two reference poses, so it is more exact than what a C-arm would report |
| `marked` | `true` if ConRef doubts one of the two X-rays (see below) |

**Coordinates** are those of [DiffDRR](https://github.com/eigenvivek/DiffDRR) with `orientation='AP'` and its default `reverse_x_axis=True`:

- The world has the scanner axes of the CT file (RAS+), with the centre of the volume as origin.
- The last column of a pose is the X-ray source. The central ray points along minus the second column. Image columns grow along minus the first column, image rows along minus the third.
- The central ray meets the detector at column `(size-1)/2 + x0/delx` and row `(size-1)/2 + y0/delx`, where 0 is the centre of the first pixel.
- So a CT point `p` lies at column `(size-1)/2 + (sdd*q[0]/q[1] + x0)/delx` and row `(size-1)/2 + (sdd*q[2]/q[1] + y0)/delx`, with `q = R.T @ (p - source)` and `R` the rotation in the pose.
- `x0` and `y0` are the numbers stored in the data set. XVR's own registration changes the sign of `x0`. The two differ by one detector pixel, which is 0.1 to 0.2 mm at the bone.

**Images:** `load_xray(DATA, case['xrays'][0])` from `fixed_starts.py` returns the calibrated square in this layout, with larger values where more is absorbed. The X-rays of Femur 04 are stored as line integrals, all others as intensity (`stored_as`). Intensity is only negated; take the logarithm yourself if you need line integrals.

**Check your conversion** before a long run: convert the starting poses to your own coordinates and back, save them as a result file, and score it. The errors must be those that this prints:

```bash
python fixed_starts.py score --data DATA --starts
```

Then run a few `practice` starts: this shows mistakes in the images, such as a mirrored one, which the check above cannot see.

## Result file

```json
{
  "method": "My method",
  "xrays": 2,
  "poses": {
    "near/deepfluoro_subject02_000-098/native": [[...], [...], [...], [0, 0, 0, 1]],
    "near/deepfluoro_subject02_000-098/fourier": null
  }
}
```

- A pose is the 4x4 camera-to-CT matrix of the **first** X-ray, also if your method uses both. `xrays` says how many it uses, 1 or 2.
- `null` means that the method failed. Missing starts and values that are not finite count as failures too.
- You may leave out a whole part. As soon as one start of a part is there, all of its starts count.
- The script stops at unknown names, at starts given twice and at matrices that are not rigid, because these are mistakes in the file and not failures of the method. Write at least six decimals.
- You may add `gpu`, `software`, `seconds`, `median_seconds` and `source` for the reader. The script does not use them.

## Rules

1. Use the same settings for all starts, and tune on `practice` only.
2. Use only what is in `cases.json`, the images and the CT. The reference poses and landmarks in the data set, and `shift` and `error_mm` in `starts.json`, are for scoring only, because they give the answer away.
3. Treat every start on its own. The random starts of a pair lie around its reference pose, so together they would give it away.
4. Report every part you ran in full, with its failures.

The reference poses are public and the script cannot see how a result was made, so this works on trust. To add a result, open a pull request with your file in `results/` and tell us which code and settings made it. Questions are welcome as [issues](https://github.com/pareelamre/diff-fvr/issues).

## How to read the scores

- **The error** is the mean distance between the specimen's landmarks as placed by your pose and by the reference pose (mTRE).
- **Below 2 mm** is the main count. **Below 5 mm** shows whether a method found the right place at all.
- **Do not rank methods by a few tenths of a millimetre.** The reference poses are not that exact. [ConRef](https://arxiv.org/abs/2611.26758), an independent audit, puts four of the five femur references about 1 mm or more from its own.
- **Femur 04:** its reference is [probably about 2 mm off](../../outputs/refinement-budget-20261205/reference-check/README.md), so good registrations end on either side of the limit. The script therefore also counts without it.
- **Marked X-rays:** ConRef lists 23 X-rays that do not fit the others of the same CT. One of them is in 7 pairs of `near` and in 1 of `far`. They stay in, and the script also counts without them.

## Limits

- We chose the cases, and networks that we trained made the `near` starts. The set shows what our method is good at.
- Our method was developed on the practice specimens, but the other X-rays were also used in our studies. For our own rows this is not an untouched test.
- Nine specimens are few. Pairs share X-rays, and starts of one pair are not independent. The femur pairs of `far` are also in `near`, with other starts.
- The set tests registration from a rough start, not how to find one. It has rigid bones only.
- It is for research, not for clinical use.

## Licenses and citation

This folder contains no images, CTs, landmarks or reference poses, only file names, checksums and our own numbers, under this repository's [MIT license](../../LICENSE). The data keep their own terms: DeepFluoro is CC BY-NC 4.0, and the femur data are CC BY-NC-ND 4.0. If you use the set, please cite the data and, for the doubtful X-rays, ConRef:

- **DeepFluoro:** Grupp et al., "Automatic annotation of hip anatomy in fluoroscopy for robust and efficient 2D/3D registration", IJCARS 15, 2020.
- **Femur:** Flepp et al., "Automatic multi-view X-ray/CT registration using bone substructure contours", [arXiv:2506.13292](https://arxiv.org/abs/2506.13292), 2025.
- **Data in this form:** Gopalakrishnan et al., "Rapid patient-specific neural networks for X-ray to volume registration", [Nature 659, 773-781](https://doi.org/10.1038/s41586-026-11045-x), 2026.
- **ConRef:** Yue et al., "ConRef: Auditing Reference Reliability in 2D/3D Registration Benchmarks", [arXiv:2611.26758](https://arxiv.org/abs/2611.26758), 2026.
- **This set:** see [CITATION.cff](../../CITATION.cff), and name the version (`"version": 1` in `starts.json`).

`starts.json` and the archived results are written by [`experiments/make_fixed_starts.py`](../../experiments/make_fixed_starts.py); the [plan](../../docs/plans/2026-12-30-shared-test-set.md) explains the choices.
