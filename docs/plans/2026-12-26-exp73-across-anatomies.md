# exp73, check across anatomies: does the same short training start the Fourier search on femur, pelvis and vessels?

Written on 26 December 2026 and frozen by the commit that adds its code, before any run. It comes between step 1 and step 2 of
`docs/plans/2026-12-26-exp73-short-training.md`. The user asked for a check across femur, pelvis and vessels instead of three trainings on one patient.

## Why

Step 1 (`outputs/refinement-budget-20261205/short-training/README.md`) found that fixed starts without a network solve as many pairs as 100 training
updates on three femur patients (29 of 30 each), but only 3 of 10 pairs of femur subject01. No trained network has been searched from on that
patient, and none on vessels.

| Pairs below 2 mm, 35-degree grid | Fixed starts | Public network | 100 updates |
| --- | ---: | ---: | ---: |
| Femur subjects 02, 03, 05 | 29/30 | 0/30 | 29/30 (exp72) |
| Femur subject01 | 3/10 | 0/10 | **this check** |
| Pelvis subjects 02 to 06 | 35/52 | 50/52 | 52/52 (exp72) |
| Vessels, ten patients | **this check** | prediction error only | **this check** |

The pelvis needs no new run: the same 52 pairs have all three results. Its subject01 stays for step 2.

## What runs

- **Training:** exp72's recipe, 100 updates from XVR's public network, pose loss only, training images drawn by PoU-FVR, one run per patient with a new
  random seed (20261227). For vessels it uses the pose range, detector and alignment file of XVR's own vessel script; that script also uses an image loss and 500 updates.
- **Vessel X-rays** are read with XVR's reader and its vessel settings: background subtracted, no crop.
- **Pairs:** the 10 pairs of femur subject01 from step 1, and one pair per Ljubljana patient: frontal X-ray first, lateral second, as in the earlier vessel experiments.
- **Search:** the two-view Fourier-first search of exp66 (bone) and of the vessel pipeline (DiffDRR refinement), both with the 35-degree grid. Nothing else changes.
- **Fixed starts for vessels**, by step 1's femur rule: the middle of XVR's training range and 67.5 degrees to either side (-37.5, 30, 97.5 degrees);
  the result with the lowest image loss counts.
- Before training, the Fourier images must agree with XVR's own at 16 random poses (median correlation at least 0.9, exp70's limit); otherwise the patient stops with an error.

Success is a final mTRE below 2 mm. A start whose search raises an error counts as a failure. A missing pair stops the analysis.

## Rule

- **A, femur:** the trained starts solve at least 7 of the 10 pairs of subject01. Otherwise the third condition of step 2 cannot be met and step 2 is not run.
- **B, vessels:** the trained starts solve at least 9 of the 10 pairs. Otherwise the paper must not say that the same short training serves all three anatomies.
- **C, is it needed on vessels:** the trained starts solve at least 3 pairs more than the fixed ones. Otherwise the report says that vessels do not need it.

If A fails, idea 1 ends. If A passes, step 2 can be proposed again, with vessels if B passes too. One training run per patient cannot show how much results vary.

## Known before the run

- Every frontal vessel X-ray lies at most 30.4 degrees per axis from its nearest fixed start, and the closest fixed start is 9 to 34 mm off. With the
  15-degree grid the vessel search solved 18 of 18 starts turned by up to 17 degrees per axis (exp67). The fixed starts will probably succeed, so C will probably fail.
- The ten vessel patients and femur subject01 were used in earlier experiments of this project. One vessel pair per patient is a small number.
- The two views of a pair keep their known relative position, as in all two-view results of this project.

- XVR's code knows two orientations of a CT and warns for the vessel scans, which have a third one. Their alignment file is one shift without rotation,
  the same for all ten patients. XVR's reading and the usual one differ by the direction of its front-to-back part, 42 mm in the start of the training.
  This check keeps XVR's reading, as in its own vessel script. The bone scans are not affected.

## Correction after the first trial run

The first trial stopped at the vessel patient, before any vessel search: a helper that writes the report's turn angles accepted square X-rays only. It
now reads the reference pose directly. The femur part of the trial had finished one search. No setting, start or rule was changed.

## Cost

A vessel search takes about 85 s per start with the small grid (exp67) and more with the wide one. One private Colab T4, one task at a time:

| Part | Hours |
| --- | ---: |
| Femur subject01: training and 10 searches | 0.1 |
| Vessels: ten trainings, 40 searches | 1.4 |
| Preparation and a small trial (one femur pair, one vessel start) | 0.2 |
| **Total** | **1.7** |

No tuning after results are seen. A case is repeated only if the machine or the session failed.
