# exp64: the single-view pipeline on the nine remaining bone patients

Success = final mTRE < 2 mm. Gains/losses are paired starts with exact two-sided sign tests; intervals resample patients (10,000 resamples, seed 64). Plan: `docs/plans/2026-12-07-exp64-nine-patient-extension.md`.

## DeepFluoro pelvis (5 patients, 52 views)

| Comparison | Starts | Baseline success | New success | Gained/lost (p) | Patients better | Success difference, 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Whole pipeline: Fourier XVR vs native XVR, both + XVR pyramid | 52 | 47 | 47 | 0/0 (1) | 0/5 | +0.000 to +0.000 |
| Refinement: Fourier search + pyramid vs pyramid (both initializers) | 104 | 94 | 94 | 0/0 (1) | 0/5 | +0.000 to +0.000 |

Training speedup (native / Fourier, per patient): median 1.77x (range 1.76-1.78). Whole-pipeline speedup: median 1.61x (range 1.52-1.70). Refinement time ratio (pyramid / Fourier search + pyramid, per start): median 0.60.

| Initializer | Arm | Starts | Success | Median start mTRE (mm) | Median final mTRE (mm) | Median time (s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| native | xvr-pyramid | 52 | 47 | 21.48 | 0.46 | 7.15 |
| native | fourier-pyramid | 52 | 47 | 21.48 | 0.44 | 11.88 |
| fourier | xvr-pyramid | 52 | 47 | 22.18 | 0.45 | 7.18 |
| fourier | fourier-pyramid | 52 | 47 | 22.18 | 0.39 | 12.04 |

## Femur (2 patients, 19 views)

| Comparison | Starts | Baseline success | New success | Gained/lost (p) | Patients better | Success difference, 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Whole pipeline: Fourier XVR vs native XVR, both + XVR pyramid | 19 | 2 | 2 | 0/0 (1) | 0/2 | +0.000 to +0.000 |
| Refinement: Fourier search + pyramid vs pyramid (both initializers) | 38 | 4 | 6 | 2/0 (0.5) | 1/2 | +0.000 to +0.111 |

Training speedup (native / Fourier, per patient): median 1.76x (range 1.76-1.77). Whole-pipeline speedup: median 1.37x (range 1.36-1.37). Refinement time ratio (pyramid / Fourier search + pyramid, per start): median 0.90.

| Initializer | Arm | Starts | Success | Median start mTRE (mm) | Median final mTRE (mm) | Median time (s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| native | xvr-pyramid | 19 | 2 | 62.74 | 4.74 | 30.73 |
| native | fourier-pyramid | 19 | 3 | 62.74 | 3.68 | 33.76 |
| fourier | xvr-pyramid | 19 | 2 | 43.25 | 6.69 | 31.95 |
| fourier | fourier-pyramid | 19 | 3 | 43.25 | 3.31 | 34.06 |

## Pooled (7 patients, 71 views)

| Comparison | Starts | Baseline success | New success | Gained/lost (p) | Patients better | Success difference, 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Whole pipeline: Fourier XVR vs native XVR, both + XVR pyramid | 71 | 49 | 49 | 0/0 (1) | 0/7 | +0.000 to +0.000 |
| Refinement: Fourier search + pyramid vs pyramid (both initializers) | 142 | 98 | 100 | 2/0 (0.5) | 1/7 | +0.000 to +0.048 |

Training speedup (native / Fourier, per patient): median 1.77x (range 1.76-1.78). Whole-pipeline speedup: median 1.59x (range 1.36-1.70). Refinement time ratio (pyramid / Fourier search + pyramid, per start): median 0.63.

| Initializer | Arm | Starts | Success | Median start mTRE (mm) | Median final mTRE (mm) | Median time (s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| native | xvr-pyramid | 71 | 49 | 34.33 | 0.81 | 7.51 |
| native | fourier-pyramid | 71 | 50 | 34.33 | 0.81 | 12.33 |
| fourier | xvr-pyramid | 71 | 49 | 30.52 | 0.81 | 7.48 |
| fourier | fourier-pyramid | 71 | 50 | 30.52 | 0.81 | 12.51 |

## Per patient

| Patient | Views | Training native / Fourier (s) | native/xvr-pyramid | native/fourier-pyramid | fourier/xvr-pyramid | fourier/fourier-pyramid |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| deepfluoro/subject02 | 21 | 523 / 296 | 19 | 19 | 19 | 19 |
| deepfluoro/subject03 | 5 | 528 / 300 | 5 | 5 | 5 | 5 |
| deepfluoro/subject04 | 10 | 533 / 303 | 8 | 8 | 8 | 8 |
| deepfluoro/subject05 | 11 | 530 / 299 | 11 | 11 | 11 | 11 |
| deepfluoro/subject06 | 5 | 520 / 293 | 4 | 4 | 4 | 4 |
| femur/subject03 | 10 | 545 / 308 | 2 | 2 | 2 | 2 |
| femur/subject05 | 9 | 541 / 307 | 0 | 1 | 0 | 1 |

## Preregistered decisions

- Matched success (pooled interval lower end above -0.10): **yes**.
- Femur refinement gain (p < 0.05 and at least 3 of 4 patients better): **no**.
