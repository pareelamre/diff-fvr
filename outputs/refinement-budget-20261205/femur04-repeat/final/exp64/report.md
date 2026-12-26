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

## Femur (4 patients, 39 views)

| Comparison | Starts | Baseline success | New success | Gained/lost (p) | Patients better | Success difference, 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Whole pipeline: Fourier XVR vs native XVR, both + XVR pyramid | 39 | 4 | 6 | 2/0 (0.5) | 1/4 | +0.000 to +0.143 |
| Refinement: Fourier search + pyramid vs pyramid (both initializers) | 78 | 10 | 15 | 6/1 (0.125) | 2/4 | +0.000 to +0.125 |

Training speedup (native / Fourier, per patient): median 1.76x (range 1.76-1.77). Whole-pipeline speedup: median 1.41x (range 1.36-1.53). Refinement time ratio (pyramid / Fourier search + pyramid, per start): median 0.86.

| Initializer | Arm | Starts | Success | Median start mTRE (mm) | Median final mTRE (mm) | Median time (s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| native | xvr-pyramid | 39 | 4 | 67.32 | 3.61 | 28.10 |
| native | fourier-pyramid | 39 | 8 | 67.32 | 3.14 | 32.15 |
| fourier | xvr-pyramid | 39 | 6 | 42.80 | 3.79 | 27.33 |
| fourier | fourier-pyramid | 39 | 7 | 42.80 | 3.31 | 32.01 |

## Pooled (9 patients, 91 views)

| Comparison | Starts | Baseline success | New success | Gained/lost (p) | Patients better | Success difference, 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Whole pipeline: Fourier XVR vs native XVR, both + XVR pyramid | 91 | 51 | 53 | 2/0 (0.5) | 1/9 | +0.000 to +0.071 |
| Refinement: Fourier search + pyramid vs pyramid (both initializers) | 182 | 104 | 109 | 6/1 (0.125) | 2/9 | +0.000 to +0.068 |

Training speedup (native / Fourier, per patient): median 1.77x (range 1.76-1.78). Whole-pipeline speedup: median 1.53x (range 1.36-1.70). Refinement time ratio (pyramid / Fourier search + pyramid, per start): median 0.64.

| Initializer | Arm | Starts | Success | Median start mTRE (mm) | Median final mTRE (mm) | Median time (s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| native | xvr-pyramid | 91 | 51 | 43.09 | 1.40 | 8.27 |
| native | fourier-pyramid | 91 | 55 | 43.09 | 1.32 | 12.82 |
| fourier | xvr-pyramid | 91 | 53 | 32.77 | 1.44 | 7.95 |
| fourier | fourier-pyramid | 91 | 54 | 32.77 | 1.26 | 13.14 |

## Per patient

| Patient | Views | Training native / Fourier (s) | native/xvr-pyramid | native/fourier-pyramid | fourier/xvr-pyramid | fourier/fourier-pyramid | Source archive |
| --- | ---: | --- | ---: | ---: | ---: | ---: | --- |
| deepfluoro/subject02 | 21 | 523 / 296 | 19 | 19 | 19 | 19 | c72d1759d65f |
| deepfluoro/subject03 | 5 | 528 / 300 | 5 | 5 | 5 | 5 | c72d1759d65f |
| deepfluoro/subject04 | 10 | 533 / 303 | 8 | 8 | 8 | 8 | c72d1759d65f |
| deepfluoro/subject05 | 11 | 530 / 299 | 11 | 11 | 11 | 11 | c72d1759d65f |
| deepfluoro/subject06 | 5 | 520 / 293 | 4 | 4 | 4 | 4 | c72d1759d65f |
| femur/subject02 | 11 | 538 / 303 | 2 | 5 | 4 | 4 | 633311452f99 |
| femur/subject03 | 10 | 545 / 308 | 2 | 2 | 2 | 2 | c72d1759d65f |
| femur/subject04 | 9 | 508 / 289 | 0 | 0 | 0 | 0 | 1bb730815a07 |
| femur/subject05 | 9 | 541 / 307 | 0 | 1 | 0 | 1 | c72d1759d65f |

## Preregistered decisions

- Matched success (pooled interval lower end above -0.10): **yes**.
- Femur refinement gain (fourier-pyramid has more gains than losses with sign-test p < 0.05, and more successes in at least 3 of 4 femur patients): **no**.

Both tests count paired starts as independent, but the two initializers of a view share its image and the views of a patient share its anatomy and models; the percentile bootstrap resamples only nine patients. The p-values and intervals are therefore optimistic; the patients-better count is the patient-level check.
