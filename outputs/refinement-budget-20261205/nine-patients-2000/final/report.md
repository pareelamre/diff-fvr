# exp64: the single-view pipeline on the nine remaining bone patients

**Correction, 25 December 2026:** the rows of femur subject04 come from wrongly converted X-rays. Successes and decisions do not change, but its
start errors, final errors and times do. Corrected version: [../../femur04-repeat/final/exp65/report.md](../../femur04-repeat/final/exp65/report.md).

Success = final mTRE < 2 mm. Gains/losses are paired starts with exact two-sided sign tests; intervals resample patients (10,000 resamples, seed 64). Plan: `docs/plans/2026-12-07-exp64-nine-patient-extension.md`.

## DeepFluoro pelvis (5 patients, 52 views)

| Comparison | Starts | Baseline success | New success | Gained/lost (p) | Patients better | Success difference, 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Whole pipeline: Fourier XVR vs native XVR, both + XVR pyramid | 52 | 47 | 47 | 0/0 (1) | 0/5 | +0.000 to +0.000 |
| Refinement: Fourier search + pyramid vs pyramid (both initializers) | 104 | 94 | 94 | 0/0 (1) | 0/5 | +0.000 to +0.000 |

Training speedup (native / Fourier, per patient): median 1.83x (range 1.82-1.83). Whole-pipeline speedup: median 1.77x (range 1.73-1.80). Refinement time ratio (pyramid / Fourier search + pyramid, per start): median 0.60.

| Initializer | Arm | Starts | Success | Median start mTRE (mm) | Median final mTRE (mm) | Median time (s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| native | xvr-pyramid | 52 | 47 | 25.01 | 0.42 | 7.20 |
| native | fourier-pyramid | 52 | 47 | 25.01 | 0.44 | 11.94 |
| fourier | xvr-pyramid | 52 | 47 | 22.31 | 0.47 | 7.07 |
| fourier | fourier-pyramid | 52 | 47 | 22.31 | 0.47 | 11.63 |

## Femur (4 patients, 39 views)

| Comparison | Starts | Baseline success | New success | Gained/lost (p) | Patients better | Success difference, 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Whole pipeline: Fourier XVR vs native XVR, both + XVR pyramid | 39 | 7 | 6 | 0/1 (1) | 0/4 | -0.071 to +0.000 |
| Refinement: Fourier search + pyramid vs pyramid (both initializers) | 78 | 13 | 14 | 1/0 (1) | 1/4 | +0.000 to +0.041 |

Training speedup (native / Fourier, per patient): median 1.84x (range 1.83-1.85). Whole-pipeline speedup: median 1.64x (range 1.60-1.66). Refinement time ratio (pyramid / Fourier search + pyramid, per start): median 0.89.

| Initializer | Arm | Starts | Success | Median start mTRE (mm) | Median final mTRE (mm) | Median time (s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| native | xvr-pyramid | 39 | 7 | 56.63 | 4.54 | 40.41 |
| native | fourier-pyramid | 39 | 8 | 56.63 | 3.69 | 44.80 |
| fourier | xvr-pyramid | 39 | 6 | 44.89 | 4.63 | 40.13 |
| fourier | fourier-pyramid | 39 | 6 | 44.89 | 4.43 | 44.70 |

## Pooled (9 patients, 91 views)

| Comparison | Starts | Baseline success | New success | Gained/lost (p) | Patients better | Success difference, 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Whole pipeline: Fourier XVR vs native XVR, both + XVR pyramid | 91 | 54 | 53 | 0/1 (1) | 0/9 | -0.035 to +0.000 |
| Refinement: Fourier search + pyramid vs pyramid (both initializers) | 182 | 107 | 108 | 1/0 (1) | 1/9 | +0.000 to +0.019 |

Training speedup (native / Fourier, per patient): median 1.83x (range 1.82-1.85). Whole-pipeline speedup: median 1.73x (range 1.60-1.80). Refinement time ratio (pyramid / Fourier search + pyramid, per start): median 0.67.

| Initializer | Arm | Starts | Success | Median start mTRE (mm) | Median final mTRE (mm) | Median time (s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| native | xvr-pyramid | 91 | 54 | 32.32 | 1.33 | 8.02 |
| native | fourier-pyramid | 91 | 55 | 32.32 | 1.33 | 13.02 |
| fourier | xvr-pyramid | 91 | 53 | 25.85 | 1.20 | 7.88 |
| fourier | fourier-pyramid | 91 | 53 | 25.85 | 1.22 | 12.60 |

## Per patient

| Patient | Views | Training native / Fourier (s) | native/xvr-pyramid | native/fourier-pyramid | fourier/xvr-pyramid | fourier/fourier-pyramid | Source archive |
| --- | ---: | --- | ---: | ---: | ---: | ---: | --- |
| deepfluoro/subject02 | 21 | 2041 / 1117 | 19 | 19 | 19 | 19 | f75b545f4931 |
| deepfluoro/subject03 | 5 | 2056 / 1128 | 5 | 5 | 5 | 5 | f75b545f4931 |
| deepfluoro/subject04 | 10 | 2068 / 1133 | 8 | 8 | 8 | 8 | f75b545f4931 |
| deepfluoro/subject05 | 11 | 2058 / 1127 | 11 | 11 | 11 | 11 | f75b545f4931 |
| deepfluoro/subject06 | 5 | 2032 / 1112 | 4 | 4 | 4 | 4 | f75b545f4931 |
| femur/subject02 | 11 | 2030 / 1106 | 5 | 5 | 4 | 4 | f75b545f4931 |
| femur/subject03 | 10 | 2052 / 1112 | 2 | 2 | 2 | 2 | f75b545f4931 |
| femur/subject04 | 9 | 2030 / 1107 | 0 | 0 | 0 | 0 | f75b545f4931 |
| femur/subject05 | 9 | 2095 / 1148 | 0 | 1 | 0 | 0 | f75b545f4931 |

## Preregistered decisions

- Matched success (pooled interval lower end above -0.10): **yes**.
- Femur refinement gain (fourier-pyramid has more gains than losses with sign-test p < 0.05, and more successes in at least 3 of 4 femur patients): **no**.

Both tests count paired starts as independent, but the two initializers of a view share its image and the views of a patient share its anatomy and models; the percentile bootstrap resamples only nine patients. The p-values and intervals are therefore optimistic; the patients-better count is the patient-level check.
