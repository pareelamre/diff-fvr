# exp64: the single-view pipeline on the nine remaining bone patients

**Correction, 25 December 2026:** the rows of femur subject04 come from wrongly converted X-rays. Successes and decisions do not change, but its
start errors, final errors and times do. Corrected version: [../../femur04-repeat/final/exp64/report.md](../../femur04-repeat/final/exp64/report.md).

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

Training speedup (native / Fourier, per patient): median 1.77x (range 1.76-1.77). Whole-pipeline speedup: median 1.39x (range 1.36-1.44). Refinement time ratio (pyramid / Fourier search + pyramid, per start): median 0.89.

| Initializer | Arm | Starts | Success | Median start mTRE (mm) | Median final mTRE (mm) | Median time (s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| native | xvr-pyramid | 39 | 4 | 84.12 | 8.30 | 29.47 |
| native | fourier-pyramid | 39 | 8 | 84.12 | 3.93 | 33.06 |
| fourier | xvr-pyramid | 39 | 6 | 55.86 | 6.69 | 28.48 |
| fourier | fourier-pyramid | 39 | 7 | 55.86 | 3.79 | 33.17 |

## Pooled (9 patients, 91 views)

| Comparison | Starts | Baseline success | New success | Gained/lost (p) | Patients better | Success difference, 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Whole pipeline: Fourier XVR vs native XVR, both + XVR pyramid | 91 | 51 | 53 | 2/0 (0.5) | 1/9 | +0.000 to +0.071 |
| Refinement: Fourier search + pyramid vs pyramid (both initializers) | 182 | 104 | 109 | 6/1 (0.125) | 2/9 | +0.000 to +0.068 |

Training speedup (native / Fourier, per patient): median 1.77x (range 1.76-1.78). Whole-pipeline speedup: median 1.52x (range 1.36-1.70). Refinement time ratio (pyramid / Fourier search + pyramid, per start): median 0.68.

| Initializer | Arm | Starts | Success | Median start mTRE (mm) | Median final mTRE (mm) | Median time (s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| native | xvr-pyramid | 91 | 51 | 48.55 | 1.40 | 8.27 |
| native | fourier-pyramid | 91 | 55 | 48.55 | 1.32 | 12.82 |
| fourier | xvr-pyramid | 91 | 53 | 37.51 | 1.44 | 7.99 |
| fourier | fourier-pyramid | 91 | 54 | 37.51 | 1.26 | 13.14 |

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
| femur/subject04 | 9 | 535 / 302 | 0 | 0 | 0 | 0 | 633311452f99 |
| femur/subject05 | 9 | 541 / 307 | 0 | 1 | 0 | 1 | c72d1759d65f |

## Preregistered decisions

- Matched success (pooled interval lower end above -0.10): **yes**.
- Femur refinement gain (fourier-pyramid has more gains than losses with sign-test p < 0.05, and more successes in at least 3 of 4 femur patients): **no**.

Both tests count paired starts as independent, but the two initializers of a view share its image and the views of a patient share its anatomy and models; the percentile bootstrap resamples only nine patients. The p-values and intervals are therefore optimistic; the patients-better count is the patient-level check.

## Secondary: all 11 patients (adds subject01 from exp61, first Fourier initializer)

| Group | Comparison | Starts | Baseline | New | Gained/lost (p) | Patients better | 95% interval |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| DeepFluoro pelvis | Whole pipeline | 78 | 69 | 69 | 0/0 (1) | 0/6 | +0.000 to +0.000 |
| DeepFluoro pelvis | Refinement | 156 | 138 | 138 | 0/0 (1) | 0/6 | +0.000 to +0.000 |
| Femur | Whole pipeline | 49 | 11 | 11 | 2/2 (1) | 1/5 | -0.122 to +0.115 |
| Femur | Refinement | 98 | 22 | 29 | 11/4 (0.118) | 3/5 | +0.021 to +0.120 |
| Pooled | Whole pipeline | 127 | 80 | 80 | 2/2 (1) | 1/11 | -0.047 to +0.046 |
| Pooled | Refinement | 254 | 160 | 167 | 11/4 (0.118) | 3/11 | +0.000 to +0.064 |
