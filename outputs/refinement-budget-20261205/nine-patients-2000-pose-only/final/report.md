# exp68: fine-tuning without the image loss

**Correction, 25 December 2026:** the rows of femur subject04 come from wrongly converted X-rays. Successes and decisions do not change, but its
start errors, final errors and times do. Corrected version: [../../femur04-repeat/final/exp68/report.md](../../femur04-repeat/final/exp68/report.md).

Success = final mTRE < 2 mm after XVR's native refinement, 2000 updates. D = image-trained minus pose-only; intervals resample patients (10,000 resamples, seed 64), not training seeds: there is one per network. Plan: `docs/plans/2026-12-22-exp68-pose-only-control.md`.

Reading fixed in the plan: **image term not shown to be needed**.

| Image-trained network | Its success | Pose-only success | Only image / only pose | D, 95% interval | Helped | Matched |
| --- | ---: | ---: | ---: | --- | --- | --- |
| native | 54/91 | 53/91 | 2/1 | +1.1 (-3.3 to +6.3) points | no | yes |
| fourier | 53/91 | 53/91 | 1/1 | +0.0 (-3.4 to +3.0) points | no | yes |

## Secondary, descriptive

- Held-out error, pose-only / native: geometric mean 0.81 (range 0.56-1.08); pose-only worse in 1 and better in 8 of 9 patients (better).
- Held-out error, pose-only / fourier: geometric mean 1.02 (range 0.68-1.35); pose-only worse in 6 and better in 3 of 9 patients (no consistent difference).
- Prediction on acquired views, pose-only minus native: median -5.94 mm over 91 views; pose-only closer on 61, native closer on 30.
- Prediction on acquired views, pose-only minus fourier: median +0.09 mm over 91 views; pose-only closer on 45, fourier closer on 46.
- With exp64's Fourier search before the refinement: 55/91 pose-only, 55/91 native.
- With exp64's Fourier search before the refinement: 55/91 pose-only, 53/91 fourier.
- Median held-out error before training (mm): native 73.5, fourier 73.5, pose 73.5.
- Median time per update (s), different sessions: native 1.006, fourier 0.540, pose 0.438.

## Per patient

| Patient | Views | Success native / Fourier / pose-only | Held-out error native / Fourier / pose-only (mm) |
| --- | ---: | ---: | ---: |
| deepfluoro/subject02 | 21 | 19 / 19 / 19 | 16.4 / 14.1 / 15.1 |
| deepfluoro/subject03 | 5 | 5 / 5 / 5 | 18.3 / 14.3 / 17.4 |
| deepfluoro/subject04 | 10 | 8 / 8 / 8 | 16.9 / 14.6 / 12.1 |
| deepfluoro/subject05 | 11 | 11 / 11 / 11 | 12.6 / 10.8 / 10.8 |
| deepfluoro/subject06 | 5 | 4 / 4 / 4 | 12.3 / 12.8 / 13.3 |
| femur/subject02 | 11 | 5 / 4 / 3 | 15.9 / 13.2 / 8.9 |
| femur/subject03 | 10 | 2 / 2 / 2 | 17.3 / 10.9 / 14.8 |
| femur/subject04 | 9 | 0 / 0 / 0 | 11.0 / 8.3 / 9.1 |
| femur/subject05 | 9 | 0 / 0 / 1 | 16.2 / 9.9 / 10.3 |
