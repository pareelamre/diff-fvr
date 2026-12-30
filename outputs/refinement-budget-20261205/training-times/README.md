# exp77: XVR training times without PyTorch's reproducibility mode

Plan, frozen before the run: `docs/plans/2026-12-30-exp77-training-time.md`. Nine specimens, three arms, 110 updates each, one Colab Tesla T4,
30 December 2026, 31 minutes from commit ea14f6a. `final/summary.json` is the planned analysis:

    python -m experiments.exp77_training_time aggregate --results colab/exp77-results.zip --out final/summary.json

## Result

The published training times came from runs in the reproducibility mode, which slows XVR's own renderer about eight times. Without it, **PoU-FVR in the image loss still
makes training faster, but less: 1.52 times instead of 1.77 at 500 updates, and 1.62 instead of 1.83 at 2000.** This is above the plan's limit of 1.2, so the claim stays with the
new numbers.

| Speed-up of PoU-FVR over XVR's renderer, median (range) | Published | Without the mode |
| --- | ---: | ---: |
| Training, 500 updates | 1.77 (1.76 to 1.78) | **1.52** (1.44 to 1.53) |
| Training, 2000 updates | 1.83 (1.80 to 1.85) | **1.62** (1.55 to 1.66) |
| With registration, 500 updates | 1.53 (1.36 to 1.70) | **1.26** (1.13 to 1.42) |
| With registration, 2000 updates | 1.74 (1.60 to 1.80) | **1.50** (1.33 to 1.58) |

| Median per update (ms) | Published: XVR / PoU-FVR | Without the mode: XVR / PoU-FVR |
| --- | ---: | ---: |
| Training images (XVR's renderer in both) | 376 / 376 | 47 / 46 |
| Network, forward | 13 / 13 | 16 / 16 |
| Predicted poses | 378 / 7 | 52 / 6.6 |
| Rest, including the backward pass | 244 / 144 | 222 / 127 |
| Whole update | 1006 / 540 | **340 / 198** |
| Whole update with the pose term alone | 438 | **119** |

- The render of the predicted poses is 8 times faster, not about 50. The training images no longer take most of an update; the backward pass does.
- An update with the pose term alone is the fastest: 119 ms, against 198 ms with PoU-FVR in the image loss. It reached matched success in exp68.
- **Not affected:** success counts, errors, and registration times. They come from other measurements.

## Checks

- All 27 runs completed; none was repeated. Each recorded that the mode was off, and the three arms of a specimen saw the same poses, contrasts and initial weights.
- The same code gives the published speed-ups from the archived runs, and the plan's time formula is within 0.8% of each of them.
- `final/second_count.py`, plain code that uses nothing from `experiments/`, gives the same numbers.
- The time of an update hardly drifts during a run (second half against first half at most 3%). Single updates vary more, most with the pose term alone (10 to 90% range up to 25% of the median).
- The check of 29 December on DeepFluoro02 gave 313 to 324 ms and 192 to 210 ms; here it is 308 and 189 ms.
- Not measured: a complete run of 500 or 2000 updates without the mode. The training times are set-up + updates x median, as the plan says.
