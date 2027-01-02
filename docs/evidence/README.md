# Evidence files

Dated snapshots behind reported numbers. Corrections are listed here, and the old files stay as they were.

`2027-01-02-learning-figures.json` corrects nothing: it differs from `2026-12-30-learning-figures.json` only in `bins`. Fig. 2 of the EMBC draft now
shows three groups of starts, because only 3 of the 180 starts were more than 80 mm off.

## Correction, 2 January 2027: speed against NanoDRR

The search was published as 3.1 (full) and 2.0 times (short) faster with PoU-FVR than with NanoDRR (exp75). That NanoDRR drew the full CT with 500 samples per ray. With the CT at half resolution and 64 samples,
NanoDRR takes 0.92 to 1.03 times as long as PoU-FVR and solves the same pairs. With the setup of the renderers counted, it is the faster one
([speed check](../plans/2026-12-31-exp78-speed-check.md)).

| What not to use | Use instead |
| --- | --- |
| "PoU-FVR makes the search 2 to 3 times faster than NanoDRR" without the settings | "than NanoDRR with 500 samples per ray; at fast settings both are equally fast" |
| The same as a statement about spatial renderers in general | DiffDRR: 5.7 (full) and 2.9 times (short) at fast settings, 41 and 19 times at 500 samples ([exp82](../plans/2027-01-02-exp82-diffdrr-speed.md)) |

Success counts, errors and the measured times themselves are unchanged.

## Correction, 30 December 2026: training times

XVR was trained in PyTorch's reproducibility mode, which slows XVR's own renderer about eight times, and the published training times came from
these runs. All nine specimens were timed again without the mode (exp77): [plan](../plans/2026-12-30-exp77-training-time.md),
[results](../../outputs/refinement-budget-20261205/training-times/README.md).

| File | What not to use | Use instead |
| --- | --- | --- |
| `2026-12-11-` to `2026-12-25-pipeline-numbers.json` | XVR's training and pipeline time ratios, time of a pose-only update | `2026-12-30-pipeline-numbers.json` |
| `2026-12-22-` and `2026-12-25-learning-figures.json` | cost of a training update | `2026-12-30-learning-figures.json` |

PoU-FVR makes training 1.52 times faster (500 updates) and 1.62 times (2000), not 1.77 and 1.83; with registration 1.26 and 1.50 times, not 1.53 and 1.74.
Success counts, errors and registration times are unchanged.

## Correction, 25 December 2026: femur subject04

Our single-view code linearized the X-rays of femur subject04 although they are stored linearized. The networks and XVR's refinement
therefore saw wrong images of this patient in exp64, exp65 and exp68, and the two-view searches of exp67's `views` study started from wrong
predictions. The patient was repeated (exp71): [plan](../plans/2026-12-25-exp71-femur04-repeat.md),
[results](../../outputs/refinement-budget-20261205/femur04-repeat/README.md).

| File | What not to use | Use instead |
| --- | --- | --- |
| `2026-12-11-`, `2026-12-16-` and `2026-12-24-pipeline-numbers.json` | XVR's training and pipeline time ratios, held-out errors against the pose-only network | `2026-12-25-pipeline-numbers.json` |
| `2026-12-20-exp67-summary.json` | femur subject04 in the `views` study | [`exp67-summary.json`](../../outputs/refinement-budget-20261205/femur04-repeat/final/exp67-summary.json) of the repeat |
| `2026-12-20-capture-figures.json` | all counts from predicted poses (`Learn...`) | the table below |
| `2026-12-22-learning-figures.json` | all counts and errors from predicted poses (`Learn...`), start and held-out errors, training curves and costs | `2026-12-25-learning-figures.json` |

Starts from predicted poses that ended below 2 mm:

| Method | All 182: published | corrected | 180 of the EMBC draft: published | corrected |
| --- | ---: | ---: | ---: | ---: |
| Fourier-first search | 164 | 168 | 162 | 166 |
| Spatial search | 97 | 98 | 95 | 96 |
| Spatial search, wider cloud | 70 | 71 | 68 | 69 |
| XVR's refinement, one view | 107 | 107 | 105 | 105 |

The statement that Fourier-first search lost every start of this patient was wrong: 4 of its 18 starts end below 2 mm, and all 18 end 1.9 to
2.5 mm from the reference. Single-view successes, their intervals and every preset decision are unchanged. Results from starts
around the reference pose never used the wrong conversion and stay valid.
