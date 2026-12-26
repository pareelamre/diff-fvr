# exp71: femur subject04 repeated with the right X-ray conversion

Plan: `docs/plans/2026-12-25-exp71-femur04-repeat.md`. Run on 25 December 2026 on one Colab Tesla T4. The archived learned runs of this
patient linearized X-rays that are stored linearized; they are invalid and are replaced here. All other patients keep their rows.

`colab/` holds the four results archives, `final/` the four corrected summaries (exp64, exp65, exp68, exp67 `views`) and
`final/patient.json` the old and new results of this patient side by side:

    python -m experiments.exp71_femur04_repeat aggregate --short colab/short-results.zip --long colab/long-results.zip \
        --pose colab/pose-results.zip --views colab/views-results.zip --out final

## This patient

Every network trained on the archived samples from the archived initial state (rule 3). Median start error on the nine acquired views:

| Network | Updates | Held-out error, old / new (mm) | Start error, old / new (mm) | One view, below 2 mm |
| --- | ---: | ---: | ---: | ---: |
| native | 500 | 40.1 / 25.5 | 135.3 / 47.8 | 0/9, as before |
| Fourier | 500 | 24.5 / 30.8 | 108.0 / 35.3 | 0/9, as before |
| native | 2000 | 11.0 / 12.5 | 159.8 / 24.8 | 0/9, as before |
| Fourier | 2000 | 8.3 / 10.3 | 114.9 / 26.3 | 0/9, as before |
| pose loss only | 2000 | 9.1 / 9.1 | 131.2 / 20.6 | 0/9, as before |

Held-out poses are simulated, so the conversion does not enter them. They still differ between two runs of an image-trained network with
the same samples and seed; the pose-only network, which renders no prediction, came out identical.

Two views, 18 starts (5.5 to 49.8 mm and 2.5 to 8.5 degrees off; the invalid ones were 63 to 224 mm and 15 to 85 degrees off):

| Method | Below 2 mm, old / new | Final error, new (mm) |
| --- | ---: | --- |
| Fourier-first search | 0/18, 4/18 | 1.87 to 2.52 |
| Spatial search | 0/18, 1/18 | 1.80 to 43.68 |
| Spatial search, wider cloud | 0/18, 1/18 | 1.89 to 38.19 |

From the two networks' starts, Fourier-first search ended in the same pose: the landmarks of the two results differ by at most 0.07 mm on
average in eight of nine pairs and by 0.17 mm in the ninth (21-08). Its 14 misses are therefore not lost searches. The pose it finds lies 1.9 to 2.5 mm from
the reference. Whether the reference or the image score is off by that much was not tested.

## Totals

| Result | Published | Corrected |
| --- | ---: | ---: |
| exp64, native / Fourier, 500 updates | 51/91, 53/91 | unchanged |
| exp65, native / Fourier, 2000 updates | 54/91, 53/91 | unchanged |
| exp68, pose loss only | 53/91 | unchanged |
| exp67 `views`, Fourier-first search | 164/182 | 168/182 |
| exp67 `views`, spatial search | 97/182 | 98/182 |
| exp67 `views`, spatial search, wider cloud | 70/182 | 71/182 |
| exp67 `views`, XVR's refinement, one view | 107/182 | unchanged |

Without the pair shared with the Array manuscript (180 starts, as in the paper): 166, 96, 69 and 105. No preset reading changed: success is
matched at both budgets, the refinement gain on femur is not met, and the image loss is not shown to be needed.

## Rule 6, wider Fourier search

Fourier-first search ended below 2 mm on 4 of 18 starts, fewer than the 16 at which the plan drops the wider search without further
thought. No wider search was run, and none is recommended: both starts of each pair already end in the same pose.

## Notes

- Training order here is native first, as in exp65. The counted exp64 run of this patient trained Fourier first. This can only touch times.
- The first start of `long` and `pose` stopped within a minute, before any training: a helper script named `queue.py` hid Python's own
  module (`failed-attempt/`). The same two packages were started again (rule 5).
- `final/exp64/summary.json` has no table with subject01, which needs exp61's results.
- `exp67_capture_studies.load_study_case` reads the archived starts by default. Anything that derives a start from the corrected summary, such
  as the rotation errors in `make_embc2027_capture_figures.start_errors`, must read this patient's cases with
  `use_roster('docs/plans/2026-12-25-exp71-roster.json')`.
- The networks were not kept.
