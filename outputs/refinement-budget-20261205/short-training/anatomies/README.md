# exp73, check across anatomies: 100 training updates on femur, pelvis and vessels

Plan with its rule, frozen before the run: `docs/plans/2026-12-26-exp73-across-anatomies.md`. Run on 26 December 2026 on one Colab Tesla T4 from
commit f136b1f, 84 minutes in all. One training run per patient, on patients that earlier experiments already used.

## Result

**Rule A failed, so step 2 is not run and exp72's idea 1 ends.** One planned vessel patient is missing (see below).

| Pairs below 2 mm, 35-degree grid | Fixed starts, no network | Public network | 100 updates |
| --- | ---: | ---: | ---: |
| Femur subjects 02, 03, 05 (step 1, exp72) | 29/30 | 0/30 | 29/30 |
| **Femur subject01** | 3/10 (step 1) | 0/10 (step 1) | **5/10** |
| Pelvis subjects 02 to 06 (step 1, exp72) | 35/52 | 50/52 | 52/52 |
| **Vessels, nine of ten patients** | **9/9** | not searched | **9/9** |

| Rule | Needed | Found | Verdict |
| --- | ---: | ---: | --- |
| A, femur subject01 | 7 of 10 | 5 | **failed** |
| B, vessels | 9 of 10 | 9, one patient missing | met, whatever the missing patient would give |
| C, trained minus fixed starts on vessels | 3 | 0, one patient missing | failed, whatever the missing patient would give |

- B allows no claim for all three anatomies: A failed, and the recipe could not start on one vessel patient.
- C: vessels do not need the training. Three fixed starts and the image loss solve the same nine pairs. That takes three searches of about 95 s
  instead of one search and 11 s of training.

## The missing vessel patient

Subject05 stopped before its training, as the plan prescribes: at 16 random poses the Fourier training images agree with XVR's at a median
correlation of 0.886, and the limit is 0.9. The other nine vessel patients have 0.922 to 0.970, femur subject01 0.975. The limit was not changed and
the patient was not repeated. The plan also says that a missing pair stops the analysis, and the planned command does refuse:

    python -m experiments.exp73_anatomy_check aggregate --results colab/across-results.zip --out OUT.json

`final/summary-without-vessel-patient05.json` comes from the same code and the same checks with this patient taken off the list, **a departure from
the plan made after the run**. Its verdicts hold for either outcome of the missing patient, because B already has nine pairs and one patient could
add at most one to C's difference of zero:

    import experiments.exp73_anatomy_check as e
    e.PATIENTS = tuple(p for p in e.PATIENTS if p != ('ljubljana', 'subject05'))
    e.main(['aggregate', '--results', 'colab/across-results.zip', '--out', 'final/summary-without-vessel-patient05.json'])

## Femur subject01, checked after the rule

| Pair | Trained start (mm) | After its search | Best fixed start after the search |
| --- | ---: | ---: | ---: |
| 04-19 | 91 | 2.48 | 22.90 |
| 08-19 | 77 | **0.65** | **1.39** |
| 09-19 | 68 | **0.64** | **0.66** |
| 11-19 | 52 | **0.71** | 2.68 |
| 12-19 | 86 | **0.83** | 5.51 |
| 15-04 | 135 | **0.75** | 35.59 |
| 16-04 | 140 | 17.81 | **0.61** |
| 17-04 | 124 | 6.33 | 7.11 |
| 18-04 | 89 | 10.85 | 4.35 |
| 19-04 | 90 | 5.23 | 2.49 |

- Searching from the trained and the fixed starts and keeping the lowest image loss would give 6 of 10, still below 7.
- Rotation is not the problem: every trained start is within 7 degrees per axis. All ten starts put the X-ray source 46 to 137 mm too far from the CT's center.
  The network predicts about 790 mm, close to the middle of its training range (650 to 950 mm); the true distance is 680 to 750 mm, the shortest
  of the five femur patients.
- This is not the whole explanation. On subjects 03 and 05, starts with a median distance error of 84 and 87 mm were solved in 9 of 10 and 8 of 9 pairs (exp72, 50 and 200 updates).
- In 16-04 the fixed start reached a lower image loss (0.166) than the trained one (0.421), so there the search missed the better pose; the image measure was not misleading.

## Notes

- The first trial stopped because a helper accepted square X-rays only (`colab/stopped-first-trial.zip`); the plan's last sections explain it. No
  vessel search had run by then. Nothing was tuned after results were seen.
- The fixed vessel start at 97.5 degrees solved no pair; the X-rays lie 97 to 119 degrees away from it. The other two solved all nine.
- XVR's reading of the vessel alignment file was kept, as the plan notes.
- The vessel trainings also differ from XVR's own script: pose loss only and 100 updates.
