# exp73, step 1: can the wide Fourier-first search do without patient training?

Plan with its stop rule, frozen before the run and corrected once: `docs/plans/2026-12-26-exp73-short-training.md`. Run on 26 December 2026 on one
Colab Tesla T4 from commit 42443c4: 126 pairs in 11 patients, 106 minutes in all. Every task ended without an error and no start failed.

    python -m experiments.exp73_short_training aggregate --results colab/untrained-results.zip --out final/summary.json

## Result

**The stop rule does not apply.** Without patient training at most 32 of the 40 femur pairs are solved; 36 would have ended the experiment.

| Pairs below 2 mm | Limit | No network (`standard`) | Public network (`public`) |
| --- | ---: | ---: | ---: |
| Femur without subject04 | 36 of 40 | 32/40 | 0/40 |
| Pelvis | 74 of 77 | 54/77 | not run |
| Femur subject04 (apart, as planned) | none | 2/9 | 0/9 |

- `standard` uses the start with the lowest image loss. Choosing with the reference pose would not have solved a single pair more.
- The reference lies outside the search grid of every fixed start in 0 femur and 3 pelvis pairs.
- Median search time per start: 13.0 s.

| Femur | Subject01 | Subject02 | Subject03 | Subject05 |
| --- | ---: | ---: | ---: | ---: |
| No network | 3/10 | 11/11 | 9/10 | 9/9 |

| Pelvis | Subject01 | Subject02 | Subject03 | Subject04 | Subject05 | Subject06 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| No network | 19/25 | 15/21 | 0/5 | 8/10 | 9/11 | 3/5 |

## What this does to exp72's idea 1

Checked after the rule, on the pairs that both experiments share:

| Shared pairs | No network | Public network | 100 updates (exp72) |
| --- | ---: | ---: | ---: |
| Femur subjects 02, 03 and 05 | 29/30 | 0/30 | 29/30 |
| Pelvis subjects 02 to 06 | 35/52 | 50/52 | 52/52 |

- **On these three femur patients 100 updates of patient training solve no more pairs than three fixed starts.** exp72 compared only with the public network, which
  made the training look necessary.
- The femur result is below the limit because of one patient. Seven of the eight unsolved pairs belong to subject01; five of the seven end at 2.5 to 7.1 mm.
  No trained network has been tried on this patient with the wide search.
- The failures go mainly with the distance of the starts. Femur, by the error of the closest of the three starts: 28/29 solved below 75 mm, 3/5 from
  75 to 100 mm, 1/6 beyond. For subject01 this error is 59 to 111 mm. More fixed starts at other positions could therefore help too; that
  was not tried.
- The pelvis had one fixed start. As the plan says, its lower count does not show that the pelvis needs a network.

Consequence for step 2: its third condition asks for at least 5 femur pairs more than `standard`, so a mean of at least 37 of 40. The other three
patients can add at most one pair to their 29, so the mean on subject01 alone would have to reach 7 of 10, and a pass would rest mostly on that patient.

**Outcome, later on 26 December:** 100 updates solved 5 of 10 pairs of subject01, so step 2 is not run (`anatomies/README.md`).

## Notes

- The first launch was stopped after two pairs because the fixed starts were misplaced by about 330 mm; neither pair was solved. The plan's last
  section explains it, and `colab/stopped-first-launch.zip` holds its output. The run was repeated from the beginning, and nothing was tuned
  after results were seen.
- The public network's starts are identical to exp72's in all 39 shared cases.
- All patients were used in earlier experiments of this project.
