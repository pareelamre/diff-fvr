# exp72: three small tests of Fourier rendering with a learned initializer

Plan, written before the runs: `docs/plans/2026-12-26-exp72-learning-ideas.md`. Run on 26 December 2026 on one Colab Tesla T4 (the plan
names Kaggle, whose two GPU slots were taken), one job after the other. One training run per setting, on patients earlier experiments
already used: a passed rule means "worth a full experiment", not a result for the paper.

`colab/` holds the two results archives, `final/summary.json` the readings of the rules:

    python -m experiments.exp72_learning_ideas aggregate --starts colab/starts-results.zip --weights colab/weights-results.zip \
        --camera-root <DATA_ROOT> --out final/summary.json

| Idea | Rule | Result |
| --- | --- | --- |
| 1. Train briefly, let the search do the rest | at least 79 of 82 pairs with at most 200 updates | **passed**, 80/82 with 50 updates |
| 2. Let the search teach the network | error at most 0.75 times the control's, better in 6 of 9 patients | **passed**, 13.3 against 27.5 mm (0.48), 8 of 9 |
| 3. Learned frequency weights in the coarse search | five more starts than both controls | **failed**, 70/88 against 72 and 74 |

## Idea 1

Pairs below 2 mm after the two-view search from the network's prediction, without femur subject04 (apart, as planned):

| Updates | Pelvis | Femur | Both | Median start error (mm) | Femur subject04 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 50/52 | 0/30 | 50/82 | 48.9 | 0/9 |
| 50 | 52/52 | 28/30 | 80/82 | 39.4 | 2/9 |
| 100 | 52/52 | 29/30 | 81/82 | 32.2 | 1/9 |
| 200 | 52/52 | 29/30 | 81/82 | 27.3 | 2/9 |
| 500 | 52/52 | 29/30 | 81/82 | 31.9 | 2/9 |
| 2000 (exp67, exp71) | 52/52 | 30/30 | 82/82 | | |

- 0 updates is XVR's public network, already pretrained on other CT scans; it is not an untrained one. On the pelvis it is enough for
  the search, so only the femur tests patient-specific training.
- 50 updates took about 6 s, 100 about 12 s, 500 about 61 s, without loading and first-use compilation.

## Idea 2

Median error of the network's own prediction on the 59 X-rays it was not taught with (mm): 33.2 before, 32.6 with a fixed correction, 27.5
after the control's 200 updates, 23.8 with a fixed correction on top, 13.3 after the same updates with the labelled X-rays.

- 50 of 59 X-rays improved. Pelvis subject06 got worse (13.0 to 30.4 mm; three test X-rays).
- The labels were 0.4 to 1.9 mm off, those of femur subject04 1.9 to 2.3 mm.
- Checked after the rule: using the pose of the first registered X-ray for all others gives 74 mm, the best registered one 36 mm. The gain
  also holds 5 to 15 degrees (38.1 to 14.6 mm) and more than 15 degrees (24.3 to 8.9 mm, five X-rays) away from the nearest taught X-ray.
- Not shown: more solved cases. The two-view search already solves 81 of 82 pairs from the untaught starts. A benefit would have to show with
  one X-ray, a narrower search or no search.

## Idea 3

Starts below 2 mm (`far-45` and `far-60`, 88 starts). The archived run is exp67's unchanged search with its 15-degree grid:

| Arm | Pelvis 45 | Pelvis 60 | Femur 45 | Femur 60 | All | Time per start (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Archived, 15 degrees | 24/24 | 18/24 | 13/20 | 6/20 | 61/88 | 7.5 |
| `plain`, 35 degrees | 24/24 | 20/24 | 16/20 | 12/20 | 72/88 | 12.0 |
| `flat`, 35 degrees | 24/24 | 21/24 | 18/20 | 11/20 | 74/88 | 12.8 |
| `learned`, 35 degrees | 24/24 | 21/24 | 16/20 | 9/20 | 70/88 | 12.9 |

- `learned` gained 3 and lost 5 starts against `plain`, gained 4 and lost 8 against `flat`.
- The wider grid alone gained 13 and lost 2 starts against the archived run. This is a search setting, not a learning result, and the plan
  set no rule for it. The archived run was made on another day.
- Times are medians of the three search stages.

## Notes

- The first launch stopped within a minute, before any GPU work: the package lacked exp67's summary, which two tests read. It was added
  (commit b6f891f) and the package started again. No case was repeated and nothing was tuned after results were seen.
- The networks were not kept.
