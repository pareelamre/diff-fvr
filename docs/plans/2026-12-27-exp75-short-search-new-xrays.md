# exp75: does the shorter Fourier search hold on new pelvis X-rays?

Written on 27 December 2026, before any of its code or runs. The commit that adds its code and its list of pairs freezes it. It tests the second result of exp74
(`outputs/refinement-budget-20261205/short-search/README.md`), which came from X-rays that had been used many times.

## Question and claim

exp74's `slim` search screens 8 candidates instead of 64 and refines 2 instead of 8. From networks that the search had not taught it solved the same 52 of 54 pairs
as the `full` search, in 3.6 instead of 10.1 s. Does that hold on X-rays that no experiment of this project has registered or predicted?

If it passes, the paper may say: from the prediction of a network trained for the patient, a Fourier search of about 4 s registers two pelvis X-rays as
reliably as one of about 10 s (at most 5% of pairs lost), tested on 143 pairs of new X-rays.

`full` runs on the same pairs. Whatever happens to `slim`, its count is the first check of the paper's method (network, then Fourier search) on X-rays that had
no part in its development.

**This is a shorter search, not a new way of learning.**

## What it may cost the paper's main claim

`slim` shortens the screening of candidates, and that is where the Fourier renderer saves the most time. From exp66's six pelvis pairs (medians, second to
fourth start of each process); the last column is an estimate that divides the screening by eight and takes exp74's refinement:

| Step | Fourier, `full` (s) | NanoDRR, `full` (s) | NanoDRR, `slim`, estimated (s) |
| --- | ---: | ---: | ---: |
| Candidate search | 0.9 | 2.4 | 2.4 |
| Screening | 3.1 | 21.9 | 2.7 |
| Refinement (NanoDRR in both) | 3.3 | 3.1 | 1.7 |
| **Together** | **7.2** | **27.4** | **6.9** |

exp74 measured 3.5 s for `slim` with the Fourier renderer on the pelvis. The renderer's advantage would thus fall from about 3.8 times to about 2 times, and
NanoDRR with the short search could be as fast as the Fourier renderer with the full one. A reviewer can find this out, so it is measured here, and
**the paper may not give the time of `slim` without it.**

## X-rays and pairs

Of the 366 pelvis X-rays, 229 are new: 73, 70, 13, 29, 34 and 10 in subjects 01 to 06. Left out are the four flagged by XVR's authors, every X-ray named in
a plan, result, log or results archive of any checkout of this project (file lists and camera data aside), and every one whose image an early experiment had downloaded. Counted again for this
plan, now including the files inside the archives and the other checkouts: still 229. (Two early scripts, exp31 and exp32, read all 366 to choose pairs by
viewing direction, but registered only pairs that are left out here.)

- **Main group, 143 pairs, both X-rays new:** up to 35 X-rays per patient, evenly spaced in the sequence: 35, 35, 29, 34 and 10 in subjects 01, 02, 04, 05, 06.
  Each is the first X-ray of one pair. The second comes from the same chosen ones: in the order of the sequence, the one whose viewing direction is nearest to two
  thirds of the largest separation among them, as in exp67, but none is used as second X-ray more than four times. Without that limit one X-ray would serve 15 pairs.
  The two directions differ by 14.8 to 38.4 degrees, median 26.1; in the older pelvis pairs without subject03 it was 27 to 42.
- **Subject03, 5 pairs, reported apart:** its 13 new X-rays differ by at most 1.4 degrees, so no two of them make a pair. Five evenly spaced ones get the second
  X-ray that exp67's rule gives them. It has been used before and is only about 10 degrees away.
- 73 new X-rays of subjects 01 and 02 stay untouched for a later question.

Only file names and camera data decide. The list is `docs/plans/2026-12-27-exp75-pairs.json`, with the 229 new X-rays, and is committed with the code, before the run.

## Runs

- **Networks:** exp72's recipe, 500 updates with Fourier-rendered images and the pose loss only (about a minute per patient), one training per patient, seed 20261227. Nothing of
  the new X-rays is used for training.
- **Starts, both in every process:**
  - `trained`: that network. **The main comparison.**
  - `public`: XVR's public network without any training on the patient. Its starts tend to lie further off; `full` solved 50 of 52 older pelvis pairs from it.
- **Searches:** `full` and `slim`, exactly as in exp74, each in its own process. Which search and which start comes first alternates, so that all four
  combinations occur equally often; both searches of a pair have the same order of starts.
- **NanoDRR for comparison:** the same two searches with NanoDRR in place of the Fourier renderer for candidate search and screening (exp66's control), on 10
  pairs: the first and the middle one of each patient of the main group, on the same GPU.

**Small run before the full one:** the network of subject03 and its first pair with all four searches, unshortened. It shows nothing of the main group.

A start whose search raises an error counts as unsolved. If a whole process stops with an error, all searches of that pair run once more and
only the second attempt counts; starts of a process that stops again count as unsolved. Both cases are reported. Times are those of the second start of each process, without loading the CT and without compilation, as in exp74; the times of `trained` thus come
from the half of the pairs in which it runs second, those of `public` from the other half, and always from pairs that both searches completed. The
time of the whole process is reported next to them: with about 15 s of loading, `slim` shortens a single cold registration only from about 25 to 19 s. Its gain
counts when the CT is already loaded, as during an operation.

## Rule

A pair is **lost** if `full` solves it (ends below 2 mm) and `slim` either does not solve it or ends more than 0.5 mm further from the reference. A pair that
`full` does not solve cannot be lost. Pairs that only `slim` solves are reported and do not make up for lost ones.

The short search **passes** if all three hold for `trained` in the main group:

1. At most 2 pairs are lost.
2. `full` solves at least 124 of the 143 pairs. With fewer, 2 lost pairs would no longer show that less than 5% are lost (exact one-sided 95% limit).
3. The median time of `slim` is at most half that of `full`.

| True share of lost pairs | 0.5% | 1% | 2% | 5% |
| --- | ---: | ---: | ---: | ---: |
| Chance to meet condition 1 | 96% | 83% | 45% | 2% |

- The same rule is applied to `public`, as a separate result. If it passes as well, the paper may say that the pelvis needs no training on the patient for this.
- If the rule fails, the paper keeps the full search. No other size is tried on these X-rays.
- Also reported: lost pairs and solved pairs per patient, by start error and by angle between the X-rays; every pair on which the searches differ by more than 0.5 mm; the
  number of lost pairs when patients are resampled.

## Known before the run

- On exp74's 36 pelvis pairs and two networks, `slim` lost none by this rule and ended at most 0.03 mm further off. **A pass is therefore likely**; the test shows whether it
  holds on new X-rays and at smaller angles.
- On the femur `slim` lost one pair by this rule (subject02 08-17, 1.65 instead of 0.34 mm). So the 0.5 mm limit can fail.

## What this cannot show

- **Femur and vessels.** No unused X-rays exist. For the femur there are only exp74's 18 reused pairs, for vessels nothing. The paper must name the pelvis.
- **New patients.** The X-rays are new, but all six patients have been used in earlier experiments, subject01 already during development.
- **143 independent cases.** Pairs of one patient share second X-rays and a network, so the true limit is wider than 5%. Five patients are too few to measure how much.
- **Training chance.** One network per patient. The searches are compared from the same start, so this matters less for them than for the counts themselves.

## Cost

From measured Tesla T4 times (exp66, exp72, exp74):

| Part | Hours |
| --- | ---: |
| Preparation and a small complete run | 0.2 |
| Six networks and their predictions | 0.2 |
| `full` and `slim`, 148 pairs, about 61 s per pair | 2.5 |
| NanoDRR, 10 pairs | 0.3 |
| **Together** | **3.2** |

One private Colab T4, one job at a time, because times are reported. The X-rays (about 0.7 GB) and the six CTs are loaded onto that machine, none onto the laptop. No tuning after results are
seen. No pair is repeated because of its result. If the session ends early, the missing pairs run in a second session, each with all its searches.
