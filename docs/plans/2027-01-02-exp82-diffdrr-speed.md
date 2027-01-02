# Exp82: how much faster is PoU-FVR than DiffDRR?

Written on 2 January 2027, before any run of this program.

## Why

The paper calls the search 3.1 (full) and 2.0 (short) times faster with PoU-FVR than with NanoDRR. That NanoDRR drew from the full CT with 500 samples per ray. With the CT reduced twice and 64 samples,
NanoDRR was as fast as PoU-FVR ([exp78's speed check](2026-12-31-exp78-speed-check.md), 14 pairs, ratio 0.92 to 1.03) at the same accuracy. The claim has to be corrected.

NanoDRR is a compiled, specialized version of DiffDRR. Most work in this field, XVR included, draws with DiffDRR or the same sampling in PyTorch. So the paper should also say how PoU-FVR compares with DiffDRR,
at DiffDRR's usual settings and at the same fast settings that made NanoDRR catch up.

## What is measured

One Tesla T4, one job at a time, median times, the first compiling run left out.

1. **Drawing** (`draw`): 64 poses around one pose (within 15 degrees and 20 mm), at 128 pixels without and at 256 pixels with the gradient, and 16 poses at 128 pixels with the gradient (the size of a training batch).
   CTs: pelvis subject03, femur subject03, vessels subject01 (vessels at their own image size, 64 poses with the gradient).
   Renderers: PoU-FVR; DiffDRR with 500 samples per ray (trilinear; the setting of XVR and of our vessel study) and with 100 samples on the full CT; DiffDRR with 64 samples on the CT reduced twice; NanoDRR at 500 samples and at 64 samples on the
   reduced CT. The agreement of the edges with the 500-sample drawing is reported beside the time.
2. **Complete search** (`search`): the package's full and short search from stored network predictions. The renderer changes in the grid and the screening; the last refinement is NanoDRR's in every version, as in the paper.
   - PoU-FVR and DiffDRR with fast settings: the first pair of every patient in exp78's list (5 pelvis, 4 femur).
   - DiffDRR at 500 samples: the first pair of two pelvis and two femur patients (subject02 and subject05), because one full search takes several minutes.

DiffDRR gets the largest batches that fit in memory. Its candidates are independent, so the batch changes the time but not the result.

## Rule

- PoU-FVR is called faster than DiffDRR **without a condition** only if the median ratio against the **fast** settings is at least 1.25 on both body parts and with both searches, and the fast version solves every pair that PoU-FVR solves. This is the limit of exp78's check.
- Otherwise the paper names the setting next to every ratio.
- Whatever comes out, the paper names NanoDRR's settings, gives the fair ratio of 0.92 to 1.03 and drops "PoU-FVR makes it affordable".
- The vessel pipeline's 7.0 times is against DiffDRR at 500 samples. If a faster setting draws the vessels at least as fast as PoU-FVR with edges that agree to 0.95, the paper must not call this speed-up a property of the projector.
- The training speed-up (1.52 and 1.62 times) is against XVR's own renderer at its default of 500 samples. If DiffDRR with 100 samples is as fast as PoU-FVR at the training batch's size, the paper says that a native renderer with fewer samples was not tested.

No success rate changes through this experiment, and it cannot show that one search is more accurate than another.

## Result (2 January 2027, one Tesla T4, 44 searches)

The run used the program with checksum `83d6052f…`. Afterwards only `judge` changed: it refuses numbers that are not finite and also reports the ratio of the first runs, because PoU-FVR was timed three times per pair and DiffDRR once. The search functions were then moved unchanged into `experiments/exp78_search.py`. Numbers: `docs/evidence/2027-01-02-exp82-diffdrr-speed.json`.

**The rule is met: PoU-FVR is faster than DiffDRR without a condition.** DiffDRR's time over PoU-FVR's, median (smallest to largest):

| DiffDRR | search | pelvis | femur | all |
|---|---|---|---|---|
| half-resolution CT, 64 samples | full | 5.8 | 5.4 | 5.7 (4.9 to 6.2), 9 pairs |
| | short | 3.1 | 2.8 | 2.9 (2.5 to 3.2), 9 pairs |
| 500 samples | full | 40.7 | 42.8 | 41.2 (40.0 to 44.7), 4 pairs |
| | short | 17.8 | 19.2 | 18.6 (16.9 to 19.9), 4 pairs |

- Every search ended below 2 mm with every renderer, and the errors differ by at most 0.03 mm. The renderer changes the time, not the result.
- These times leave out the setup of the renderers. With setup, which was done anew for every pair, the median ratios are 4.6 (full) and 1.8 (short, 1.2 to 2.2) at fast settings, and 34 and 11 at 500 samples.
- Ratios of the first runs: 5.9, 5.4, 3.1 and 2.6 at fast settings. The rule holds with them too.
- Drawing: at fast settings DiffDRR took 3.6 to 14.4 times as long as PoU-FVR on bone and 2.0 times on vessels (26 times at 500 samples). At the size of a training batch, DiffDRR with 100 samples took 11 to 12 times as long. So neither caveat of the rule, on vessels or on training, applies to DiffDRR.
- NanoDRR at fast settings drew as fast as PoU-FVR or faster, also at the size of a training batch (7.4 against 9.3 ms on pelvis, 8.0 against 12.1 ms on femur). The paper therefore names "no training with NanoDRR" as a limit, which this plan did not ask for.
- Not measured: the vessel searches at fast settings, and training with DiffDRR or NanoDRR at fast settings.
