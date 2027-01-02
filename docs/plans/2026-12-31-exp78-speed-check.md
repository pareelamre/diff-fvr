# Exp78, speed check: is the search still faster with PoU-FVR when NanoDRR gets fast settings?

The section "Check" was written on 31 December 2026 before the run, as part of a longer plan. The rest of that plan belongs to a study that is not published yet (experiments 78 to 80). "Result" was added afterwards.

## Check

The paper calls the search 3.1 (full) and 2.0 (short) times faster with the Fourier renderer than with NanoDRR. That NanoDRR used the full CT and 500 samples per ray. In a first timing on 31 December, NanoDRR with the
reduced CT drew the search images 2 to 3 times faster than the Fourier renderer.

- exp75's ten comparison pairs and the four femur pairs of exp66 without subject01, from the stored network starts: `full` and `slim`, each with the Fourier renderer and with fast NanoDRR, on one GPU.
- **The paper keeps a speed advantage only if** the Fourier version is at least 1.25 times faster in the median on both body parts and with both searches. Otherwise the claim, and "PoU-FVR makes it affordable", are
  corrected.
- The rule counts the search time without the setup of the renderers, as the paper does. The ratio with setup and the accuracy of both versions are reported beside it.
- The starts are network predictions (`2026-12-31-exp78-speed-starts.json`), because the claim is about the search after a network.

Fast settings: the CT averaged over blocks of 2 x 2 x 2 voxels, and 64 samples per ray. `slim` is the short search of the package (`search="short"`).

## Result (31 December 2026, one Tesla T4, 56 timed searches)

**The rule is not met: with fast settings, NanoDRR is as fast as PoU-FVR.** Time with NanoDRR divided by the time with PoU-FVR, median (smallest to largest):

| Search | Body part | Pairs | Search only | With setup |
|---|---|---:|---|---:|
| full | pelvis | 10 | 0.94 (0.86 to 0.99) | 0.79 |
| | femur | 4 | 1.03 (1.03 to 1.08) | 0.86 |
| short | pelvis | 10 | 0.92 (0.87 to 1.00) | 0.63 |
| | femur | 4 | 0.99 (0.98 to 1.03) | 0.65 |

- Every search ended below 2 mm with both renderers, with the same median error to 0.004 mm.
- **With the setup of the renderers, fast NanoDRR is the faster one.** PoU-FVR prepares its spectra first. Here this was done anew for every pair, although it is needed only once per CT.
- The published 3.1 and 2.0 times (exp75) hold only against NanoDRR with the full CT and 500 samples per ray. The correction is listed in [docs/evidence](../evidence/README.md).
- Against DiffDRR, PoU-FVR stays faster at fast settings too: [exp82](2027-01-02-exp82-diffdrr-speed.md).

Numbers and every run: `docs/evidence/2026-12-31-exp78-speed-check.json`. Program: `experiments/exp78_speed_check.py`.
