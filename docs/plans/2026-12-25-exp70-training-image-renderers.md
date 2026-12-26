# exp70: XVR trained on images drawn by PoU-FVR or NanoDRR

Plan frozen 25 December 2026, before any exp70 run.

## Question

exp68 showed that fine-tuning without the image loss reaches the same success as with it. An update then costs about 0.43 s
on a T4, and 0.35 to 0.38 s of that is XVR's own renderer drawing the training images. Can a faster renderer draw them
without making the network worse, and does it have to be a Fourier renderer?

There is a warning from 3 December (`docs/reviews/2026-12-03-learning-input-results.md`): replacing half of each batch by
PoU-FVR images with 2×2×2 blocks made the prediction on acquired X-rays worse on both development CTs after 100 updates
(18 to 25 mm, 78 to 126 mm). Those femur images had a median NCC of only 0.93 with XVR's.

## Design

- Loss, schedule and samples are exp68's: XVR's pose-only step, 2000 updates at batch 16, seed 20261205, the same foundation
  model, poses, contrasts, augmentation and held-out images. Only the renderer of the training images changes.
- `pose-fourier`: PoU-FVR with 4×4×4 blocks of 64 samples, padding 2, FP32 spectra, exact contrast. This is the named
  standalone configuration (`docs/METHOD_NAMING.md`), chosen because of the warning above and not tuned here. Negative
  ringing is set to zero, because XVR scales every image by its minimum and maximum.
- `pose-nanodrr`: NanoDRR 0.1.7 with its fused Triton kernel, on XVR's own rays and density volume, 500 samples per ray.
  Without this arm a gain could only be credited to replacing XVR's renderer, not to the Fourier method.
- An image is used for training by XVR's rule: more than 10% of its pixels are covered. Covered means above zero for NanoDRR,
  as in XVR, and above 0.3% of the largest value in the batch for PoU-FVR, whose background is not exactly zero. On the test phantom
  this share came closest to XVR's coverage at contrasts 1 to 10. exp68 kept every image of the two femur patients, and all
  but one of the pelvis patient's. The number of updates that keep another share of images than exp68's is reported.
- The images must be XVR's views: a median NCC with XVR's 32 held-out images below 0.98 (NanoDRR) or 0.90 (PoU-FVR; 2×2×2 blocks
  reached 0.93 on a femur) stops the run as a wrong setup. It is not counted as a bad network.
- Held-out images are XVR's in every arm, so held-out errors stay comparable with exp68.
- Patients, fixed now: femur subject04 (no success with any network so far, median start error 131 mm), femur subject02
  (3 of 11) and deepfluoro subject04 (8 of 10). They leave room to get better or worse.
- Registration: exp64's `register`, unchanged. Comparator: exp68's archived pose-only networks, 11 of 30 views below 2 mm.
- Pairing: every digest of `docs/plans/2026-12-22-exp68-reference.json` must match except that of the training images, which must
  differ. Any other difference fails the run.
- Timing control: XVR's own renderer, 32 updates in the same session on femur subject02 (the smoke run). In exp68 the median of
  updates 11 to 32 was within 2% of that of the whole run for every patient, and patients differed by 3%.
- One Tesla T4 on Colab, about 1 h 50 min: 0.5 h training, 1.1 h registration, the rest setup and smoke runs.

## Measures and reading

One training seed and three patients: this decides whether a larger run is worth it. It is not evidence for a paper claim.

For each of the two renderers:

- **faster**: its update time is at most half that of the control. Update time is the median of updates 11 to 2000 plus the
  renderer's setup divided by 2000, median over the three patients. It includes making the density volume, which PoU-FVR does not need;
- **usable** (not clearly worse): at least 8 of the 30 views succeed after XVR's native refinement (at most 3 fewer than the pose-only networks),
  and the median start error on acquired X-rays is at most 1.25 times theirs in both femur subject02 and
  deepfluoro subject04. femur subject04 starts 131 mm off already, so its ratio is reported but does not count.

Reading, fixed now:

1. PoU-FVR is usable and faster, and its update takes at most 0.9 times NanoDRR's, or NanoDRR is not usable: Fourier-drawn
   training images are worth a run on all nine patients. Ask before starting it. (The margin of 0.9 is
   three times the spread between patients in exp68.)
2. NanoDRR is usable and faster and case 1 does not hold: another fast renderer does as well, so nothing here is
   specific to the Fourier renderer, even if PoU-FVR passes both rules too. Do not scale the Fourier arm.
3. Anything else: do not scale either.

Reported as well, without a rule: agreement of the images with XVR's on the 32 held-out poses (NCC of the images and of their
gradients), held-out error, setup time, whole training time, successes per patient, and successes with exp64's Fourier search.
femur subject04 gets its own sentence: did any view succeed, and did the start error change?
