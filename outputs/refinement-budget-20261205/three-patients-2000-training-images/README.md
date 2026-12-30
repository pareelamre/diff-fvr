# exp70: XVR trained on images drawn by PoU-FVR or NanoDRR

Three patients, one training seed, pose loss only, 2000 updates, one Tesla T4 on Colab, 25 December 2026 (1 h 48 min).
Plan, frozen before the run: `docs/plans/2026-12-25-exp70-training-image-renderers.md`. `final/report.md` is the planned
comparison; `colab/` holds the archive it is computed from (`experiments/exp70_training_images.py aggregate`).

**Reading fixed in the plan: case 2.** Both fast renderers cut an update from 0.43 s to about 0.13 s without losing
successes (13 of 30 each, 11 of 30 with XVR's own images). PoU-FVR takes 0.95 times NanoDRR's update time, not the 0.9 that
the plan asked for. So the gain comes from replacing XVR's renderer, not from the Fourier method, and the Fourier arm is not scaled up.

**Correction, 25 December 2026:** femur subject04's X-rays are stored linearized, and exp64's registration code linearized
them again, so its networks saw blank or nearly blank images (`docs/plans/2026-12-25-exp71-femur04-repeat.md`). Its rows below
and in `final/` say nothing about the networks. The reading rests on update times and stays; without this patient the
successes are 13 of 21 each against 11 of 21.

**Correction, 29 December 2026:** the 0.43 s of XVR's own renderer holds only in PyTorch's reproducibility mode, which all training here used. Without it the same
update takes 0.12 s, no longer than with either fast renderer (`outputs/registration-tool-20261229/README.md`). So the reading above, that both cut the update to about
a third, does not hold for normal use. The registration counts are not affected.

femur subject04: no view succeeded with any training images, and the median start error stayed above 110 mm
(131 mm with XVR's images, 117 PoU-FVR, 136 NanoDRR).

## Seen after the run (descriptive, not part of the fixed reading)

- 13 against 11 is not an improvement. Both new networks gain the same two views of femur subject02: one ended at 2.05 mm
  with XVR's images and at 1.85 and 1.79 mm now. In exp68 the three networks for that patient already ranged from 3 to 5
  successes, and NanoDRR's images are almost identical to XVR's (median NCC above 0.999 on every patient).
- Drawing the images takes PoU-FVR 0.054 to 0.057 s per batch and NanoDRR 0.032 to 0.061 s, depending on the CT. PoU-FVR is not the faster
  renderer here. On the two femurs its update is 5 to 11% shorter, partly because it does not need the density volume (about
  0.008 s); on the pelvis NanoDRR's update is 13% shorter.
- PoU-FVR's images differ visibly in fine detail (gradient NCC 0.55 to 0.75 against 0.99 for NanoDRR), and its networks do worse on XVR's
  held-out images in all three patients (14.2, 11.1 and 20.5 mm against 9.1, 8.9 and 12.1). Registration of
  the acquired X-rays did not suffer.
