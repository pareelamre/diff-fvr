# exp77: XVR training times without PyTorch's reproducibility mode

Written on 30 December 2026, before the run.

## Why

The training runs behind the paper (exp64, exp65, exp68) used PyTorch's reproducibility mode (`use_deterministic_algorithms(True, warn_only=True)`), so that repeated
runs could be compared. XVR's renderer adds up its samples with `scatter_add_`, and PyTorch replaces that operation by a much slower version in this mode. A check on
DeepFluoro02 on 29 December showed it: one render took 44 ms without the mode and 345 ms with it. PoU-FVR does not use the operation. So the paper's training times and
speed-ups describe a setting that nobody would choose for normal training, and the paper does not name it.

Known before this run, from that check (one CT, 20 updates): an update took 313 to 324 ms with XVR's renderer and 192 to 210 ms with PoU-FVR, about 1.5 to 1.6 times
faster instead of 1.8. The new numbers are therefore expected to be lower than the paper's.

## Run

- The worker of exp50, as in exp64, exp65 and exp68, on the nine specimens. The mode is off. Nothing else in an update changes.
- Three arms per specimen, each in a fresh process with empty compilation caches: `cached` (XVR's renderer for all images), `fourier2` (PoU-FVR for the predicted
  poses) and `pose` (pose term only). The order rotates from specimen to specimen.
- 110 updates on the schedule of the 2000-update runs. The first 10 are left out, as in the paper. In exp68 the median of updates 11 to 32 was within 2% of that of the
  whole run for every specimen.
- One Tesla T4 on Colab. First a trial of 32 updates on one specimen; it does not count. No registration.

## Numbers

- **Parts of an update** (target, network, prediction, rest) and the whole update: median over updates 11 to 110, then over the specimens, as in the paper.
- **Training time** for N = 500 and 2000 updates: measured set-up time + N x median update time + the archived run's time between the updates. That last part, 5 to 30 s per
  run, is our own logging and held-out checks. It is about the same for both renderers and was in the published times, so leaving it out would raise the speed-up.
- **Speed-up**: training time with XVR's renderer divided by that with PoU-FVR, per specimen; median and range.
- **Speed-up with registration**: the same with the archived set-up, prediction and registration times of exp64 and exp65 added. Registration never ran in the mode.
- The same code applied to the archived runs must give the paper's published numbers. The formula for the training time must reproduce the archived speed-up of
  every specimen within 2%. (Tried on the archives before the run: within 0.8% for every specimen, and up to 2.01% without the time between the updates.)

## Fixed now

- All nine specimens and all three arms count. A run is repeated only if it fails for a technical reason, never for its times.
- The run is refused if the mode was on, if the two image-loss arms of a specimen saw different poses or contrasts, or if the arms ran on different GPUs.
- The new times replace the old ones in the paper's text, table and figure whichever way they come out. The paper says that the networks were trained in the
  reproducibility mode and timed without it. The success counts, errors and registration times stay: they do not depend on this run.
- If PoU-FVR's median speed-up at 2000 updates is below 1.2, "faster fine-tuning" is no longer listed among the paper's contributions.
- The paper is changed only after Pareel has seen the numbers.
