# Checks of the registration tool and of XVR's training time

29 December 2026, one Colab Tesla T4, PyTorch 2.14.1, tool from commit 9d25650 (where the example was still called `train_xvr_faster.py`).

## The tool reproduces the experiments

`final_check.py`, limits written down before the run, all met (`result-final.json`):

| Check | Limit | Found |
| --- | --- | --- |
| Four real pairs (two pelves, two femurs): distance to the archived result | 0.2 mm, same candidate counts | 0.128, 0.001, 0.018 and 0.023 mm, same counts |
| Simulated X-rays of five pelves: distance to the true pose | 0.2 mm | 0.03 to 0.18 mm |

The archived pelvis results contain a half-voxel shift of the CT from the experiments' alignment step. The tool leaves that step out, so the archived pose was
moved by the known shift before comparing. Without that, pelvis results differ from the archive by up to 0.7 mm.

## XVR's training time depends on a PyTorch setting

The check also timed XVR's trainer. Its own renderer needed 0.133 s per update (batch of 16, pose term only), but our records say 0.43 s. The records come from
runs in PyTorch's reproducibility mode (`torch.use_deterministic_algorithms(True, warn_only=True)`), which was chosen so that repeated runs could be compared.
XVR's renderer adds up its samples with `scatter_add_`, and PyTorch replaces that by a much slower version in this mode. PoU-FVR and NanoDRR do not use it.

`mode_check.py` switches only the mode, in the order off, on, off, on: one trainer, DeepFluoro02, batch 16, median of 20 updates (`result-mode.json`).

| Median per update (ms), first / second run | Mode off | Mode on | Records (mode on) |
| --- | ---: | ---: | ---: |
| Image loss, XVR's own renderer | 313 / 324 | 941 / 952 | 1006 |
| Image loss, predicted poses drawn by PoU-FVR | 192 / 210 | 512 / 514 | 540 |
| Pose term only, XVR's own renderer | 120 / 121 | 437 / 436 | 431 |
| One render of the predicted poses, XVR | 43 / 45 | 342 / 349 | 378 |
| One render of the predicted poses, PoU-FVR | 6.6 / 6.6 | 7.1 / 7.1 | 7.2 |

- **Replacing the predicted render makes an update 1.5 to 1.6 times faster in normal use**, against 1.8 to 1.9 in the records. That one render is 6 to 7 times faster, not about 50.
- With the pose term alone, XVR's own renderer is about as fast as PoU-FVR at batch 16 (0.133 against 0.120 s). At XVR's default batch of 116, PoU-FVR needs 0.45 s and 8.5 GB,
  while XVR's renderer runs out of the T4's memory.
- **Not affected:** which poses were found, all success counts, and the registration times, which were not measured in this mode.
- One CT and few updates: enough to show the cause, not to replace the nine-specimen times.
