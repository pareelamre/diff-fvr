# exp65: 2000-update initializers on the nine exp64 patients

Plan frozen 15 December 2026, before any exp65 run.

## Question

exp64 found that XVR initializers trained with PoU-FVR matched natively trained ones after XVR's native refinement
(pooled 53/91 versus 51/91; patient-bootstrap interval +0.0 to +7.1 points) at 1.77x lower training time. Does that hold
when both initializers train four times longer?

Why ask: exp64 trained 500 updates at batch 16 (8,000 samples), below XVR's published femur fine-tune (500 updates at
batch 116, 58,000 samples). Single-view femur success was low for both initializers (4/39 and 6/39). The pre-specified
pose-gradient gate rejected the PoU-FVR configuration (median rotation cosines 0.44-0.76), which motivates checking a
longer budget. The comparison is between the two whole training recipes: exp65 can show whether they still meet exp64's
matching criterion at 2000 updates, not which part of a difference the gradient mismatch causes.

## Design

- Patients, views, roster, masks, warps, foundation model, XVR revision, registration protocol and both registration
  arms are exp64's, unchanged (`docs/plans/2026-12-07-exp64-nine-patient-extension.md`,
  `docs/plans/2026-12-07-exp64-roster.json`).
- The only change: each initializer trains 2000 updates at batch 16 (32,000 samples), with XVR's warmup-cosine schedule
  spanning the 2000 updates (`n_total_itrs` 2000, 10 warmup updates). XVR's schedule raises the learning rate again once
  the step passes `n_total_itrs`, so keeping 500 would not be a longer run of the same recipe. Training order is
  counterbalanced as in exp64; compilation caches are cold.
- Code: `experiments/exp64_nine_patients.py` with `train --steps 2000`, `register --steps 2000` and
  `aggregate --steps 2000`; the training worker's budget table `BUDGETS[2000] = ('long', 2000)` in
  `experiments/exp50_fourier_training_speed.py`. The 500-update path is unchanged: re-aggregating exp64's results with
  this code reproduces its recorded summary.
- Execution: exp64's two kernels, built by `experiments/remote_exp64.py`. Kernel a (DeepFluoro subject02-06 and femur
  subject05) and kernel b (femur subject02-04) each run on one Tesla T4, a 32-update smoke run first. Both initializers
  of a patient train and register on the same GPU. A patient starts only if 6000 s of the 12 h session remain (exp64's
  slowest patient scaled to 2000 updates: about 4830 s); a patient that does not fit is recorded as not run.

## Endpoints and decisions

- Primary: exp64's rules, unchanged. Pooled native-versus-Fourier difference in views below 2 mm after XVR's native
  refinement; matched if the lower bound of the patient-bootstrap 95% interval (10,000 resamples, seed 64) exceeds
  -10 percentage points. Femur refinement gain: exp64's sign-test rule.
- Secondary, descriptive only: training and pipeline time ratios; for each initializer, views below 2 mm at 2000 versus
  500 updates (exp64), paired by view. No new decision rule.

## Deviations and reporting

A rerun, exclusion or change of plan is recorded with its cause in the run's status file; no result is discarded. If the
paper reports exp65, it is reported as a second training budget on the same cohort, not pooled with exp64.
