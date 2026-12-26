# exp68: XVR fine-tuning without the image loss on the nine exp64 patients

Plan frozen 22 December 2026, before any exp68 run. An AI review of the draft (`aud_c5Vtd3m5N6`) came first; its accepted points
are included.

## Question

exp65 found that XVR networks fine-tuned with PoU-FVR and with XVR's native renderer reached the same success after XVR's
native refinement (53 and 54 of 91 views below 2 mm at 2000 updates). PoU-FVR renders only the predicted pose, so it
affects training only through the image term of the loss. The pose term does not use it and made up a large share of the
loss (median 56% over exp65's updates, 49% to 59% per run). Neither exp64 nor exp65 trained without the image term. The two
arms could therefore match because the approximate image gradient is good enough, or because the image gradient hardly
matters. exp68 trains the missing arm.

## Design

- One new arm, `pose`: XVR's own pose-only mode (`geodesic_only=True` in the pinned trainer). The per-sample loss is
  `0.01 d(pose, prediction)`, the same pose term with the same weight as in exp65. The predicted pose is not rendered.
- Everything else is exp65's: patients, foundation model, XVR revision, 2000 updates at batch 16, warmup-cosine schedule
  over 2000 updates with 10 warmup updates, learning rate 0.001, augmentation, seed 20261205, native target renders with
  the cached density, cold compilation caches.
- Same samples, checked: before the run, the exp65 archives give for every patient the SHA-256 of the pose and contrast
  stream, of the rendered and augmented training images, of the initial model, optimizer and scheduler, of the held-out
  poses and images, and of the volume (`docs/plans/2026-12-22-exp68-reference.json`). In exp64 and exp65 these digests were
  identical for both arms of a patient and across sessions, GPUs and Torch 2.11 and 2.14. The recipe without the image term and
  the XVR and DiffDRR sources are compared by digest too. A pose-only run in which any of these differs is not paired and fails,
  and no further patient is trained. The 32-update smoke runs are checked the same way, so a mismatch stops the job early.
- Registration: exp64's `register`, unchanged, for the same 91 rostered views from the new network's predictions, with
  both of its arms. The protocol digest of every patient must equal exp65's.
- Comparators: exp65's archived native and Fourier rows. They are not run again.
- Code: `experiments/exp68_pose_only_control.py`, the arm `pose` in `experiments/exp50_fourier_training_speed.py`, and an
  initializer argument in `experiments/exp64_nine_patients.py`. The recorded arms keep their behaviour.
- Execution: one private Kaggle kernel built by `experiments/remote_exp68.py`, all nine patients in sequence on one Tesla
  T4, a 32-update smoke run of the first patient of each anatomy first. Expected cost from exp65's times: at most 2.8 h of
  training (a pose-only update does less work than a PoU-FVR update, 0.54 s) and about 1.4 h of registration, 4 to 4.5 h
  in total. A patient starts only if 3000 s of the 12 h session remain.

## Endpoints and decisions

Success is a final mTRE below 2 mm. `D` is the success of an image-trained network minus the success of the pose-only
network on the same views, pooled over the nine patients. Its 95% interval is exp64's patient bootstrap (10,000 resamples,
seed 64).

- Primary: `D` after XVR's native refinement (`xvr-pyramid`), against the native network and against the Fourier network.
  For each comparison:
  - the image term **helped** if the whole interval lies above 0;
  - the pose-only network is **matched** if the upper bound is below +10 percentage points (exp64's margin);
  - both can hold (a small, consistent benefit). If neither holds, the comparison is inconclusive.
  - if the whole interval lies below 0, the pose-only network did better, and the reading says so in addition.
- Reading, fixed now, of this comparison with one training seed per network:
  - *Matched against both, helped in neither.* The success endpoint gives no evidence that the image term is needed at this
    budget. Matched success of Fourier and native training then does not show that Fourier image gradients are adequate,
    and any report of exp64/exp65 must say so and give the pose-only result and its training time next to them.
  - *Helped in both.* The image term contributes, and Fourier gradients provide that contribution.
  - *Helped against native only.* The image term contributes and Fourier gradients are not shown to provide it.
  - *Anything else.* The counts and intervals are reported without a claim about the image term.
- Secondary, descriptive only:
  - held-out error: per patient, the median mTRE over the visible ones of the 32 held-out simulated poses, as the ratio of
    pose-only to each archived network, with the geometric mean and the number of patients on either side of 1. The pose-only
    network is called worse or better only if at least 8 of the 9 patients agree (two-sided sign test, p = 0.04). The error before
    training is given next to it, to show whether the pose-only network trained at all;
  - error of the 91 predictions on acquired views before refinement, as paired differences;
  - success after exp64's `fourier-pyramid` arm;
  - time per update. Sessions and GPUs differ from exp65's, so these times are not a controlled speed comparison.

No other subgroup, budget or threshold will be used to change a decision above.

## Limits, known in advance

- One seed per arm. The bootstrap covers patients, not training runs. When two exp64 patients were run twice, the native
  networks were bit-identical, the Fourier ones were not, and none of the 37 results compared moved across 2 mm. Of these, 28
  belong to a patient without any success, so they say little about views near the threshold.
- Nine patients with 5 to 21 views each. The margin of 10 points is about nine views.
- With exp65's counts per patient, the image term can be found to help only if the pose-only network loses views in about four
  or more patients (one view each in four patients is 4.4 points). A smaller benefit would be read as not shown, not as absent.
- The pose-only arm keeps the recipe's settings, although its loss and gradients are smaller. A pose-only recipe tuned for itself
  might do better, so a benefit of the image term holds for this recipe only.
- All networks start from XVR's published foundation model. exp68 concerns the loss used in fine-tuning, not the loss that
  model was pretrained with.
- The comparators ran in earlier sessions. Equal digests exclude different samples, not small numerical differences in
  training or registration.

## Deviations and reporting

A rerun, exclusion or change of plan is recorded with its cause in the run's status file, and no result is discarded. If a
patient is run twice, the first complete run counts and the other is listed as repeated. The result is reported whichever way
it falls.

- 23 December 2026, before the start: the script runs on one Colab Tesla T4 instead of Kaggle, whose weekly GPU quota was used up.
  The script is the same; three of exp65's nine patients also ran on Colab.
