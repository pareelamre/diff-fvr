# exp64 plan: the single-view pipeline on the nine remaining bone patients

Status: plan, written 2026-12-07 before any exp64 code or result exists. It becomes the preregistration when the
roster and hashes below are frozen into a JSON file, the code passes its tests, and before any GPU time is spent.

## Question

Every single-view result so far (exp53, exp55, exp61, exp62, exp63) comes from one patient per anatomy: DeepFluoro
subject01 and femur subject01. exp64 tests whether exp61's findings hold on the nine other bone patients.

- **H1, XVR stage and whole pipeline.** A Fourier-trained XVR initializer followed by XVR Register's native pyramid
  registers as many views as the traditional pipeline (native-trained XVR followed by the same pyramid), while
  training faster. On subject01: 22/26 for both on DeepFluoro; 5/10 against 7/10 on femur. Training was 1.75x faster
  on DeepFluoro and 1.71x faster on femur. The whole pipeline was 1.46x faster on DeepFluoro and 1.31x faster on
  femur.
- **H2, refinement stage on femur.** Adding the Fourier search before the pyramid (fourier-pyramid) succeeds more
  often than the pyramid alone (xvr-pyramid). On subject01 femur this was 22/30 against 18/30 (p = 0.34), not
  significant.
- **H3, refinement stage on DeepFluoro** (secondary). fourier-pyramid matched xvr-pyramid on subject01 (66/78
  each) but was slower: 12.3 s against 7.3 s per view.

## Patients and views

- **Patients:** DeepFluoro subject02 to subject06; femur subject02 to subject05.
- **Inputs:** CT, X-rays, fiducials and warp come from the pinned public catalog (acquisition-v4). Bone masks come
  from `eigenvivek/xvr-data` at revision 7a46053f. Masks exist for all nine patients: checked on 2026-12-07 from
  the repository's file metadata, without downloading. subject01's mask hashes there match the pinned ones.
- **Views:** the subject01 rule, fixed before any outcome. Femur uses every view. DeepFluoro uses every fifth view
  in sorted order. subject01 also had four development views; the new patients have none.

| Dataset | Views per patient | Total |
| --- | --- | ---: |
| DeepFluoro | 02: 21, 03: 5, 04: 10, 05: 11, 06: 5 | 52 |
| Femur | 02: 11, 03: 10, 04: 9, 05: 9 | 39 |

- **Out of scope:**
  - Ljubljana vessels, which have no XVR initializer.
  - Re-running subject01. Its exp61 rows appear only in the secondary 11-patient tables.

## XVR stage: training

- **Initializers:** two per patient, each 500 updates from XVR's pinned foundation model (sha256 82a9fd05...):
  - `native` (cached native renderer);
  - `fourier` (Fourier2: 2x2x2 blocks, 64 samples, FP32 spectra).
- **Recipe:** the exp50 worker's recipe, unchanged: seed 20261205, 128 px, batch 16, NCC + 0.01 geodesic loss,
  Adam, XVR's augmentation, the expandable-segments allocator, and fresh compile caches for every worker.
- **One run per arm.** subject01 had two same-seed repeats (R1 and R2), but they measured only repeatability. Across
  patients, the patient-to-patient variation is what matters.
- **Counterbalanced order:** native first on the 1st, 3rd, ... patient of each kernel; Fourier first on the others.
  Both arms of a patient run back to back on the same GPU.
- **One code change.** The checks pinned to subject01 (warp, mask, development views) become a per-patient table,
  frozen from the catalog and the Hugging Face metadata. A regression test requires subject01 to verify exactly as
  before. Nothing else in the training worker changes.
- **Checkpoints stay private.** They stay in Kaggle's private working directory with their hashes recorded, and
  never go into git or public outputs.

## Refinement stage and whole pipeline

- **Starts:** each initializer's prediction for each selected view. Predictions are deterministic; inference time is
  recorded.
- **Arms:** two per start, in the same process on the same GPU, in seeded order. Both use the exp61 recipes at XVR
  revision e5d135ca.
  - `xvr-pyramid` is the traditional refinement: XVR Register's native pyramid.
  - `fourier-pyramid` is the exp55 spectral search plus Fourier screen (35 steps, top 8), then the full pyramid. It
    is charged the full search time.
- **Dropped from exp61:** `xvr-final` and `fourier-final`. They were controls. On subject01 femur they reached 0/30
  and 3/30 and do not bear on the claims.

## Endpoints

Success = final mTRE < 2 mm. The primary analysis uses the nine new patients only, per anatomy and pooled.

1. **Whole pipeline.** (fourier, xvr-pyramid) against (native, xvr-pyramid).
   - Success: paired view gains and losses with an exact two-sided sign test. Also the success-rate difference with a
     95% bootstrap interval that resamples patients (10,000 resamples, seed 64).
   - Time per patient: training + Register setup + Fourier setup (Fourier arm only) + per-view inference and
     refinement. Report the median ratio over patients and its range.
2. **Training speed.** Per patient, the native/Fourier ratio of setup plus the 500-update loop. Median and range.
3. **Refinement.** fourier-pyramid against xvr-pyramid on identical starts, with both initializers pooled, per
   anatomy.
   - Success: paired gains and losses with a sign test, plus the number of patients where fourier-pyramid has more
     successes.
   - Time: median per-view time ratio.

Secondary:

- start mTRE per initializer, and median final mTRE;
- a table for each patient;
- 11-patient tables that add subject01's exp61 rows (R1 only, matching one run per arm).

## Decision rules (fixed in advance)

- **Matched success** for the Fourier pipeline (H1) is claimed only if, pooled over the nine patients, the lower end
  of the 95% patient-bootstrap interval of (Fourier - native) success rate is above -10 percentage points. Otherwise
  the paper reports the difference with its interval and makes no matched-success claim.
- **The femur refinement gain** (H2) is claimed only if two conditions both hold:
  - fourier-pyramid beats xvr-pyramid over femur starts with sign-test p < 0.05;
  - it has more successes in at least 3 of the 4 femur patients.

  Otherwise subject01's 22/30 against 18/30 is reported as not confirmed on new patients.
- **Speedups** are reported as measured, with the per-patient range, and have no threshold.
- With 5 and 4 patients per anatomy, per-anatomy intervals will be wide, so the pooled interval is the primary test
  for H1.

## Fail-closed checks

- **Pinned identities:** every input and mask matches its pinned hash, the XVR source is clean at e5d135ca, and the
  foundation model matches its pinned hash.
- **Mask contents:** each mask's shape and affine match its CT, and it contains the bone labels XVR uses (pelvis 1-4
  and 7; femur 1-4).
- **Training receipts:** complete journals, finite and changed parameters, the same physical GPU for both arms of a
  patient, and the expandable allocator observed.
- **Starts:** each start equals the recorded prediction in XVR's frame within 0.01 mm. The final-stage resolution
  equals the pyramid's last stage.
- **Smoke run first:** one patient per anatomy, with a 32-update training and one view at reduced budgets, must pass
  before the full run.
- **Failures:**
  - A failed patient is reported, not silently re-run with changed settings.
  - After an infrastructure failure the whole patient is re-run, both arms of training included.

## Compute

These estimates come from subject01's measured T4 times in exp61.

| Group | Training (native + Fourier) | Registration (2 initializers x 2 arms) | Total |
| --- | --- | --- | ---: |
| DeepFluoro, 5 patients, 52 views | 5 x 13.4 min = 67 min | 52 x 39 s = 34 min | about 1.7 h |
| Femur, 4 patients, 39 views | 4 x 14.3 min = 57 min | 39 x 177 s = 115 min | about 2.9 h |

Setup, data download, tests and smoke runs add about 30 min, for about 5 GPU-hours in all.

**Layout.** Two private Kaggle T4 kernels run in parallel. Each runs one patient at a time on GPU0; the second T4
stays idle so that training times are not measured under shared load.

- Kernel A: DeepFluoro 02-06 and femur 05, about 2.5 h.
- Kernel B: femur 02-04, about 2.3 h.

That is about 3 h of wall time.

**No Colab:** about 6 compute units are left, and another session is using a T4. Download outputs with
`PYTHONUTF8=1`, and check each run's identity from its own launch-status.json.

## Build steps (before any GPU time)

1. **Roster:** per-patient identity table and view roster, frozen to JSON. Regression test that subject01 still
   verifies unchanged.
2. **Training wrapper:** runs the unchanged exp50 worker for any rostered patient. Local tests use synthetic inputs
   only (no CT is loaded on the laptop).
3. **Prediction and registration driver:** exp61 generalized from subject01 to a rostered patient, with its starts
   coming from that patient's predictions and only the two arms above.
4. **Aggregator:** sign tests, patient-level counts and the patient bootstrap, with behavior tests.
5. **Kaggle launcher:** hash-bound source archive, catalog-verified downloads, a GPU gate, test suites on the
   worker, then smoke runs and the full run.
6. **AQG:** construction ledger. One standard audit before commit, only if a commit is requested.

## Choices with defaults (change before the freeze if wanted)

- **One Fourier run per patient** (default). A same-seed repeat would add about 1 GPU-hour.
- **Primary analysis on the nine new patients** (default), not all 11. subject01 was used to develop the methods.
- **A 10-percentage-point margin** for matched success (default).
