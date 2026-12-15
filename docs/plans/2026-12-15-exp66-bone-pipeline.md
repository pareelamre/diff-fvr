# exp66: complete-pipeline bone timing with a spatial-renderer control

Plan frozen 15 December 2026, before any exp66 run. Amended the same day, still before any run, after the external
audit aud_AP2hT27TKs: the profiled process wall clock is the primary clock, a warm search-only renderer ratio is added,
the smoke covers a pelvis case, results are checked against the launch's source archive and exp54's recorded starts,
and cases without three valid arms are listed rather than blocking the summary.

## Question

The EMBC draft reports bone speedups from exp54: both arms ran in one process on an L4 after a discarded warmup, timed
as search plus renderer setup. Vessels were measured differently: each arm in its own cold process on a T4, timed from
process start to the end (imports, CUDA context, loading, preprocessing, renderer and FFT setup, search, refinement).
exp66 measures bones the vessel way. It also adds a control arm, so the paper can say how much of the speedup and of the
accuracy comes from the Fourier renderer and how much from the search pipeline.

## Design

- Cohort: the six DeepFluoro pairs of `docs/evidence/2026-12-02-dfviews.json` and femur cases subject01-05 of the
  frozen roster (`femur_subject01_04-19`, `femur_subject02_06-17`, `femur_subject03_09-20`, `femur_subject04_08-21`,
  `femur_subject05_09-24`): the EMBC bone cohort.
- Protocol: exp54's, unchanged (`experiments/exp54_success_levers.py`, protocol sha256 `44efd677...` as recorded by
  exp54). Starts and seeds are exp54's: two tiers (bounded, wide) by two starts per case, 24 pelvis and 20 femur starts.
  The driver refuses to run unless exp54's sources have the digests exp54's 23 bone results recorded; every start records
  its seeds, which aggregation checks against exp54's formula. Checked before the run on CPU: the 44 starts and
  candidate sets equal the `initial_delta` and `candidate_sha256` exp54 recorded (a test locks their digests).
- Provenance deviation: `src/fvr/cone_beam_fvr.py` is the version after commit 765544f, not the one exp54 ran. That
  commit added an opt-in streaming Fourier build; the default host build that both experiments use is stated bitwise
  unchanged (765544f; `tests/test_cone_beam_fvr.py` TestStreamingBuild compares the two builds).
- Arms, each in its own cold process (empty Triton, CUDA and Inductor caches) on one Tesla T4:
  - `spatial-C64`: exp54's 64-candidate NanoDRR search, 50 steps, best of 64.
  - `hybrid-SDS-SH80`: exp54's Fourier-first pipeline. Spectral candidate search rendered by PoU-FVR at H/2, PoU-FVR
    screen at H (35 steps, best 8), K8-SH80 NanoDRR refinement.
  - `spatial-SDS-SH80` (control): the same pipeline with NanoDRR in place of PoU-FVR for the candidate search (at H/2,
    with its own NanoDRR calibration against DiffDRR at H/2) and for the screen (at H). Refinement unchanged.
- Timing: the primary clock is the profiled worker's wall clock, from just before the process is spawned until it has
  exited and released the GPU (`run_profiled`, `worker_wall_s`). The in-process time from the module's first line to the
  end of the last start (`pipeline_s`) is reported alongside. Input hashing is inside both clocks and common to all arms,
  so it pulls ratios towards 1. No discarded warmup, so the first start includes compilation. Stage times are recorded separately (imports, input validation, loading and spatial setup,
  Fourier setup, spectral setup, start generation, registration, final evaluation). Arm order rotates over the cohort
  (Latin square over three arms). Each worker runs under `experiments.process_resources.run_profiled`; a case counts
  only if all three arms ran on the same physical GPU from the same source archive, protocol and inputs, and started
  from the same poses.
- Smoke: the first start of `femur_subject01_04-19` and of `deepfluoro_subject01_009-069` (both loaders and view sets),
  full protocol, all three arms, before the full run. A smoke start that raises stops the launch. Smoke results are not
  analysed.
- Code: `experiments/exp66_bone_pipeline.py` (`run`, `worker`, `aggregate`), payload `experiments/remote_exp66.py`.
  A case starts only if three arm timeouts (3 x 3600 s) still fit in the 12 h session; a case that does not fit is
  recorded as not run.

## Endpoints

All descriptive, per cohort (pelvis, femur) and pooled; every arm is reported whatever the result.

Every ratio is time(numerator arm) / time(denominator arm) per case, summarized as median and range.

1. Complete-pipeline speedup: wall time of `spatial-C64` / `hybrid-SDS-SH80`.
2. Search-pipeline and renderer attribution: wall time of `spatial-C64` / `spatial-SDS-SH80` (the search pipeline, with
   NanoDRR in both) and of `spatial-SDS-SH80` / `hybrid-SDS-SH80` (the renderer, within one pipeline). Because the
   control's setup also differs (a second NanoDRR calibration at H/2, against the PoU-FVR build), the renderer ratio is
   also reported for the registration stage alone, and for the search stages alone (spectral candidate search plus
   screen) over starts 2-4, where the two SDS arms differ only in renderer and compilation is done.
3. Accuracy: starts with final mTRE below 2 mm per arm, and paired gains and losses for `hybrid-SDS-SH80` versus
   `spatial-C64` and versus `spatial-SDS-SH80`.

Interpretation fixed in advance: the whole-pipeline renderer ratio compares the two SDS arms as run, setup included; the
search-stage ratio after start 1 is the closest measure of rendering speed alone. Neither separates the renderer from
its setup completely, and each case is one cold run per arm: the ratios are descriptive. The success counts of the two
SDS arms show whether the renderers differ in accuracy within the same pipeline.

## Reporting and deviations

T4 times are reported on their own and never pooled with exp54's L4 times or across physical GPUs (one GPU UUID per
summary). Aggregation takes the launch's source archive digest and refuses a result from any other. A failed start
stays in the denominator of the success counts; time ratios and medians use only cases whose every start completed in
all three arms, and the number of such cases is reported. A case without three valid arms, or not started before the
session's end, is listed with its cause and left out of every endpoint. A rerun, exclusion or change of plan is
recorded with its cause in the run's status file; no result is discarded.

Limitations stated with the results: reference-centred synthetic starts with known relative biplanar geometry (exp54);
one T4 session; bf16 PoU-FVR on a T4 (as in the exp50 and exp64 T4 runs); no repeated cold runs per arm.
