# Fourier rendering for learning: frequency-objective diagnostic

Completed 4 December 2026 on one owned Colab CLI T4. All 216 scientific probes completed with accepted source/input/upstream/protocol/GPU/result receipts. No neural network was trained and no acquired-view accuracy was evaluated.

## Scientific finding

Suppressing high image frequencies substantially improved some Fourier/native pose-gradient directions. The response depended on anatomy and bandwidth. No single band cleared the full predeclared qualification on both CTs, so this is a promising curriculum mechanism rather than a demonstrated learning improvement.

![Gradient agreement and finite-difference controls](../../outputs/fourier-frequency-20261204/frequency-diagnostic.png)

| Gaussian sigma (px) | Pelvis rotation / translation cosine | Femur rotation / translation cosine | Pelvis Fourier / native FD passes | Femur Fourier / native FD passes |
|---:|---:|---:|---:|---:|
| 0 | 0.634 / 0.731 | 0.509 / 0.717 | 1/9 / 1/9 | 7/9 / 0/9 |
| 2 | 0.920 / 0.624 | 0.941 / 0.954 | 6/9 / 1/9 | 4/9 / 0/9 |
| 4 | 0.899 / 0.992 | 0.385 / 0.900 | 5/9 / 9/9 | 4/9 / 1/9 |
| 8 | 0.920 / 0.996 | 0.743 / 0.960 | 9/9 / 6/9 | 5/9 / 4/9 |

Cosines are medians over the same nine synthetic perturbation/contrast probes per CT. FD counts require both declared finite-difference steps and all frozen grouped/component conditions. They are diagnostic probes on two exposed anatomies, not independent patients. Every tested band is shown; no best-band outcome is promoted into an acquired-image or neural-learning claim.

Pelvis sigma 8 reached 0.920/0.996 rotation/translation agreement and all nine Fourier FD passes, but only six native control probes passed. At sigma 4 the pelvis native reference passed all nine while Fourier passed five. Femur sigma 2 reached 0.941/0.954 agreement, yet only four Fourier probes passed FD and no native control probe passed both steps. Sigma 4 worsened femur rotation agreement to 0.385; stronger smoothing is not consistently better. The paired predeclared direction-improvement rule was met for pelvis sigma 4/8 and femur sigma 2/8, but the complete reference/candidate gate qualified none.

The native objective itself changed substantially with filtering. At sigma 8, median rotation-gradient cosine relative to native sigma 0 was −0.493 for pelvis and −0.764 for femur. Agreement with a changed coarse objective therefore cannot establish a learning benefit; a matched spatial-curriculum arm remains essential.

## Why training remains gated

The decision is unresolved_reference with zero qualifying bands and zero trained updates. Some Fourier derivatives also fail their own numerical checks; the evidence is not solely a reference-control issue. Across 144 native FD check records, 52 failed only the strict component-relative test while meeting grouped consistency diagnostics. This suggests conditioning of small derivative components is one contributor; it does not identify a sole cause, prove a faulty spatial renderer, or authorize relaxing a frozen gate after seeing outcomes. Raw per-axis vectors, grouped errors, step changes and repeated-autograd consistency are retained.

Repeatability and derivative validation answer different questions. The earlier 500-update native/cache study tested exact agreement of learned outputs under fixed settings. This diagnostic tests whether a different image objective provides reliably checked pose derivatives. The earlier cache timings and observed repeatability remain unchanged.

## Fixed method and provenance

Native500 target images; native500 repeat and spatial250 controls; Fourier PoU 4x4x4 slabs at 64 samples/block-axis with FP32 spectra. Gaussian sigma 0/2/4/8 is applied identically to predicted and target images before pinned native XVR normalization and GradientMultiscaleNCC. H=128 and dataset-specific camera profiles are unchanged. The fixed first base draw uses seed 20261202+77777, three perturbation ranges and contrasts 1/5/10. No acquired image or reference pose selected the configuration.

Both six-component groups require resolved signal, preserved magnitude scale, matched reference/autograd vectors and both FD steps. Every Fourier probe has28 individual Triton receipts: one alignment, 26 FD and one image render. The controller independently recomputes all numerical predicates and binds complete terminal evidence to its decision. Native controls are scored under the same conditions.

The exact 131-file execution snapshot is 5bb51197bd5ed826fc0898f94015e90c5a230fa5, from public source a739f3677faa41656e7e93c1eaf5d0f8db07776a; source archive SHA256 66f8c4b00b2e226d1c2b68e89e819b90aab602192e68044f738d72c24004fe25. Protocol SHA256 94990293716eadf178150f96ea712cb83a141551c331330f1a5d6df2871a4b87. Pinned XVR e5d135ca1aa3deb8eb4989dbbbd12d8277128b6c and every public input digest match the existing source/catalog receipts. All imported project modules are bound to their origin Git blobs.

GPU: Tesla T4, UUID GPU-86d3f7bd-31fe-9921-6b44-3dfb5bd3cf3e, driver 580.82.07. Runtime uses explicit warn-only deterministic controls, cuDNN deterministic, TF32 off, fixed CUBLAS workspace and actual Torch threads 2. Unsupported-operation warnings remain; this is not a universal determinism guarantee. Whole diagnostic phase elapsed 284.26 s, within the 3600 s bound. The physical GPU differs from the earlier native-training study; no cross-device or cross-mode speed comparison is made.

| CT | Whole worker (s) | Fourier setup (s) | Sampled GPU peak (GiB) | Process-tree RSS peak (GiB) |
|---|---:|---:|---:|---:|
| deepfluoro | 137.50 | 17.35 | 6.06 | 10.34 |
| femur | 142.47 | 17.59 | 6.50 | 10.89 |

These are instrumentation-inclusive diagnostic costs, including FD and setup, not neural-training or per-render speed benchmarks. Sampled peaks can miss short transients; tree RSS can double-count shared pages.

## Retained startup failure and verification

The first source 8de8c1 stopped before any scientific probe because actual Torch threads were 1 despite OMP/MKL environment values 2. Both CTs were deferred, all 216 not-returned terminal records retained, and the decision was incomplete. A fresh-process loop confirmed explicit torch.set_num_threads(2) applies the already declared setting. Source a739f36 makes that startup setting explicit in controller and worker; no scientific renderer, thresholds, poses or outcomes motivated the repair. The original source/startup archive remains unchanged.

- [Frozen protocol and pre-outcome corrections](../plans/2026-12-04-fourier-frequency.md).
- [Machine-readable evidence](../evidence/2026-12-04-fourier-frequency.json).
- [Complete scientific log/JSON/source archive](../../outputs/fourier-frequency-20261204/final-evidence.zip):984, 211 bytes; SHA256 00a474e7cb256e99dd9e84782ffb6e1540f0cf905e746d1ad0bd11d006261050.
- [Startup failure](../../outputs/fourier-frequency-20261204/startup-evidence.zip), [independent verification](../../outputs/fourier-frequency-20261204/verification-evidence.zip), and [218-test log](../../outputs/fourier-frequency-20261204/startup-repair-verification.zip).
- Source review aud_8jm9KWUK10 completed four reviewers, initially 28 findings including 12 blocking. [Adjudication](2026-12-04-fourier-frequency-adjudication.md) adj-l3wvqkDpMP60IOtO accepts 23 and rejects five incorrect helper/interface/runtime/citation assumptions from complete source evidence. This is not a claim that the initial audit was clean. One audit covered this logical change.
- The owned runtime was stopped after independent source/input/upstream/result/protocol/device/roster/decision verification. No patient pixels, model weights, emails, purchases, calendar/portal actions, primary manuscript or Figure 1 edits.

## Next scientific experiment

First validate a condition-aware derivative check on analytic controls and a newly frozen synthetic confirmation panel, keeping these strict original failures unchanged. Only a genuinely qualified configuration should proceed to a three-arm curriculum experiment: native full loss, native spatial frequency curriculum, and Fourier frequency curriculum followed by identical native fine-tuning. Use matched initialization/RNG and equal-update AND equal-wall-time comparisons, then acquired-view initialization/refinement outcomes. This separates objective smoothing from a Fourier-specific learning benefit. Another naive half-Fourier augmentation rerun is not supported by the earlier negative pilot.

The multiscale-supervision context comes from [DiffPose](https://pmc.ncbi.nlm.nih.gov/articles/PMC12505627/) and [XVR](https://arxiv.org/abs/2503.16309); coarse-to-fine camera-registration motivation comes from [BARF](https://ieeexplore.ieee.org/abstract/document/9710404). Applying that motivation to this CT Fourier projector is our tested hypothesis, not a result established by those papers.
