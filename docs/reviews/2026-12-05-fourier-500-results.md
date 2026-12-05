# Fourier rendering in native XVR: a 500-update cost comparison

Replacing the gradient-enabled predicted-image renderer with Fourier2 reduced measured setup-inclusive 500-update time by **42.7% on pelvis and 41.6% on femur**, compared with cached native XVR. All eight main workers and four integration workers completed: 4,000 main updates plus 128 integration updates, with no worker failures. The result establishes a consistent fixed-workload training speedup on this T4. Fourier's synthetic and acquired median errors were lower in every main comparison, but per-view regressions and differing identical-seed Fourier outcomes prevent a general prediction-preservation or faster-convergence claim.

## Measured runtime

Times below are medians of the two counterbalanced runs for each CT/method. Speed ratios divide those medians. Setup and the complete loop are charged; these are measured 500-update results rather than extrapolations from the integration run.

| Development CT | Native setup + loop (s) | Fourier setup + loop (s) | Speedup | Time saving | Native / Fourier whole-worker time (s) | Whole-worker speedup |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| DeepFluoro pelvis | 510.51 | 292.64 | 1.745× | 42.7% | 524.83 / 306.81 | 1.711× |
| Femur | 542.35 | 316.71 | 1.712× | 41.6% | 556.51 / 331.04 | 1.681× |

All individual main workers are retained below. R1 and R2 reverse method order and share the same predefined seed.

| CT | Repeat | Method | Setup (s) | Complete loop (s) | Setup + loop (s) | Whole worker (s) | Steady step (s) | Sampled GPU / tree RSS peak (GiB) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Pelvis | R1 | Cached native | 16.85 | 495.01 | 511.86 | 525.47 | 0.9700 | 10.504 / 3.524 |
| Pelvis | R1 | Fourier2 | 21.84 | 271.05 | 292.89 | 308.12 | 0.5207 | 10.748 / 3.893 |
| Pelvis | R2 | Cached native | 15.00 | 494.16 | 509.15 | 524.19 | 0.9688 | 10.504 / 3.513 |
| Pelvis | R2 | Fourier2 | 22.30 | 270.08 | 292.38 | 305.50 | 0.5195 | 10.748 / 3.895 |
| Femur | R1 | Cached native | 25.91 | 516.65 | 542.55 | 556.65 | 1.0144 | 11.969 / 5.800 |
| Femur | R1 | Fourier2 | 36.71 | 280.69 | 317.40 | 331.37 | 0.5406 | 11.977 / 6.182 |
| Femur | R2 | Cached native | 25.42 | 516.74 | 542.15 | 556.36 | 1.0163 | 11.969 / 5.801 |
| Femur | R2 | Fourier2 | 36.44 | 279.57 | 316.02 | 330.71 | 0.5385 | 11.977 / 6.182 |

Steady-step speedups are 1.864× on pelvis and 1.882× on femur. Fourier FFT preparation costs 6.22 / 5.05 s on pelvis and 9.67 / 9.43 s on femur; these are included in setup. Fourier consumes slightly more sampled GPU memory and host RSS here. The measurements do not support a memory-reduction claim. Peaks cover the entire worker, including warmup/probes and the post-worker allocator attestation; sampling can miss brief transients and tree RSS can double-count shared pages.

![Learning curves and acquired initialization error versus measured training cost](../../outputs/fourier-500-20261205/t4-01/learning-comparison.png)

Top: native synthetic-validation error at the four observed update counts; connecting segments are visual guides. Native repeats overlap exactly. Bottom: four-view acquired initialization medians versus actual setup-plus-loop cost, with every main run shown. Filled/solid and open/dashed styles identify R1/R2; squares identify native and circles identify Fourier. These are exposed development observations, not independent-subject distributions or confidence intervals. The plot's medians do not certify every-view preservation. [Vector PDF](../../outputs/fourier-500-20261205/t4-01/learning-comparison.pdf) and [SVG](../../outputs/fourier-500-20261205/t4-01/learning-comparison.svg).

## Prediction quality and repeatability

| CT | Repeat | Native / Fourier synthetic median (mm) | Native / Fourier acquired median (mm) | Median paired acquired change (mm) | Worst acquired change (mm) | All descriptive limits met? |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| Pelvis | R1 | 20.84 / 17.49 | 33.17 / 28.17 | −0.33 | +5.38 | No |
| Pelvis | R2 | 20.84 / 15.26 | 33.17 / 22.07 | −10.18 | +0.94 | Yes |
| Femur | R1 | 24.39 / 20.19 | 44.98 / 23.10 | −14.79 | +1.26 | No |
| Femur | R2 | 24.39 / 22.54 | 44.98 / 27.69 | −9.90 | +3.24 | No |

Changes subtract native error from Fourier error, so negative is better. Every main comparison improved synthetic and acquired medians; only pelvis R2 met all three preset limits. The individual acquired changes explain the failures and prevent median-only reporting:

| CT / acquired view | R1 change (mm) | R2 change (mm) |
| --- | ---: | ---: |
| Pelvis 000 | +2.65 | −0.19 |
| Pelvis 001 | +5.38 | +0.94 |
| Pelvis 002 | −12.65 | −22.01 |
| Pelvis 004 | −3.30 | −20.17 |
| Femur 04 | −57.98 | −63.23 |
| Femur 08 | −4.62 | +3.24 |
| Femur 09 | +1.26 | −0.79 |
| Femur 11 | −24.96 | −19.00 |

Native repeats match exactly on both CTs: final model weights, all training metrics, predicted-pose hashes, synthetic validation histories and acquired predictions. Fourier repeats share initial states and the exact target/input/pose/contrast/validation streams, but final weights, training predictions and validation results differ. Pelvis Fourier acquired medians are 28.17 / 22.07 mm; femur medians are 23.10 / 27.69 mm. The cause of Fourier variability remains unlocalized; this experiment does not identify a particular kernel as responsible.

All 4,128 recorded updates have finite, nonzero image-loss gradients. Every Fourier update exercises the actual Triton slice and pinhole-warp forward/backward paths. This verifies participation of the image branch, while the derivative-accuracy and repeatability limitations remain. The useful next learning question is whether repeatable Fourier optimization reaches a matched accuracy target sooner; fixed-step speed and improved development medians do not answer that yet.

## Study design

This allocator-controlled follow-up extends the [32-update pilot](2026-12-05-fourier-training-speed-results.md), whose memory failures prevented its original 500-update admission. The original pilot, failed attempts and admission decision remain unchanged. The new [protocol](../plans/2026-12-05-fourier-500-comparison.md) was frozen before its outcomes. Resource feasibility alone determines admission; negative speed or prediction-quality results do not remove workers.

The comparison uses two exposed development CTs: DeepFluoro subject01 (pelvis) and Femur subject01. It compares cached native XVR with Fourier2, a PoU-FVR predicted-image renderer using 2×2×2 blocks, 64 samples per block axis, padding 2 and FP32 spectra. Both methods retain native target generation, augmentation and acquired-image inference. Density caching, allocator configuration, initial states, random input/pose/contrast streams, camera geometry, crop, background subtraction and patient warp are controlled within each CT. Pelvis and femur retain their separate native dataset settings.

The unchanged numerical worker uses pinned native XVR, batch 16, 128-pixel images, 500 ray samples, eager NCC plus 0.01 geodesic loss, Adam, seed 20261205, a 500-update learning-rate horizon and 10-update warmup. Four 32-update integration workers precede eight 500-update main workers. Each CT/method has two identical-seed runs in reversed method order. These measure observed execution variability; they are not independent patients, independent training seeds or statistical replicates.

Each worker starts in a fresh process with empty dedicated Triton/CUDA/Inductor disk caches and `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`. The wrapper checks this before importing Torch, then verifies the effective native allocator and an observed expandable CUDA segment after execution. A post-worker 8 MiB allocation witnesses the latter check. It is outside the numerical setup/loop clocks but inside whole-worker time and sampled memory. Framework libraries already shipped compiled remain installed. Continuous NVML profiling requires exclusive use of one physical GPU.

The recorded reproducibility profile is `warn`: deterministic algorithms are requested, cuDNN benchmarking and TF32 are disabled, the cuBLAS workspace is `:4096:8`, and host threads are limited to two. Unsupported operations may still proceed. Matching native repeats establish observed repeatability in these executions, not a universal determinism guarantee. Finite, nonzero image-loss gradients and exercised backward kernels establish an active image branch, not accurate or repeatable Fourier derivatives; the earlier qualification limitations remain in force.

## Timing and prediction endpoints

The primary runtime endpoint is measured **setup plus the complete 500-update loop**, including restoring warmup, FFT preparation where applicable, validation, hashes and journals. Whole-worker time additionally includes process startup, final acquired inference, checkpoint export and environment/cache/allocator receipts. Steady-step medians use updates 11–500 and are a supporting endpoint. Warmup JIT cost is charged to setup; nothing is subtracted from the reported totals.

Synthetic validation evaluates the same 32 native-rendered poses at updates 0, 100, 250 and 500. Acquired evaluation uses the same four exposed views per CT before spatial refinement. These errors describe the learned initializer; they are not final registration errors or the manuscript's hybrid mTRE. Fixed-step throughput does not establish convergence time or time to a matched accuracy target.

Prediction preservation is reported separately using the inherited descriptive limits: synthetic-median degradation ≤0.5 mm, median paired acquired-view degradation ≤0.5 mm and every acquired-view degradation ≤1 mm. A better difference of acquired medians can coexist with a worse individual view; both statistics must remain visible. These limits are development diagnostics, not a clinical equivalence criterion.

This is a fixed-step, instrumented workload on one T4 and two exposed CTs. Timing includes observer/hash/journal costs; a production trainer with different instrumentation can have different throughput. CPU training, other GPU types, independent subjects and fully converged XVR training are not measured here. No memory-reduction or clinical-generalization claim follows from the runtime result.

## Reproducibility

Measured source is `c2c9172ee63c54bb405a1971b0f177cba500509b`. The exact 157-file Git-blob archive is 506,243 bytes with SHA256 `912e9aac96714119765ec601134441b95c41162a6dd15b6a4632cfa2717d8ae6`. The executed source-embedded launcher is 699,139 bytes with SHA256 `f496f8de71c7411356b325da982944dd03e31a21998cb8ea70abaa69e51b4a6f`. Numerical training remains in `experiments/exp50_fourier_training_speed.py`; the new wrapper/controller is `experiments/exp51_fourier_training_comparison.py`. The parent study protocol and inherited numerical-worker recipe are hashed separately.

Execution snapshot: `e8fc9095b7ce8ac57996c4b3cb4876e4915f36b3`; Tesla T4 `GPU-8ed89008-3908-4972-91c0-18ca0241ee56`, driver 580.82.07. Recorded packages include Torch 2.14.1+cu130, DiffDRR 0.6.1, NumPy 2.4.6 and timm 1.0.31. Native XVR is pinned at `e5d135ca1aa3deb8eb4989dbbbd12d8277128b6c`. Exact upstream/import bytes and actual runtime settings are retained in the archive and [derived evidence](../evidence/2026-12-05-fourier-500-comparison.json).

The four complete integration workers admitted the main roster on measured resource feasibility. The 1.5× inflated projection was 5,248.61 s; it was an admission estimate, not the result. Actual controller time was 3,707.30 s, and preparation plus launcher execution was 3,780.09 s (63.0 min). Subsequent compression, collection and local verification are outside that launch total. Both integration quality comparisons failed at least one descriptive limit and remain visible in the evidence; quality was explicitly not an admission filter.

The [public evidence archive](../../outputs/fourier-500-20261205/t4-01/final-evidence.zip) is 5,787,568 bytes with SHA256 `bf9f9f1bd7e7d8ce90931f67c6549c72db58c03df805b024f1b6c3262827a2b8`. Independent verification checks all 157 source files against Git and the exact archive, source/import/upstream/input identities, all 12 roster entries, allocator/cold-cache receipts, exclusive-GPU profiler/result bindings, every update journal, admission and all six paired reports. There were no failed or omitted workers in this follow-up. Twelve discarded restoring warmup optimizer updates are separate from the 4,128 recorded updates. A local launcher-construction checksum initially caught Windows newline conversion before any GPU allocation; binary UTF-8 output corrected it, with no training outcome discarded.

All 12 expected checkpoints were retained outside Git. Their exact inventory, whole-archive checksum and individual digests were verified against worker summaries before releasing the newly owned runtime. The [public retention receipt](../evidence/2026-12-05-fourier-500-artifact-verification.json) contains counts and digests, without weights or private storage paths. The private archive is 947,031,455 bytes, SHA256 `3ea2efd72bc5324d7b5cb40c623ea75d954c95b375c7f6b488f83851d165e6cc`. [Verification tools](../../outputs/fourier-500-20261205/t4-01/verification-tools.zip) preserve the executed launcher, source manifests, independent verifier, plot generator and collection checks; its README gives reproduction commands. The plot was visually inspected after resolving overlapping labels.

Automatic collection completed and the owned Colab assignment was terminated. The live balance changed from 71.39 to 70.02 existing compute units, with zero active assignments and 0.00 units/hour after release. No purchases, fallback device, Kaggle execution, emails or journal-portal actions were needed.

One deep review (`aud_aRQOTR1GGM`, four completed reviewers) produced 26 findings. The [adjudication record](2026-12-05-fourier-500-adjudication.md) records 24 accepted and fixed, two rejected with source/executable evidence (`adj-GC9URCw6fR29ZhSF`). Local verification passed 279 tests, 22 focused tests, source compilation, real-controller argument forwarding through the original worker parser, PowerShell syntax parsing and mocked complete/incomplete collection cases. Measured-source CI passed on Python 3.10–3.13. Semgrep was unavailable; no SAST pass is claimed.

The earlier pilot and allocator diagnostic remain separate evidence. No cross-allocator or cross-device ratios are used. The production renderer, frozen journal measurements, primary manuscript and Figure 1 remain outside this follow-up's changes. Checkpoints remain private; the public record contains source, scalar measurements, environment/provenance receipts and derived plots, without patient images or model weights.
