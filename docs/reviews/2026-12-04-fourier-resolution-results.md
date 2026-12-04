# Independent derivative resolution on Kaggle

All 216 fresh-pose probes completed and were independently verified. The revised check distinguishes unresolved finite differences, one-sided inconsistency and autograd mismatch, but **no common Fourier configuration qualified and no learning improvement was demonstrated**. No neural updates were run. The native reference also remains unreliable at some identities; these results do not establish that the Fourier backward alone is defective.

## What changed

The [frozen protocol](../plans/2026-12-04-fourier-resolution.md) uses eight central-difference steps, raw scalar losses and an FD-only plateau selection, then one-sided consistency and rotation/translation checks. Twelve analytic controls cover known correct gradients, smooth nonlinear truncation, an absolute-value kink, cancellation and deliberately wrong backward gradients. Every control returned its expected state on both GPU workers. The old strict failures remain unchanged; this is a new independently calibrated procedure, not a retrospective pass.

Use the first two synthetic base draws from seed20351521, three fixed perturbation ranges and contrasts1,5,10, with sigma0,2,8. There are18 identities per renderer/band and108 per exposed CT. Same pinned native500 targets, dataset camera profiles and native image normalization/loss. This adds synthetic-pose coverage, not independent anatomies, acquired-view accuracy or clinical evidence.

## Results

| Exposed CT | Gaussian sigma | Native self-derivative checks passed /18 | Fourier self-derivative checks passed /18 | Median Fourier/native rotation cosine | Median translation cosine |
|---|---:|---:|---:|---:|---:|
| DeepFluoro01 | 0 | 5 | 10 | 0.902 | 0.930 |
| DeepFluoro01 | 2 | 12 | 16 | 0.923 | 0.969 |
| DeepFluoro01 | 8 | 16 | 14 | 0.984 | 0.995 |
| Femur01 | 0 | 7 | 5 | -0.089 | 0.747 |
| Femur01 | 2 | 5 | 12 | 0.287 | 0.909 |
| Femur01 | 8 | 7 | 11 | 0.857 | 0.975 |

![Self-derivative check states for every probe](../../outputs/fourier-resolution-20261204/derivative-resolution.png)

Across108 native checks,52 passed,17 had unresolved FD signal/convergence,20 failed one-sided consistency and19 showed autograd mismatch after resolving FD. Across108 Fourier checks,68 passed,12 were unresolved FD,19 failed one-sided consistency and nine showed autograd mismatch. Repeated scalar losses were stable and no raw evidence was invalid. These are dependent diagnostics on two exposed CTs, not independent patient observations or a statistical renderer superiority comparison.

Strong blur improved renderer direction agreement in both CTs. However, agreement is not true-pose descent quality; all18 corresponding native self-checks were required, and no band satisfied that requirement. The sigma0 comparison also needed reliable native and Fourier baselines before a paired improvement could qualify. No candidate was selected. The earlier encouraging femur sigma2 observation did not consistently transfer to the new synthetic bases, reinforcing why a single base pose was insufficient.

## Execution and provenance

Colab returned repeated Service Unavailable allocation responses; the user authorized Kaggle fallback. The private hardware probe requested L4 but Kaggle assigned two T4s. Scientific execution explicitly isolated physical GPU0, UUID GPU-b147bb2f-ae3e-0129-c8bd-c261320f7799; GPU1 stayed unused. Do not compare these timings against earlier Colab studies as a speed result.

- Scientific source:4d4ceadeac3f6de1de6cf34d570b50b6775a7b6d; execution snapshot:2c82a3e2273d770a1565310189cf361b9f7bfa1f;138 exact source blobs.
- Source archive SHA256:c367499121de12b8c0aa5d6510ca48ccd54aca1081e9b87225efd7e537d6d5f4. Protocol SHA256:c9a7aeb9c085a863190abafd59410678e18410684bc92ecd436ba68cb328d327.
- PyTorch2.11.0+cu130, DiffDRR0.6.1, NumPy2.1.3, timm1.0.31; warn-only deterministic controls, TF32 off, two actual Torch threads. Unsupported-operation warnings retained; no universal determinism guarantee.
- Diagnostic controller797.217s; complete bootstrap plus diagnostic855.490s. DeepFluoro worker399.691s, Fourier setup12.212s, sampled GPU peak6,509,559,808bytes and process-tree RSS11,180,457,984bytes. Femur worker381.943s, setup13.291s, sampled GPU peak6,975,127,552bytes and tree RSS12,333,731,840bytes. Sampled peaks are lower bounds; tree RSS can double-count shared pages. Setup is included in whole-worker peaks/timing. These are diagnostic costs, not training or per-image benchmarks.
- Independent verification checked source Git blobs, retained archive, pinned input/upstream receipts, protocol/runtime/physical GPU, exact216 unique terminal records, strict journals and raw decision. Every Fourier row has101 forward receipts and both Triton backward methods observed twice. The live controller reconstructed frozen draws from verified CT offset; the offline verifier reconstructs each perturbation from recorded truth matrices, without downloading raw volumes again.
- [Complete numeric/source/log archive](../../outputs/fourier-resolution-20261204/final-evidence.zip):2,331,551bytes; SHA2563401b86a538f9aa10f4dd08b0cf6f14ae2cb1a7fe163a1b4d47e99f9244066d8. [Machine-readable evidence](../evidence/2026-12-04-fourier-resolution.json).
- All240 tests passed; code CI passed Python3.10–3.13. [Source adjudication](2026-12-04-fourier-resolution-adjudication.md): audit aud_XSXxC0foQv completed three reviewers, fourth empty-output failure;16 findings accepted/remediated and three rejected with source/test evidence.

Kaggle kernel version1 completed and released its execution allocation; free GPU quota29.68h remained at collection. No new Colab session, purchase, model weights, raw image publication, external messages, primary manuscript/Figure1 or frozen journal changes.

## Remaining scientific question

The measurement procedure is more discriminating, but the cause of the native-reference discrepancy is not fully isolated. The [completed same-pose precision intervention](2026-12-04-native-precision-results.md) compared FP32 rendering/loss, FP32 rendering with double-precision loss, and double-precision native rendering/loss on six fixed exposed failing identities plus two passing controls. All24 records completed; none of the six failures was rescued under the fixed checks. This does not replace the completed verdict or establish a unique cause. A matched learning experiment remains conditional on reliable controls and an independently frozen training comparison.
