# Same-pose precision intervention

All24 arithmetic-arm records completed and were independently verified on private Kaggle GPU0. **Switching to double-precision loss or native rendering did not rescue any of the six selected failing cases under the frozen criteria.** Both passing controls remained valid in all arms. All eight FP32 diagnoses and their gradient vectors reproduced exactly from the preceding study, on a different physical T4. No Fourier renderer change, neural training or learning-improvement result follows from this experiment.

The [frozen protocol](../plans/2026-12-04-native-precision.md) and [eight-case roster](../plans/2026-12-04-native-precision.json) select one example of each native failure category plus one passing control from each exposed CT. Selection is post hoc diagnostic development. Every arm shares the exact original native500 FP32 target SHA, camera/density/pose constants, sigma and eight FD steps. The full64 arm promotes those fixed FP32 constants; it does not improve calibration or input geometry. Actual theta, pose, prediction and objective dtypes were verified on all99 function calls per arm.

| Selected exposed case | FP32 renderer / FP32 objective | FP32 renderer / FP64 objective | FP64 renderer / FP64 objective |
|---|---|---|---|
| Pelvis: FD unresolved, sigma2 | FD unresolved | FD unresolved | FD unresolved |
| Pelvis: one-sided unresolved, sigma2 | One-sided unresolved | One-sided unresolved | One-sided unresolved |
| Pelvis: autograd mismatch, sigma8 | Autograd mismatch | Autograd mismatch | Autograd mismatch |
| Pelvis: passing control, sigma8 | Passed | Passed | Passed |
| Femur: FD unresolved, sigma8 | FD unresolved | FD unresolved | FD unresolved |
| Femur: one-sided unresolved, sigma8 | One-sided unresolved | One-sided unresolved | Autograd mismatch |
| Femur: autograd mismatch, sigma8 | Autograd mismatch | Autograd mismatch | Autograd mismatch |
| Femur: passing control, sigma8 | Passed | Passed | Passed |

![Fixed-case precision comparison with explicit legend](../../outputs/native-precision-20261204/native-precision.png)

The labels describe numerical checks, not registration accuracy. An autograd-mismatch label means disagreement with at least one selected finite secant under the declared bounds; it does not prove a defective backward implementation. The experiment retains the same conservative FP32-derived resolution floor in all arms. It did not test smaller double-precision steps or a dtype-specific noise floor, and therefore does not rule out every precision effect. Raw smallest-step errors changed in both directions, with no uniform improvement: e.g. femur FD-unresolved rotation relative error0.212/0.204/0.186, and the pelvis mismatch example0.0074/0.0064/0.0110. The whole multi-step/one-sided/component checks still failed. These eight selected examples are not a population comparison.

## Verified execution

- Scientific source:c391ae3c02231e90b08c231ec263eb6374b50934; snapshot:5b2d761dc06ff404d7cef8004b158f59ca81a0b8;143 source blobs. Archive SHA2564888d522a77802338acac00fd67a290362dc5e0cec113e46d0ef7c5b9da48ac6.
- Private Kaggle version1, actual GPU0 UUID GPU-dd94faf9-88b6-2869-a18e-1506f40bc1db, T4; allocated GPU1 unused. Comparisons are paired on this physical GPU; no cross-device timing comparison with previous studies.
- Controller119.172s, preparation plus diagnostic181.127s. DeepFluoro worker58.683s, sampled GPU peak2,388,656,128bytes and tree RSS2,715,062,272bytes; Femur worker56.426s, sampled GPU peak5,702,156,288bytes and tree RSS5,131,005,952bytes. Peaks include setup and all arithmetic arms, are sampled lower bounds, and tree RSS can double-count shared pages. These are diagnostic costs, not training benchmarks.
- Independent verification checked source Git blobs, retained archive, pinned inputs/upstream, protocol/panel, runtime and physical GPU, every raw assessment, all24 unique terminal identities, strict journals and exact targets/dtypes. [Machine-readable evidence](../evidence/2026-12-04-native-precision.json).
- [Complete numeric/source/log archive](../../outputs/native-precision-20261204/final-evidence.zip):666,535bytes, SHA256f2f3870aeaf8f8d663d990c34d10759855e1e86004021dfdefc3592b6655bb01.
- All245 local tests passed; code CI passed Python3.10–3.13. This continuation implements the same-pose precision intervention recommended by accepted finding f4 in aud_XSXxC0foQv / adj-UFONyW-y55fLsJnI, within the same logical resolution change. No second external panel was run. Five added tests cover actual double native gradients, silent cast rejection, frozen matrix validation and raw target/assessment/roster checks.

Kernel version1 completed; free GPU quota29.62h remained at collection. No neural updates, independent anatomies, acquired-view evaluation, purchases, patient-image publication, external messages, primary manuscript/Figure1 or frozen journal changes.

## Implication

The independent confirmation and this precision intervention do not support starting a quality-preserving Fourier loss training comparison yet. The validation procedure now exposes specific unresolved cases and reproducible raw evidence, while a blanket precision change has failed as a remedy under the existing checks. A subsequent numerical investigation should localize the native sampling/interpolation and normalization/NCC derivative path with separately validated local step/noise scales. Any changed verification criterion or renderer objective requires a new pre-outcome protocol; the completed failures remain unchanged. A learning benefit still requires matched native-full, native-curriculum and Fourier-curriculum training and acquired-view evaluation after reliable controls.
