# Native derivative localization at fixed poses

**The six selected native group failures depend on the finite-difference probe range.** All eight cases pass the grouped native check with the separately frozen local FP64 recipe; only two pass with the original recipe. Holding the FP64 assessment floor fixed still changes those six failures to passes when the step range shrinks. The reference loss and gradient are unchanged. This establishes finite-scale sensitivity in these exposed diagnostic cases, not a corrected renderer, useful optimization steps or improved neural learning.

All 32 arm records completed on a Colab T4 through the CLI on 4 December 2026 and were independently verified. No neural updates were performed. The [protocol](../plans/2026-12-04-native-localization.md), [eight fixed cases](../plans/2026-12-04-native-precision.json), and [historical reference and budget](../plans/2026-12-04-native-localization-reference.json) were frozen before new CT outcomes. The cases comprise one example of each previously observed failure category and one passing control from each of two already exposed CTs. They are selected development examples, not eight independent anatomies.

Execution deviation: the frozen text specifies Kaggle. Before CT execution, unavailable Kaggle allocation prompted a move to an available Colab T4 through the CLI. The scientific source, T4/device restriction, settings and inputs were unchanged; the actual Colab wrapper was hashed before execution and is retained with the verification tools (SHA256 b4db191805ef5a8c6d45a23882714d86b2045ea4c7d08ab7ccc1e6b40f245a5f). The frozen protocol was not rewritten after outcomes. No cross-provider timing advantage is inferred.

![Native derivative readouts across probe ranges and assessment floors, with coordinate counts and legend](../../outputs/native-localization-20261204/native-localization.png)

The first four columns reassess two raw native sweeps under both declared floors; they do not represent four independently sampled experiments. P denotes the grouped check. The coordinate count uses the arm's own frozen per-coordinate rules. MSE and image-only NCC test different scalar projections; they cannot identify a unique defective component by themselves.

| Diagnostic arm | Pelvis: group pass / all six consistent | Femur: group pass / all six consistent | Overall: group pass / all six consistent |
|---|---|---|---|
| Original native FP64, original steps and FP32 floor |1/4 /1/4 |1/4 /0/4 |2/8 /1/8 |
| Native FP64, local steps and FP64 floor |4/4 /3/4 |4/4 /2/4 |8/8 /5/8 |
| Native FP64 with normalized MSE, local recipe |4/4 /3/4 |4/4 /4/4 |8/8 /7/8 |
| Fixed image, six image-basis NCC directions, local recipe |4/4 /2/4 |4/4 /4/4 |8/8 /6/8 |

The original pose step sweep is 2.5e-5 to 3.2e-3 rad and 0.0025 to 0.32 mm; the local sweep is exactly 1/100 of it. Both use eight doubling pairs and the first FD-only three-step plateau. The image-basis sweep is dimensionless, 2.5e-7 to 3.2e-5. Native 500-sample geometry, density, contrast, blur, fixed matrices and original FP32 target SHA are preserved. The local pipeline promotes the fixed constants to FP64; it does not improve the underlying calibration. Native NCC/geodesic training was not changed.

## What the crossed checks establish

All eight historical full64 reference states, nominal losses and gradient vectors reproduced exactly on a different physical T4. Within each new reference/local pair the nominal loss and gradient are also exactly equal. The frozen interpretation table gives the following counts, retaining every category:

| Interpretation | Pelvis | Femur | Overall |
|---|---|---|---|
| Both native group checks consistent at their declared scales |1 |1 |2 |
| Step-range sensitivity at fixed FP64 floor |3 |3 |6 |
| Floor-policy sensitivity already present at original steps |0 |0 |0 |
| Step-range sensitivity at FP32 floor, without an earlier category applying |0 |0 |0 |
| Joint or unresolved sensitivity |0 |0 |0 |
| Uninterpretable historical replay |0 |0 |0 |
| Uninterpretable invalid or unstable evidence |0 |0 |0 |

These are descriptive categories, not a population test or proof of a particular curvature mechanism. Smaller local secants can agree with autograd even when larger useful-scale secants do not. Analytic smooth, kink, cancellation and corrupted-backward controls demonstrate that distinction rather than assuming it.

## Remaining coordinate discrepancies

The stricter per-coordinate readout prevents the8/8 group result from becoming an all-coordinate claim. The following three native local cases retain an unresolved second rotation coordinate (index 1 in the declared left-SE(3) increment):

- Pelvis, previously selected for autograd mismatch: all three local selected steps have resolved signal, but fail one-sided consistency and autograd agreement. The same case remains coordinate-inconsistent under pose-MSE; its image-basis NCC arm passes all six directions.
- Femur, previously FD-unresolved: all three signals and one-sided checks resolve; autograd agreement fails at the second and third selected steps.
- Femur, previously one-sided-unresolved: autograd agrees at all three selected steps; the third one-sided check remains inconsistent.

The two femur cases pass all six pose-MSE coordinates. This narrows the next investigation to matched pose-induced image tangents and the composed scalar loss, but does not prove that NCC or interpolation is defective. Image-basis directions differ from pose-induced directions. A group pass can hide a weak-coordinate discrepancy, and arbitrary image-basis triplets have no physical rotation/translation interpretation.

## Execution and verification

- Scientific source: 92b91a97ecde4cc0a59d9200ef8a8b11bec563d9; execution snapshot: 9944adb54bab02a800da2b51c0808b59aa402bc0; 149 exact Git source blobs. Source archive SHA256:  e29379586d7914d66d6beeb3298da476a857ea677d80ed06f3cc94c33905b952.
- One Colab T4, GPU 0 UUID GPU-3b4da7f0-db7e-f117-d7cd-43f75bed7678, driver 580.82.07. Torch 2.14.1+cu130, DiffDRR 0.6.1, NumPy 2.4.6, timm 1.0.31. Explicit warn-only deterministic controls and two Torch threads; no universal determinism claim.
- Controller 145.111s; preparation plus diagnostic 215.045s. DeepFluoro worker 69.105s, sampled process-GPU peak 2,388,656,128 bytes and tree RSS 5,364,236,288 bytes. Femur worker 70.552s, sampled process-GPU peak 5,702,156,288 bytes and tree RSS 5,452,312,576 bytes. Sampled peaks can miss transients; tree RSS can double-count shared pages. These are diagnostic costs, not training speed measurements.
- Independent verification reconstructed every raw assessment, crossed floor readout, per-coordinate report and frozen interpretation; checked 24 analytic controls per worker, all 32 unique terminal/journal identities, original targets, poses, input/upstream digests, actual runtime/GPU and source imports at startup/end. Each arm records 99 actual dtype calls and first-call parameter-dependent forward-operation precision tracing through aliases/in-place pose construction. This witness covers forward arithmetic, not every backward intermediate.
- The local verifier initially encountered Windows CRLF bytes when checking an executed LF reference hash. It now executes the extra validator against the independently hashed, retained source blobs; neither raw evidence nor hashes were normalized. [Machine-readable results](../evidence/2026-12-04-native-localization.json).
- [Complete numeric/source/log archive](../../outputs/native-localization-20261204/final-evidence.zip): 834,443 bytes, SHA256: 58cb6c0dfe28fa659be10e4c669afb7fc3569703a15f947600b02765eea845cd. [Verification tools](../../outputs/native-localization-20261204/verification-tools.zip) reproduce the analysis from the repository root.
- The full 257-test local suite passed. Code CI passed Python 3.10–3.13 after a test-only rounding portability correction; verdicts, selections and flags remain exact. [Source-review adjudication](2026-12-04-native-localization-adjudication.md): aud_G45hmH8o3m, three completed reviewers and one failed output; adj-bm_ofRDrOEdc7Lbn accepts 23 findings and rejects one invalid-URL claim. Corrections preceded CT outcomes; no second panel was run.

Gemini's interrupted attempt inspected the merged evidence and pending localization plan/tests; no new persisted implementation, commit or GPU result was found. This continuation completed that selected exp49 task. Kaggle versions 1 and 2 were cancelled while queued, each visibly after 0 seconds. Version 1's alias witness was repaired before outcomes; version 2's unchanged scientific source moved to available Colab. Both submitted sources, wrappers and all 32 not-run identities per version remain in the [cancelled-attempt record](../../outputs/native-localization-20261204/cancelled-attempts.json) and linked archives. Colab was released after collection: no active assignments, 0.00 units/hr, 72.80 existing units remaining versus 72.95 before allocation. No purchases, new anatomy, acquired-view evaluation, patient pixels/model weights published, external messages, primary manuscript/Figure 1 or frozen journal changes.

## Consequence for the learning investigation

The earlier native failures cannot support a blanket claim of defective autograd: finite probe range explains the grouped disagreement for all six selected failures at the declared FP64 floor. Their old diagnoses remain unchanged. The native local check still has three coordinate-level exceptions, and this experiment tests neither Fourier gradients nor learning quality. It therefore does not qualify a Fourier loss replacement for training.

The next useful diagnostic should compare the native image Jacobian and NCC pullback along the **same pose-induced tangent** on these three identified cases, keeping the already passing cases as controls. A separate, pre-outcome confirmation panel must then qualify the complete Fourier/native objective on additional frozen pose draws. Only after those controls are reliable should the matched native-full, native-curriculum and Fourier-curriculum learning comparison assess equal-update and equal-wall-time behavior followed by acquired-view evaluation. No positive learning result is claimed here.
