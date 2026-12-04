# Fourier inputs with native spatial supervision: completed development pilot

Protocol: docs/plans/2026-12-03-learning-input-augmentation.md. Executed source b426780; primary numerical record docs/evidence/2026-12-03-learning-inputs.json. Source review aud_fsZoBiZAPR, adjudication adj-q2L4J8N9NPPkfdjI.

All four 100-update arms completed on physical T4 GPU-7f5fb938-0984-7793-a6e0-8644dccb9f79. Both arms use the same whole-body foundation, patient-specific warp, initial weights, sampled poses, contrasts, spatial supervision and final RNG state. The mixed arm replaces exactly half the network inputs with detached Fourier renders; it does not replace the differentiable spatial loss. Actual Trainer hooks verified all 100 target, prediction, model-input and loss calls per arm. There are two exposed development specimens, one seed and four acquired views per specimen; these are initialization measurements before spatial refinement.

| Development specimen | Acquired initialization median mTRE, native / mixed (mm) | Synthetic validation median mTRE, native / mixed (mm) | Whole arm, native / mixed (s) |
|---|---:|---:|---:|
| DeepFluoro01 | 18.37 / 25.43 | 37.44 / 35.91 | 46.50 / 49.64 |
| Femur01 | 78.39 / 125.64 | 67.33 / 79.09 | 60.55 / 67.39 |

Synthetic validation uses 32 fixed native renders per specimen, disjoint from training draws. The primary median includes native-visible poses; all per-pose errors, visibility and rotation/translation errors are retained. The Fourier image-fidelity and orientation sanity checks passed for both anatomies. High image agreement did not establish useful acquired-view augmentation.

This half-Fourier-input configuration worsened acquired-view median initialization error on both specimens. Pelvic synthetic validation improved slightly, without transferring to the acquired images. The experiment provides no demonstrated deep learning improvement and does not test a Fourier replacement training loss. It does not show that all Fourier input augmentation is ineffective, reproduce published XVR convergence, or establish clinical/generalization performance. No acquired outcomes selected the anatomy, seed, renderer settings or training schedule.

Whole-arm time includes setup, validation, checkpointing and acquired inference. Fourier setup took 5.39 s on pelvis and 10.74 s on femur. Native/mixed median step times were 0.356/0.385 s and 0.458/0.470 s. Timings include synchronization, stream replay and diagnostic assertions; native ran first, so warmup/cache effects and differing replay work confound training-only totals. The slightly lower mixed training-only sums are not evidence of faster rendering or end-to-end training. External process reports preserve complete setup-inclusive GPU/RSS peaks and actual GPU identity.

## Attempts and preserved failures

- Initial integration: both native arms failed before update 1 due to an incorrect DiffDRR attribute in a geometry check; dependent mixed arms were retained as failed.
- Second integration: all four arms returned eight updates, but a CT-folder/accounting-variable collision prevented mixed-arm acquired inference. All 32 update rows and four checkpoints were preserved.
- Repaired integration: all four arms completed eight updates and acquired evaluation. Its measured-cost continuation estimate was 432.92 s, below the frozen 7200 s cap.
- Main comparison: all four arms completed 100 updates and all four acquired views each. No main-arm failures or deferred attempts. Across integrations and main runs, 464 returned update records are retained; they are not independent subjects.

The four numerical/log/source ZIPs are hash-bound in the evidence JSON and contain no dataset images or model weights. Twelve trained checkpoints from the completed training phases are retained privately. The original qualification failures, primary registration cohorts, submitted Array manuscript and frozen J34 measurements remain unchanged. No new outcome is promoted into the conference paper's primary contribution.
