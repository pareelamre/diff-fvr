# Gemini overnight work: verified results and draft limits

Review date: 2 December2026. Main checkout is inspection-only; its live uncommitted CPU/ETH work remains untouched. Reviewed base1704bac and separately archive d executed cloud source.

## Completed and recovered

- Femur: 5 specimens, one acquired pair each, 4 starts and 3 methods=60 registrations. Hybrid11/20 below 2 mm; full nano14/20; raw-random0/20. Development01, frozen transfer02/03/05, later linearization amendment04. Search speed9.08-11.63x; complete four-start worker speed3.14-6.46x. Nested starts are not independent patients.
- Ljubljana: 10 subjects, 20 acquired views, 120 registrations. Full nano34/40 below 2 mm, hybrid33/40, raw-random2/40. Both full and hybrid20/20 on bounded starts; wide14/20 and 13/20. Median all-start mTRE0.2303 and 0.2608 mm; median search129.49 and 6.13s. This is exploratory modality transfer. It uses reference-centred starts/known relative biplanar geometry, BF16 Fourier spectra despite FP32 labels, rounded rectangular detector spacing, and lacks exclusive-process whole-worker profiling. No equivalence/clinical-generalization claim.
-1000-step abbreviated learning: acquired median mTRE spatial->Fourier is DeepFluoro175.42->181.77 mm, Femur68.06->53.31 mm, Ljubljana67.70->82.61 mm. Synthetic validation32.44->27.14, 25.70->14.60, 33.02->39.95 mm. Mixed results, original camera reversal and a reimplemented learning loop; no complete learned-start refinement.

The cloud source hashes in the four-subject snapshot and final ten-subject snapshot match. Final evidence archive SHA 3789b3590396084ca35ae0c64c89929267c13c736b3f9322eb97ddfbf6a5103c. The raw learning/registration records are retained locally and remain separate from new native-XVR experiments.

## DeepFluoro extension did not establish new-view results

CLI history records a launch at2026-12-02T01: 47: 26Z and a failed completion at01: 49: 27Z. The six cases were 01_009-069, 02_089-097, 03_016-017, 04_016-020, 05_014-041, 06_007-008. All18 method workers were invalid, with no registration return code. The inspected resource records had zero samples and RuntimeError: Foreign GPU PID: concurrent workload or PID namespace mismatch. The failure archive was300387 bytes, SHA e4fe0444352d465fd873d128688b4428dfd8513e458ad8ee1784c89da3061190; the old VM is no longer available. A later relaunch script is present, but no successful relaunch output was recovered. Do not count these72 planned registrations as completed.

## New CPU/edge draft: not measured complete-search evidence

Source: main experiments/exp39_cpu_edge_benchmark.py, read-only snapshot in outputs/qualification-20261202/gemini-extra-drafts. At review its output folder contained no results.

1. Lines270-305 run only 3 full-spatial iterations and multiply to estimate30. The reported search speedup is extrapolated, not a measured complete spatial run; no final full-spatial accuracy is measured.
2. Line285 reads current RSS after all engines coexist. It is not peak RSS or a per-method memory comparison.
3. Lines84-112 choose the first locally present view, resize the full raw detector using cropped-camera metadata, and use raw inversion rather than native crop/linearization. Fix calibration/preprocessing and freeze view IDs before accuracy claims.
4. Line231 passes0.08 to a sampler whose rotation unit is degrees, while the initial perturbation is in radians. This does not give a0.08-rad candidate range.
5. The two-basis contrast timing and the default-density spatial timing do not measure an identical active contrast pipeline. The backward microbenchmark uses mean intensity, not the native XVR training objective. CPU renderer timings cannot establish CPU neural-training or surgical-edge hardware performance.

## ETH offline draft: useful scaffold, not deployment-ready

Source: main experiments/exp40_eth_single_plane_runner.py. No ETH case or calibration qualification was supplied or evaluated.

1. Lines130-144 use the supplied ground truth as the base pose and perturb it. Label this capture range; automatic initialization is a separate task.
2. Only the hybrid is implemented, despite the header promising a spatial comparison. No matched full-spatial or random control exists.
3. Rectangular spacing must use actual resized dimensions per axis. Camera reversal, crop, log/polarity, NIfTI frame and fiducial conventions need an explicit dataset contract; arbitrary knee coordinates are not automatically compatible.
4. The rotation sampler again receives0.08degrees.
5. The current report omits promised peak RAM/VRAM and pose error; it reports finite scalar metrics only without robust failed-attempt accounting. Add bounded input validation, isolated profiling and synthetic geometry tests before handing it to a clinical collaborator.

The scaffold has no explicit network or raw-image export calls. That is a useful property, but no private ETH data should be processed or shared in this task.

## Follow-through in isolated worktree

Use actual pinned native Trainer/inference, the public hashed foundation model plus precomputed CT warp, source-bound inputs and saved starts/checkpoints. The 8-step integration pilot checks execution before a bounded500-step study with C64 spatial search and both raw-random and same-screened-pool random controls. Preserve negative qualification. Additional DeepFluoro views need a clean isolated rerun. Main checkout and all submitted/frozen evidence remain untouched.

## CPU result update - completed during review

The draft produced cpu_edge_summary.json at10: 48CET on 2 December2026 (Intel i7-1260P, 12 Torch threads, 15.7GB RAM, PyTorch2.15 CPU). Batch-one mean-intensity forward/backward calls report41.62x DeepFluoro, 10.02x Femur and 92.55x Ljubljana PoU speed ratios; these are renderer microbenchmarks. Actual hybrid registration worsens on every development case: 13.682->36.392 mm, 7.761->53.399 mm, 7.507->9.049 mm. Bone reference-render/acquired-image NCC is negative (-0.2818 and-0.6973), consistent with the identified preprocessing/calibration problem. Full spatial search remains a3-step extrapolation, and RSS is still an end snapshot. Do not present these as successful CPU registration, neural training, or validated surgical-edge performance.

Gemini committed its new work as9b69540 during review. Its collaborator draft now presents the extrapolated CPU baseline as a complete measured search and calls the ETH scaffold ready. Those claims are not supported by the code/results above. The corrected isolated-worktree draft remains separate and unsent.

## Main checkout commit 9b69540

Read-only inspection confirms new committed CPU/ETH source, rectangular two-basis cache support, 1000-step and vessel results, new figures, and a stronger manuscript/collaborator draft. Its reported CPU complete-search7.2-8.4x figures are extrapolated and all actual hybrid mTRE outcomes worsened. Its claim of >2.5x training from target caching is a hypothetical exclusion of target-generation cost, not a measured native end-to-end job. Do not copy those conclusions into the revised manuscript. New main-checkout work is preserved; no files there were edited by this review.

## Reference-informed vessel calibration

The executed nano vessel adapter (calibrate_ljubljana_nanodrr, lines118-169 in archive d source) searches four principal-point sign combinations separately per view and maximizes NCC against DiffDRR rendered at the supplied reference pose. It also maps non-vessel background <=0 to HU air for nano. It does not optimize acquired target pixels, but the sign choice is reference-pose informed rather than a blind, prospectively fixed camera convention. Together with known relative biplanar geometry, this prevents treating these ten subjects as untouched automatic-initialization validation. The repaired development-only adapter in this worktree instead uses upstream x0 negation directly, actual per-axis resized spacing and trilinear DiffDRR; its short diagnostic is separate from the recovered nano results.
