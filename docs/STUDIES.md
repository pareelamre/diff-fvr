# Studies

Every study behind this repository, newest first. The [README](../README.md#results) has the short version. Plans were written before the runs and are in [plans](plans/).

## January 2027

| Study | Finding | Record |
|---|---|---|
| Speed against DiffDRR (exp82) | The search takes 41 (full) and 19 times (short) as long with DiffDRR at 500 samples per ray, and 5.7 and 2.9 times at fast settings. All searches ended below 2 mm. | [plan and results](plans/2027-01-02-exp82-diffdrr-speed.md) |
| Instruments in the X-ray (exp81) | Not solved: 5 of 52 practice pairs with simulated wires and tools, 51 without. Two remedies together give 41, below the limit set before. | [results](../outputs/refinement-budget-20261205/instruments/README.md) |

## December 2026

| Study | Finding | Record |
|---|---|---|
| Pelvis and femur from predicted poses (exp67, exp71) | 180 starts on nine specimens: Fourier-first search 166 below 2 mm, spatial search 96. Femur04 repeated with the right X-ray conversion. | [results](../outputs/refinement-budget-20261205/femur04-repeat/README.md) |
| Reference pose of Femur04 (exp76) | All three planned tests point to the archived reference pose as the likely cause of a common shift of about 2 mm. The published counts stay as they are. | [results](../outputs/refinement-budget-20261205/reference-check/README.md) |
| Speed against NanoDRR with fast settings (exp78, speed check) | With the CT at half resolution and 64 samples per ray, NanoDRR is as fast as PoU-FVR in the search (0.92 to 1.03 times its time, 14 pairs), and faster with setup. | [plan and results](plans/2026-12-31-exp78-speed-check.md) |
| Shorter search on new pelvis X-rays (exp75) | 143 of 143 pairs with the full and the short search; 9.0 against 3.3 s. The advantage over NanoDRR with 500 samples per ray falls from 3.1 to 2.0 times; with fast settings there is none (exp78 above). | [results](../outputs/refinement-budget-20261205/new-xrays/README.md) |
| XVR training times (exp77) | Nine specimens timed without PyTorch's reproducibility mode: PoU-FVR in the image loss makes training 1.52 (500 updates) and 1.62 times (2000) faster. | [results](../outputs/refinement-budget-20261205/training-times/README.md) |
| Training without the image loss (exp68) | 53 of 91 views, the same as with PoU-FVR in the image loss. The image loss was not shown to be needed. | [results](../outputs/refinement-budget-20261205/femur04-repeat/final/exp68/report.md) |
| Training images from PoU-FVR (exp70) | Three CTs, 2000 updates: Fourier images did no better than NanoDRR's. | [results](../outputs/refinement-budget-20261205/three-patients-2000-training-images/README.md) |
| Checks of the registration function | Reproduces the archived results of four real pairs within 0.2 mm. | [results](../outputs/registration-tool-20261229/README.md) |

## Earlier studies

**Training times in this table are too favourable.** These training runs used PyTorch's reproducibility mode, which slows XVR's own renderer about eight times. Use exp77 above instead; the [correction](evidence/README.md) lists the affected files.

| Study | Scope and finding | Reproducible record |
|---|---|---|
| Frozen journal replication | Six methods, six cadaveric pelvic development specimens, four shared starts: 144 registrations. Accuracy and resource comparisons have separate cohort/timing boundaries. | [Device-stratified analysis](JOURNAL_SESSION_ANALYSIS.md), [protocol](JOURNAL_REPLICATION.md), [results](../outputs/journal_j34/) |
| EMBC registration studies | Additional acquired-view pelvic pairs, femur transfer and repaired vessel evaluation. Screening reduces execution cost with a capture-range tradeoff; new views do not add pelvic anatomies. | [Registration tradeoffs](evidence/2026-12-03-tradeoff-summary.json), [vessel cohort](evidence/2026-12-02-ljubljana-repaired.json) |
| Fourier learning qualification | Local FP64 diagnostics identify probe-range sensitivity in six selected native group failures:8/8 local group checks pass, while only5/8 resolve all six coordinates. This explains part of the verification discrepancy; a quality-preserving Fourier-loss learning improvement remains unestablished. Fourier-input augmentation did not improve acquired-view initialization in its pilot. | [Derivative controls](evidence/2026-12-03-derivative-controls.json), [input-augmentation results](reviews/2026-12-03-learning-input-results.md), [frequency diagnostic](reviews/2026-12-04-fourier-frequency-results.md), [independent resolution study](reviews/2026-12-04-fourier-resolution-results.md), [precision intervention](reviews/2026-12-04-native-precision-results.md), [localization results and figure](reviews/2026-12-04-native-localization-results.md) |
| Default-CUDA contrast caching | Ten 500-update jobs on two development CTs: 3.8–11.0% lower setup-inclusive complete-loop time, but prediction-preservation criteria and native-repeat stability failed. That study did not establish a quality-preserving learning gain. | [Complete results and graph](reviews/2026-12-04-native-cache-results.md), [evidence](evidence/2026-12-04-native-cache.json) |
| Controlled native follow-up | Six 500-update jobs on two exposed CTs, one predefined seed: native repeats and native/cache model weights, metric/input streams and evaluations match exactly. Setup-plus-loop savings 5.7% / 7.2%; the original two-seed criterion remains untested. This is native contrast preprocessing; Fourier-loss qualification is unchanged. | [Measured result and limits](reviews/2026-12-04-native-repro-results.md), [evidence](evidence/2026-12-04-native-repro.json) |
| Fourier training-loss speed pilot | Paired 32-update runs on two exposed CTs: Fourier2 (2×2×2 blocks) steady steps were 1.86x faster than cached native XVR on pelvis and 2.04x faster than uncached native XVR on femur. Median setup-plus-loop savings were 20.1% / 14.8%. Fourier prediction variability and failed femur configurations prevented a quality-preserving training claim and 500-update admission. | [Results, graph and failures](reviews/2026-12-05-fourier-training-speed-results.md), [raw evidence](evidence/2026-12-04-fourier-training-speed.json), [separate allocator recovery](evidence/2026-12-05-fourier-training-allocator-probe.json) |
| Allocator-controlled 500-update Fourier comparison | Eight complete main runs on two exposed CTs, with cached native controls and cold compilation caches throughout: Fourier2 reduced setup-inclusive training time by **42.7% on pelvis and 41.6% on femur** (1.745× / 1.712×). Native repeats match exactly; Fourier median errors improved, but per-view regressions and repeat variability prevent a general quality-preservation or faster-convergence claim. | [Complete results and learning curves](reviews/2026-12-05-fourier-500-results.md), [verified evidence](evidence/2026-12-05-fourier-500-comparison.json), [frozen protocol](plans/2026-12-05-fourier-500-comparison.md) |

The J34 PoU-FVR–NanoDRR hybrid showed lower timing costs within matched physical-GPU cohorts, without a general memory reduction. Complete job time includes startup, preparation, warm-up and multiple registrations; it is not single-image latency. See the linked analysis for all methods, failures, memory peaks and descriptive comparisons.

The retired [synthetic endoscopy pilot](endoscopy/ARCHIVE_STATUS.md) is archived with known numerical/provenance defects. Its historical no-go decision is retained, but its quantitative comparisons are not validated. Source and tests are preserved as non-executable text outside the supported package. Earlier benchmark tables remain in [historical results](../benchmarks/historical-results.md), with their original limitations; they do not supersede corrected measurements.

The active EMBC manuscript is maintained in the separate [manuscript repository](https://github.com/pareelamre/diff-fvr-embc2027-paper), which requires collaborator access. The local [paper directory](../paper/README.md) contains historical drafts and export material, not the authoritative Overleaf source.

## Branches

`main` is the integration branch. Topic branches are deleted after they are merged; a few older ones remain. [The consolidation record](reviews/2026-12-04-branch-consolidation.md) lists those of December 2026 and before.
