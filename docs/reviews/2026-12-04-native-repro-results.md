# Controlled native-training repeatability and bounded cache result

Completed 4 December 2026 using Colab CLI on one physical T4. The separately frozen first-seed study completed six 500-update workers (3, 000 main updates) on two already exposed development CTs. Both independent native repeats and both native/cache pairs matched exactly. This establishes observed repeatability and prediction preservation within this execution envelope; it does not qualify a Fourier replacement training loss or reproduce published-XVR convergence.

## Measured result

| CT | Native setup + loop (s) | Cached setup + loop (s) | Native repeat (s) | Saving | Initialization median mTRE, all three arms (mm) |
|---|---:|---:|---:|---:|---:|
| deepfluoro | 530.07 | 499.83 | 531.52 | 5.70% | 39.44 |
| femur | 568.55 | 527.51 | 568.08 | 7.22% | 58.61 |

Setup includes model/volume/cache preparation within the timed worker region. Complete loop time includes all 500 updates, passive observers, hashes, overlap checks, journals and in-loop validation. Startup/source verification, final acquired evaluation and exports are additionally covered by external worker wall time: pelvis 544.72→514.38 s and femur 584.63→543.15 s. Whole bounded-phase elapsed time was 3327.83 s; its conservative estimate 6287.77 s plus 180 s finalization fit the 7200 s admission bound. These are descriptive paired timings with one predefined seed per CT, not a population speed estimate or statistical significance test.

Every full model tensor matched byte-for-byte, with max absolute parameter difference and relative L2 both 0. All 500 per-update metric dictionaries matched, as did target/model-input and pose/contrast streams, final RNG, fixed 32-pose validation images/poses and all four scheduled validation checkpoints (0, 100, 250, 500), plus all four acquired-view predicted poses/errors per CT. All acquired and synthetic error deltas were 0. The bounded 2% saving and original quality guards passed. observed_native_repeatability=true; observed_native_cache_parity=true; bounded_improvement_observed=true. The full two-seed improvement_demonstrated field remains null.

The absolute initialization errors remain large. This 500-update, batch 16, H=128, 500-sample resource-adapted experiment is not a converged-XVR accuracy result or evidence of clinical suitability. There are two exposed CTs and zero new independent anatomies. No acquired outcomes selected the seed, checkpoint, views or parameters.

## Execution and limitations

Source origin: bc59c4bd1c7bf00f4a6054777a6b8f9de58a4281; exact 125-file execution snapshot: 78b1a98eec3f318e882ec5bafebfb04a175f907d. The archived source uses exact origin Git LF blobs, independently checked file by file. Source archive SHA-256: 6f3d417419bc5365fa994a284a204db4b897b4235cef5a7b6fbc99079d621ec2. All phases share actual source/dependency/runtime, immutable input, protocol and physical GPU identities; profiler result digests and accepted attempts were independently rechecked.

GPU: Tesla T4, UUID GPU-642cfb74-07ce-7e9c-3d6b-e9b676a06ccb, driver 580.82.07. PyTorch 2.14.1+cu130, DiffDRR 0.6.1. Deterministic algorithms use warn_only=True, cuDNN deterministic=True/benchmark=False, TF32 disabled and CUBLAS_WORKSPACE_CONFIG=: 4096: 8. Strict deterministic 3D backward is unsupported; actual warnings and counts remain in the records. These jointly controlled settings restored observed repeatability here; the study does not isolate a single causal flag or establish cross-device determinism.

Sampled worker GPU peaks were 13.44 GiB for pelvis and approximately 14.14 GiB for femur; process-tree RSS peaks were approximately 3.20 / 4.95 GiB. Full per-worker timings, setup, synchronized step sums, GPU/RSS and warning counts are in the machine-readable evidence. Sampling can miss transient peaks; RSS can double-count shared pages. No memory-saving claim is made.

## Retained failures and pre-outcome amendments

Both original controlled qualification workers exhausted T4 memory in native deterministic scatter_add_ while projecting 32 validation poses, before training. The memory amendment groups only no-grad validation projection into batches of 8; all 32 poses/images remain, and actual-data8-versus4 image/mask/visibility equality is mandatory. Batch16 training, renderer/loss/optimizer, H=128, 500 samples, quality limits and acquired rosters are unchanged.

The revised source then passed qualification and four8-update integrations, but the original ten-job/two-seed schedule estimate 10507.20 s exceeded 7200 s. All ten deferrals are retained. The final protocol separately froze the original first seed 20261203 with both native/cache pairs and both native repeats as a six-job schedule. Fresh source-matched qualification and integration passed before500-update execution. Earlier default-CUDA cache results and their failed quality/native-repeat guards remain unchanged; timings are not compared across runtime modes or physical GPUs.

The complete new history contains two failed qualification attempts, two successful qualification/integration versions, and six final500-update jobs: 20 worker attempts, 18 accepted, two failed; 3, 064 controlled training updates including both short integrations. Repeated workers are not independent patients.

## Reproducibility and durable state

- [Frozen bounded protocol](../plans/2026-12-04-native-reproducibility-bounded.md), [memory amendment](../plans/2026-12-04-native-reproducibility-memory.md), [original controlled plan](../plans/2026-12-04-native-reproducibility.md).
- [Machine-readable evidence](../evidence/2026-12-04-native-repro.json).
- [Final numeric/log/source archive](../../outputs/native-repro-20261204/final-evidence.zip): 2, 881, 070 bytes; SHA256 a2b304b23ad7c6e55324b5a6fd2c6b4b641fef8c853b494d88b36c216b636528.
- [Initial failures](../../outputs/native-repro-20261204/initial-evidence.zip), [revised pilot and ten deferrals](../../outputs/native-repro-20261204/revised-pilot-evidence.zip), [operator probe](../../outputs/native-repro-20261204/operator-evidence.zip).
- Four prior pilot and ten final pilot/main checkpoints remain outside Git. Every private checkpoint digest was checked against its public summary; private weights and raw images are absent from public result archives.
- Local 206-test suite and four-version Python 3.10–3.13 clean CI passed for source bc59c4b. Deep review aud_LVixPJSAlS returned three usable reviewers and one failure; all 23 findings were adjudicated in adj-b_ieHVsi8tQsK-5i. See [the disposition record](2026-12-04-native-repro-adjudication.md). No second audit was run for the same logical study.
- [PR2](https://github.com/pareelamre/diff-fvr/pull/2) records integration. The owned runtime was stopped after verified public/private collection. No purchases, emails, journal-portal changes or primary manuscript/Figure 1 edits were made.

The next scientific evidence would require additional seeds and independent anatomy, followed by convergence-level validation before a broader learning claim. The measured gain here comes from caching native contrast preprocessing. Fourier gradient qualification and the main registration manuscript remain separate.
