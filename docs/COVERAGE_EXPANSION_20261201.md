# Acquired-image coverage expansion — 1 December 2026

Status: GPU evaluation blocked by allocation availability; source qualification and development diagnostics completed as described below. This record extends the submitted J34 evidence; it does not replace its manuscript, measurements or conclusions.

## Frozen scope and inputs

The journal baseline is measured source `cba875ae3a87859cbd9d2ce7d27265dcdbbefde0`, preserved under `outputs/journal_j34`. Development diagnostics use base `6968f16eed10e762098d3075c467f2386bd81f99` plus explicitly recorded executable-source snapshots on `codex/coverage-expansion-20261130`. External evaluation requires a clean committed source identity, a matching protocol/input freeze and qualified full GPU pilot; none has been run.

Public inputs are fixed to Hugging Face `eigenvivek/xvr-data` revision `7a46053ffba5cd3e10779b27cb0d010d0c06178b`. The owning acquisition records are `outputs/coverage-20261130/acquisition-v4/{catalog,roster,selected-file-hashes}.json`. Acquisition v1 omitted nonnumeric Ljubljana view names; v2 was interrupted; v3 corrected their inventory. V4 adds upstream Git-blob verification, with the same 23 bone case identities, camera metadata and selection seeds as v1. Existing files are reused only after size and source LFS SHA-256 or Git-blob SHA-1 verification; every selected raw input has a saved SHA-256. These three acquisition records are independently SHA-256 pinned in source. Raw images and volumes remain outside the journal checkout.

| Data | Actual inventory | Evaluation role |
|---|---:|---|
| DeepFluoro | 366 views, six specimens | Previously exposed development anatomies; broader acquired views |
| Femur | 49 views, five specimens | Subject01 adapter development; subjects02–05 reserved external evaluation |
| Ljubljana | 20 view metadata files, ten subjects | Inventory only; DSA modality and predominantly rectangular detectors require separate qualification |

The [Femur primary paper](https://arxiv.org/abs/2506.13292) describes five cadaveric specimens with real X-rays, poses and CT scans. Its reported mRPD is not the present world-frame mTRE, so its accuracy number is not a direct comparator. Dataset-specific licenses are preserved: DeepFluoro CC BY-NC 4.0; Femur and Ljubljana CC BY-NC-ND 4.0. Only internal research processing and numerical artifacts are used; no raw-data redistribution is performed.

## Outcome-independent roster

The new selector reads only rigid camera metadata. It selects a maximum-separation anchor and distinct pairs nearest one-third and two-thirds of that separation for each DeepFluoro specimen. It selects one maximum-separation pair per Femur specimen. Finite SE(3), square-pixel geometry, bounded inputs and safe paths are validated before registration. A synthetic detector test verifies the optical-axis convention with a nonzero principal point and rotated camera.

Four DeepFluoro views are excluded prospectively using the [pinned upstream evaluator](https://github.com/eigenvivek/xvr/blob/e5d135ca1aa3deb8eb4989dbbbd12d8277128b6c/experiments/evaluate.py): subject01 003/050 and subject04 002/004. The submitted subject01 pair includes 003; that historical result remains intact and requires a disclosed sensitivity caveat. The other five maximum-separation anchors reproduce the already measured pairs.

`bounded-batch-plan.json` freezes the extension at 13 new DeepFluoro pairs (22 additional distinct acquired views relative to the original pairs) plus four external Femur pairs. This is 51 isolated workers and 204 planned registrations. The five already measured anchors are retained in the roster for traceability and excluded from this batch. The separate Femur01 pilot adds three workers and 12 full-budget starts if it qualifies. Additional views are not additional independent anatomies; repeated starts are not patients.

**Qualification exception:** upstream XVR documents Femur subject04 as already linearized. The generic bone intensity loader is consequently blocked for its planned 08–21 pair. The original batch plan is retained as a plan, not an executable qualified batch or completed result. It needs a separately qualified adapter/prospective protocol amendment before that case can run. No final external specimen outcome has been computed.

## Comparisons and measurement

`experiments.exp35_coverage` reuses J34 rendering and optimization functions with explicit dataset/subject/view cases. The full protocol is `DFVR-J35-ACQUIRED-1`: H=256, the same 64-candidate pool, two bounded and two wide starts, 500 spatial samples, and three arms:

- nanodrr full search: 64 candidates, 50 spatial steps.
- Fourier screening: 64 candidates, 35 screening steps, four survivors and 20 spatial refinement steps.
- Random-four control: four candidates sampled uniformly without replacement from that same initial pool, then the identical 20-step spatial refinement and learning rates.

The control tests the value of the complete screening/search stage over random survivor selection; it does not isolate ranking from the 35 screening optimization steps. It is not an equal-total-compute comparison. All arms share initial poses and candidate seeds. Relative biplanar geometry is supplied by reference annotations, not recovered independently. Calibration uses two fixed synthetic canonical cameras and never acquired targets or evaluation reference poses.

Each method runs in an isolated process, with deterministic shuffled method order, separate setup/full optimization warmup/timed trials, source/package/input/protocol hashes, process-tree RSS and NVML GPU memory. Physical GPU selection is bound to the CUDA device UUID. Sampling peaks are lower bounds, not minimum VRAM requirements. Private, separately assigned notebook VMs and sequential workers supply scheduling isolation; foreign GPU processes invalidate sampled runs. Polling is not a general OS device reservation and may miss short overlap. The profiler's wall timeout is cooperative between native monitoring calls; Colab's outer job timeout is a separate bound. All failed or incomplete workers remain in the attempt records; incomplete runs cannot produce a complete summary. No cross-device pooled timing ratio is allowed.

The full slow DiffDRR extension is deferred until the pilot establishes cost; the existing J34 comparisons are not rerun gratuitously. Any subsequent subset must be selected by metadata and cost, before its outcomes.

## Qualification evidence so far

Local verification on 1 December: 57 focused unit/regression tests passed. The mTRE regression confirms equivalence to the norm of inverse-pose world-frame fiducial displacement. The original J34 protocol hash is pinned by regression to the frozen numeric artifact. Source compilation and whitespace checks are recorded in the closeout.

Femur01 reference diagnostic used the frozen bone image adapter at H=32, with no adapter parameter selection from the scores. Edge NCC was 0.94084/0.90604 at the supplied reference poses and 0.38283/0.84158 after a fixed +20 mm x displacement. This supports representation compatibility; it is not an optimization or registration-accuracy result. Artifact: `femur01-reference-diagnostic.json`.

A separate reduced CPU diagnostic (`DFVR-J35-CPU-DIAGNOSTIC`, H=32, eight candidates, one start) completed the hybrid and full-search workers. Their single development-start errors were 3.1963 and 5.3107 mm respectively. Random-four was terminated because the resource sampling gap reached 0.6728 s against the 0.5 s limit. The run is **incomplete**, retained under `cpu-diagnostic-femur01`; those errors and CPU times must not be presented as the full GPU experiment or independent validation.

Private Kaggle pilot: [coverage pilot](https://www.kaggle.com/code/pareelamre/diff-fvr-coverage-pilot-20261201). The requested L4 label actually allocates two Tesla T4 devices. The harness pins physical GPU0 and rejects foreign processes on that device. A queued version was cancelled before execution; version2 stopped before registration because a site package shadowed namespace-style `tests`. Version3 uses unittest discovery. Bootstrap qualification runs in a disposable process so its CUDA context cannot contaminate worker measurements. Exact assigned UUIDs and packages are saved per run; current Kaggle torch2.11.0+cu130 differs from J34 and is not merged into its timing cohort.

Version3 remained queued and was cancelled after zero seconds, confirmed in version history on 1 December. Both Colab CLI pilot allocations (L4 and T4) returned 503 before code execution. A private browser diagnostic notebook independently failed T4 allocation with “No backend with GPU available”; its CPU fallback was cancelled. No medical input or experiment code was uploaded to that blank diagnostic notebook. Latest account usage: 115.36 existing units, 0.00 units/hour, zero assignments. The user authorized up to five existing units, no purchases; a resumed run must stay above 110.36 units and release the runtime promptly.

The post-review CPU diagnostic under `cpu-diagnostic-v4` remains incomplete: its hybrid worker exceeded the sampling-gap limit; the other two workers completed but the then-current summary rejected Windows path separators in source provenance. A portable-key regression now covers that reporting defect. Original outputs remain intact; no invalid worker is promoted to valid comparative evidence.

Exactly one source-only deep audit, `aud_r5IwW3ydVq`, returned 31 findings across four voices. Accepted findings were remediated and technical rejections documented in `docs/COVERAGE_AUDIT_20261201.md`. This is local remediation/adjudication, not a second clean external review. Security checklist ran; Semgrep was unavailable and is not claimed.

## Boundaries and pending work

The submitted manuscript, portal, emails and calendar are untouched. No purchases, new accounts, service agreements or public raw-data artifacts were made. All four external Femur cases remain unevaluated until development geometry, resource monitoring and cost qualify; subject04 additionally needs its separate adapter. Full GPU accuracy, resource measurements and bounded-batch execution are blocked by allocation availability. Source/artifact state is recorded in the closeout; no expanded-validation conclusion is claimed yet. The dataset-specific learning follow-up is in `docs/XVR_DATA_AND_LEARNING_20261201.md`.
