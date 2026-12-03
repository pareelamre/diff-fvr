# Remaining validation audit adjudication — 3 December 2026

Source: aud_mybNed4rz9 (deep). One external audit for this logical change. Four model reports returned; Kimi billing-metadata extraction warning retained in canonical result. 34 raw findings, 20 grouped dispositions: 17 accepted, 3 rejected. No owner decision is needed for these code corrections. Accepted fixes are integrated. Twenty focused regressions and sixteen existing learning-protocol regressions passed; GPU dispatch and native optimizer traces are execution checks in the frozen cloud study.

| finding | decision | action | verification |
|---|---|---|---|
| Default acquired-image Fig. 1 can enter submission outputs (openai:f1,claude:f1) | accepted | Default to synthetic; explicit private-preview mode writes outside submission assets. | Regression with staged real-case files present; default output remains synthetic. |
| Checked source tree is not bound to worker imports/archive (openai:f2,claude:f12,deepseek:f1) | accepted | Bind module root, worker PYTHONPATH and independently supplied source-tar SHA; check whole tree. | Reject alternate module tree and archive mismatch; use source-tar digest, not the unrelated native500 result ZIP digest. |
| Saved-start/camera/frame provenance needs independent binding (openai:f3,claude:f2) | accepted | Record original-entry/checkpoint/config digests from verified native500 ZIP; pin semantic bundle; compare effective initial matrices. | Verified source ZIP hash; frozen entry/camera tests and exact effective-start check; no target-pixel flip calibration. |
| Remainder lacks pilot evidence and scope decision (openai:f4,claude:f3,deepseek:f2) | accepted | Require identity-matched pilot terminal plus a recorded continuation roster; retain failed pilot attempts. | Missing/mismatched pilot blocks launch; continuation schedules only explicitly selected remaining IDs. |
| Result identity and complete controller disposition are insufficient (openai:f5,deepseek:f5) | accepted | Validate phase schema/attempt identity, predeclare all rows and reconcile failed/unstarted jobs in finally. | Mock wrong result, missing result, timeout and write failure; verify all planned IDs and telemetry retention. |
| One derivative failure loses later configurations (openai:f6,claude:f9,deepseek:f4) | accepted | Give all 45 planned probes terminal statuses; record setup, empty/degenerate and numerical failures; continue independent paths. | Injected probe/setup failures and all-empty target fixtures retain complete planned roster. |
| Requested backend is not proven effective (openai:f7,claude:f6) | accepted | Instrument actual Triton and torch dispatch entries and record counts with requested/effective backend. | Pinned dispatch source reads use_triton at call time; assert both slice and warp entries on GPU, unsupported paths are explicit. |
| Repeated fixed scales collapse optimizer stage counts (openai:f8,claude:f8) | accepted | Count optimizer steps per native stage using observer hooks; preserve upstream numerical schedule. | Stub repeated-scale stage execution and pilot traces show three stage-indexed counts. |
| Batch deadline can overrun by a full job (openai:f9) | accepted | Cap each worker timeout by remaining batch budget; export time explicitly outside compute deadline. | Controlled-clock timeout regression near the deadline. |
| Pose-generator seed metadata is ambiguous (openai:f10) | accepted | Record nominal study seed and effective generator seed separately. | Result records both 20261202 and 20261202+77777. |
| Figure values are hardcoded (kimi:f1,claude:f10) | accepted | Derive cosine/probe counts/GPU case metrics from frozen evidence, record source digests. | Compare drawn values with native500 and dfviews source records. |
| New execution/trust-boundary paths lack regressions (kimi:f3,claude:f4,deepseek:f6) | accepted | Add malformed-bundle, source-binding, pilot gating, failure-accounting and stub-native execution coverage. | Focused fixtures exercise negative as well as happy paths; no local real-data registration. |
| Prepared command contract is brittle (kimi:f4) | accepted | Validate exact dataset set and unique required flag/value entries before any launch. | Missing/duplicate required flags and missing dataset fixture fail before subprocess. |
| Malformed bundle errors are inconsistent (kimi:f5) | accepted | Validate structure and normalize metadata validation failures to ValueError. | Wrong container/arm/view/shape/hash fixtures fail closed. |
| Native final state can be lost after optimization (claude:f5) | accepted | Check reference-frame metric before optimization and preserve effective/final pose plus log summary on later errors. | Stub metrics/frame failure retains failed result and available final state. |
| Private illustration overwrites and lacks identities (deepseek:f7) | accepted | Refuse existing private output; record roster/protocol/NPZ/source identities in stage metadata. | Immutable-output and artifact-hash checks; no regeneration of patient data locally. |
| Public start bundle includes unnecessary reference matrices (claude:f7) | accepted | Strip reference matrices; preserve original-entry digests and dataset-attribution scope for derived numerical evidence. | Only learned starts and reporting scalars retained; original source ZIP remains verified and private. |
| Worker-time ratio claim is unvalidated (kimi:f2) | rejected | The unchanged ratios helper and actual repaired cohort establish the value; the audit saw only its diff. | All 60 file hashes and 30 workers independently checked; exact ratio range 14.507375–17.519704. |
| Perturbation convention differs or is unsupported (claude:f11) | rejected | Original exp39 uses the identical ZXY vectors and left composition; holding base draw zero fixed is the declared new diagnostic. | Pinned exp39 and exp41 source confirm convert(... convention='ZXY') and perturb.matrix @ pose.matrix. |
| Runtime derivative roster can omit a prepared dataset (deepseek:f3) | rejected | main calls existing load_prepared, which requires exactly the two datasets before build_jobs; add standalone helper validation as hardening. | Existing load_prepared checks len(rows)==2 and exact stage set; missing-dataset regression added under prepared-command contract. |


## Implemented verification

- 20 targeted regressions pass (48.365 s): malformed metadata, frozen bundle, prepared flags, pilot continuation binding, wrong/missing result, job-folder failure, timeout cap, source/archive binding, stage-indexed counts, 45 terminal derivative records after setup failure, synthetic default and private-output boundary.
- 16 existing learning-protocol regressions pass (18.758 s).
- Python compilation and git diff whitespace check pass.
- Original native500 ZIP hash, four initialization entries and four checkpoint camera configurations independently verified. Public bundle omits reference matrices; canonical SHA 6e4aa6c9df5e76527d7a9e3a571fee300ef8e70ddbe1b6190be9f0cc2d474f69.
- Figure cosine/probe count derived from evidence; duplicated GPU case values were removed rather than hardcoded. Private preview refuses overwrite and records source/NPZ hashes.
- Every executed worker must still provide valid physical-GPU telemetry and exact result identity. Requested backend is checked against observed dispatch entries; a missing backend is a recorded failed probe, never a silently accepted fallback.

## Completed cloud verification

All 32 native registrations and all 90 repaired derivative probes (450 finite-difference records) completed on physical T4 GPU-c7fb30e7-1c01-f1f6-a263-ae63da639110. Result hashes match telemetry records. Requested slice/warp backends were observed without fallback.

The original derivative archive retains 20 completed and 70 failed probe records. Diagnostic call histories retained spectrum tensors; integer-only counters fixed that instrumentation. A weak-reference regression failed before repair and passed afterwards. The maximum absolute gradient change on previously completed probes was 2.6226e-6. Numerical settings and the original qualification remain unchanged.

The final focused regression has 22 passing tests (21.965 s), including paired case-wise cost ratios, exact start denominators and missing-data rejection. The consolidated results figure uses unchanged numerical outcomes. Figure 1 is protected in the separate manuscript repository.

Summaries: docs/evidence/2026-12-03-native-controls.json and docs/evidence/2026-12-03-derivative-controls.json. Four small JSON/log/source archives are preserved; they contain no raw images or weights. After verified collection, Colab reported zero active assignments and 83.87 remaining units; stop returned session not found because no assignment remained.
