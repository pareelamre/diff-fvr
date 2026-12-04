# EMBC 2027 rewrite — audit and adjudication (2 December 2026)

- **Audit**: `aud_OT4wIjXH7s`, deep, 4/4 voices completed (`gpt-6.2-sol`, `kimi-k2.7-code`, `claude-opus-5-5`, `deepseek-v4.1-flash`), convergent verdict `has-serious-issues`, canonical SHA `7aac8d6e7f72766c9b013d113001985efc37b01dfb372263eadd0cfc002db5a6`.
- **Adjudication**: `adj-MFfvM07eUSnFSq-H`, canonical SHA `3a0f1e781840d956c43d62347a3b61e0fe91166a1f453a033ea4dd4e39105d29`: 17 rows, 14 accepted, 3 rejected, 0 needing a user decision.
- **Route**: AQG `audit-trigger.md` Gate B (multi-file behaviour change) and Gate A (provenance spans the paper repository) → `deep`.
- **Scope**: exp37 frozen-roster gate, Colab cohort and ablation bootstraps, exp41 gradient ablation, `make_embc2027_numbers.py`, and their tests. The plotting-only figure script was not sent.
- **Adjudicator note**: the adjudicator wrote the audited code and did not grade it; decisions rest on checks against local files.

## Commit structure

1. **Executed state**: the code that produced the gradient ablation and that the repaired Ljubljana cohort (`DFVR-LJ-REPAIRED-COHORT-1`, freeze `177083e9…`) is running. Its exp37, cohort bootstrap and test hashes match the freeze's `source_identity`.
   Line endings: this checkout uses `core.autocrlf=true`, and the freeze hashes the working-tree (and executed-archive) bytes. For the tracked `experiments/exp37_ljubljana_vessels.py`, git stores LF, so `git show 2d1a69e:experiments/exp37_ljubljana_vessels.py | sed 's/$/\r/' | sha256sum` reproduces the frozen `27abe322…`, identical to exp37 inside the executed source archive. The two new files were written with LF and match directly.
2. **Audit fixes**: the accepted rows below. exp37 is untouched; the bootstrap changes apply to future runs only, because runs `lj-a3`/`lj-a4` execute the archived, freeze-matched bootstrap.

## Decisions

| finding | decision | action | verification | convergence |
|---|---|---|---|---|
| Numbers step not bound to the pre-registered freeze (schema-only check, unhashed freeze, manifest digest and cohort_role unused, digest operator-supplied) | accepted | Pinned `PREREGISTERED_FREEZE_SHA256`; freeze file and every run manifest must match it; each worker's `cohort_role` must match the freeze | `test_run_under_another_freeze_is_refused`, `test_recorded_role_must_match_freeze` | 4/4 |
| Subject-arm counted complete with missing or duplicated trials | accepted | Exactly the four planned `(tier, init_idx)` trials or the arm is missing; per-tier denominators from rows | `test_arm_without_all_planned_trials_is_missing` | 1/4 |
| `AllRegs` from literals 60 + 72 and 3 × 4 | accepted | Counted from `transfer.json`, `dfviews.json` and actual vessel rows (60 and 72 confirmed) | `test_partial_cohort_counts_and_labels` asserts `AllRegs` | 2/4 |
| exp41 parity with exp39 unchecked; `--seed` overridable | accepted | `write_ablation` requires native500 seed and XVR commit and per-probe parity of overlapping FP32 cells within 0.02 | real data: max \|Δcos\| 0.0016/0.0046 (DeepFluoro), 0.0163/0.0096 (Femur); `test_ablation_table_requires_native_parity`, `test_ablation_seed_or_metadata_mismatch_is_refused` | 4/4 |
| Ablation merge ignores metadata; duplicate controls overwrite | accepted | Equal schema/dataset/subject/seed/commit/device required; duplicate cells or controls rejected; single-dataset cells listed in evidence (`2^3@128`) | `test_ablation_duplicate_control_is_refused` | 2/4 |
| Timing ratios may pair different GPUs | accepted | Full and hybrid GPU names must match per subject | `test_timing_pair_on_different_gpus_is_refused` | 2/4 |
| Cohort bootstrap exits 0 and marks ready after controller failure | accepted (future runs) | `controller_exit` and `status` in ready.json, non-zero exit; ablation bootstrap exits non-zero on an incomplete dataset | code review; running cohort's failed workers are already excluded downstream (`test_failed_worker_is_not_counted`) | 4/4 |
| Source archive hashed then reopened (TOCTOU) | accepted (future runs) | Both bootstraps hash and extract one private snapshot | code review | 1/4 |
| Zero evaluation subjects crash `--allow-partial` | accepted | `n/a` ranges and medians | `test_partial_without_evaluation_subject_writes_interim` | 2/4 |
| exp41 NCC summary breaks on empty-target rows | accepted | Median over rows with NCC plus contributor count | mixed-row check; completed runs had 0/99 empty targets | 2/4 |
| exp41 docstring misdescribes what varies | accepted | Docstring states block count, per-block resolution, FP32-only | diff | 2/4 |
| Controller accepts a strict subset of frozen methods | rejected | exp37 is the executing frozen code; partial protocols are refused by the numbers step | completeness tests | 1/4 |
| Freeze `limitations` key not validated | rejected | Same provenance reason; production freeze has the key; add at next freeze revision | freeze inspected | 2/4 |
| Role values not validated | accepted | Roles restricted to evaluation/development; completed set must be covered | freeze load raises on unknown role | 2/4 |
| Bundles lack provenance; dependencies not hash-locked | accepted (partial) | Bootstraps write `provenance.json` (digests, pip freeze, torch/CUDA); full lockfile out of scope | code review | 2/4 |
| Missing tests for new guards and merge | accepted | 11 numbers-tool tests (RED against the pre-fix module, GREEN after) | `unittest` | 2/4 |
| Outputs written only at job end | rejected | exp41 finished; per-subject export would change the executing bootstrap; the keeper collects each half separately | keeper log | 1/4 |
