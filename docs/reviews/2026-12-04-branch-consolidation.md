# Branch consolidation, 4 December 2026

The user authorized consolidating committed work on `main` and maintaining professional open-source practices. This record freezes the input branch tips. The separate manuscript repository retains its own history and is never imported into the public research repository.

## Scope and resolution policy

| Research refs at inventory | Tip | Integration decision |
|---|---|---|
| `codex/coverage-expansion-20261130` | `421e1c50ca6e4deac13b21ecadf8ddc73b221b97` | Already an ancestor of the latest verified learning-study branch. |
| `codex/endoscopy-pilot` | `a23e1edbf8d34b26eb7db94928e82212c0898142` | Preserve the separate endoscopy modules, tests and synthetic no-go record; no clinical evidence or resumed endoscopy study. |
| `codex/journal-submission`; `origin/codex/journal-submission` | `6968f16eed10e762098d3075c467f2386bd81f99` | Already an ancestor of the latest verified learning-study branch. |
| `codex/learning-density-cache-20261203`; `origin/codex/learning-density-cache-20261203` | `5c2507f77ca974d531130c1413a51a25f3e3bda4` | Base integration on the latest complete learning-study source and evidence. |
| `codex/learning-input-augmentation-20261203`; `origin/codex/learning-input-augmentation-20261203` | `9e934e53679554c003704aa15af26fb7300ba289` | Already an ancestor of the latest verified learning-study branch. |
| `codex/learning-qualification-20261202` | `c868f9529733bc287b2b1c62e2ebea16207810f8` | Preserve reassessment JSON/review. Later verified research manuscript/scope text wins over superseded earlier edits. |
| `codex/readme-cleanup`; `master`; `origin/master` | `e83201da148b9439725c3cdd2e52c846b702786e` | Retain citation/method metadata, historical benchmark archive and manuscript drafts. Replace root README with the consolidated current evidence and usage guide. |
| `codex/remaining-validation-20261203`; `origin/codex/remaining-validation-20261203` | `cf95ea14288f332a5e91f91fb931d04e21f134b8` | Already an ancestor of the latest verified learning-study branch. |
| `embc/20261201-execution`; `origin/embc/20261201-execution` | `9abf303f48ece60171545821a98e3a13d88a5561` | Already an ancestor of the latest verified learning-study branch. |

## Repository practice

- Use normal non-force merges and preserve the original topic branches and every recorded commit. No uncommitted file from another worktree is included.
- Preserve pre-existing renderer code and frozen journal/Array trees. The endoscopy source is an orthogonal addition; its recorded no-go result stays separate from rigid CT/X-ray evidence.
- Declare DiffDRR0.6.1 as an optional test dependency because the native cache parity test imports its HU conversion. CI installs the test extra, keeps the base-without-PyTorch smoke check, and uses a read-only token. No package release, version bump or dependency change to the default runtime is requested.
- Keep the separate manuscript main text, figures, references and generated results unchanged. Update its README/provenance pointers to the consolidated research main.
- Retain earlier venue templates as historical artifacts rather than implying a new submission or acceptance. The source CITATION metadata identifies TU Dresden as an alumnus affiliation.
- Verify the full test suite, CLI smoke path, local documentation links, protected blob/tree identities and all input-ref ancestry before closeout. Record the single integration audit and actual CI outcome in the closeout subsection.

## Learning investigation

Native-training reproducibility is separately authorized and will use a new frozen diagnostic protocol and Colab CLI execution. This consolidation does not change the earlier failed improvement verdict or repurpose deterministic diagnostics as a favorable speed benchmark.

## Verified content and audit disposition

Every path unique to a divergent tip is mapped in [the branch-content ledger](2026-12-04-branch-content.json), including exact retired snapshots and explicit superseded-document resolutions. No branch hunk is silently dropped. The retired endoscopy code/tests are outside the installed package and active tests, with their original file blobs retained; see [archive status](../endoscopy/ARCHIVE_STATUS.md). Its original PNG/CSV/JSON remain unchanged and unvalidated.

Audit aud_FkWwHvpf9a returned usable findings from three reviewers; one reviewer failed. All29 findings are traceable in17 accepted dispositions under adj-5mBemF0_4HJapW-W, with actions in [the adjudication record](2026-12-04-consolidation-adjudication.md). Reviewer contact redaction is not committed; actual author metadata is retained. The final active suite passed187 tests. Fresh clean CI and final ancestry/guard results will be appended before closeout.

## Fresh integration verification

The active suite passed 187 tests. The standalone core smoke initially failed correctly because the bundled DICOM series has duplicate/nonuniform positions under the strict loader. It now generates a regular asymmetric synthetic DICOM stack in a temporary directory, including a common coordinate-frame UID. The production loader/engine are unchanged. All six original assertion predicates and thresholds are retained, with two additional geometry checks; only the inaccurate clinical label was corrected. Synthetic clean/metalized recovery passed at approximately0.0001/0.0000mm. This is a software regression, not clinical evidence.

Test-quality signal supp-001 was rejected as a false positive: it flags the changed assertion message, while AST comparison proves its predicate remains final_mtre_metal<2.0 and every original predicate is preserved. Candidate wheel build succeeded and excludes all retired endoscopy modules. Semgrep1.188.0 p/github-actions+p/python scanned the changed CI and fixture source, zero findings/errors; its exact-source hashes and metrics-off record are in outputs/consolidation-20261204/static-evidence.zip (SHA-256 a9f1c50841bf8e6de7719876e48160875bd353155264b3408a9fc3fa1df3bf1e).

The actual staged candidate tree ID will be recorded in the first merge commit message; later ancestry merges must preserve this content or explicitly record any additional reviewed resolution. Original contact metadata remains in pyproject; only its external review excerpt was redacted. No package is published.

## Merged default branch

PR [#1](https://github.com/pareelamre/diff-fvr/pull/1) merged normally at 0086e275de2a89d536ca9f6b201b683b1b325ba4. GitHub now uses main as the default. Every inventoried committed tip is an ancestor; original branches remain. Clean Linux CI [47267911590](https://github.com/pareelamre/diff-fvr/actions/runs/47267911590) passed all four Python versions 3.10 through 3.13, including base/optional installs, unit tests, synthetic core integration and CLI checks. The first run exposed two portability defects: only the exact original/known LF frozen metadata byte digests are now accepted, and the source-binding test isolates its mock without hiding Python global modules. Neither repair changes frozen values or the production registration implementation. The later native-training follow-up is separately reviewed and is not included in this merged baseline.
