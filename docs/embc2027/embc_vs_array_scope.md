# EMBC 2027 scope, evidence boundary, and Array overlap matrix

Updated: 2 December 2026 (post-consolidation, adjudication `adj-jh2TQezHBr2HK5Qx` / audit `aud_fnBCIObEvE`). Internal proposal; no submission or coauthor approval is implied.

The [official call](https://embc.embs.org/2027/papers/) gives 24 January 2027, 23:59 AoE as the contributed-paper deadline. The [author guidelines](https://embc.embs.org/2027/author-guidelines/) allow up to four technical pages and a fifth page for acknowledgments/references, with at most 20 references. They link the generic IEEE conference templates; the working preview uses `IEEEtran` in conference/US-letter mode. Final template/PDF compliance remains an author check.

## Distinct contribution to investigate

The active *Array* manuscript `ARRAY-D-26-08644` concerns optimization-based PoU-FVR multi-start screening on DeepFluoro pelvic fluoroscopy (`DFVR-J34-r2`) plus independent synthetic spine CT simulations. Its submitted files and J34 protocol hash (`b75cf9ad192a55c67a62567c78b5e5c56dab411a4c6f87e1dd035eb6b5db8f80`) remain frozen and untouched. A new EMBC 2027 paper must identify genuinely new contributions, explicitly cite `ARRAY-D-26-08644` (`\cite{amre2026array}`), and disclose the relationship in the EMBC submission form/cover letter; additional views or a shorter manuscript do not alone establish originality.

1. **Exact two-basis density decomposition (new method):** $\rho(H;c) = (B_0 + c B_1)/V(c)$ is exact in real arithmetic under native stochastic bone-contrast augmentation ($c \ge 1$) with verified combined-spectrum render parity ($1.15$–$2.38\times 10^{-7}$ FP32, $2.79$–$4.65\times 10^{-4}$ BF16). It avoids per-step 3D FFTs while performing full-spectrum elementwise combination. It is **not** in `ARRAY-D-26-08644`.
2. **Pinned native XVR learning qualification (new negative scientific result):** Under `DFVR-QUALIFIED-PIPELINE-2` (`XVR@e5d135c`, `daebc0c`), all 4 tested Two-Basis PoU-FVR grid/precision configs failed the pre-specified gradient-alignment qualification gate before any Fourier training (36 probes/dataset, both FP32 and BF16), plus 64 retained single-view learned-start refinement attempts (no reference-centered starts, no known biplanar geometry, including both raw-random and same-screened-pool random controls). **Not** in `ARRAY-D-26-08644`.
3. **Cross-anatomy & cross-modality transfer (new cohorts + non-overlapping view pairs):** Five cadaveric Femur specimens (`01` dev, `02/03/05` originally frozen, `04` linearized amendment), ten Ljubljana cerebral 3D-RA/2D-DSA subjects (adapter-limited exploratory + $n=1$ repaired trilinear DiffDRR smoke check), and six distinct intermediate-baseline DeepFluoro view pairs on the previously exposed pelvic specimens.

## Explicit overlap matrix vs. active *Array* submission (`ARRAY-D-26-08644`)

The frozen submitted PDF was inspected directly on 2 December 2026: **Diff-FVR: Differentiable Spectral and Local Perspective Projection for 3D–2D Registration**, Pareel Amre, 11 pages, `outputs/array_submission_documents/Diff-FVR_Anonymous_Manuscript.pdf` in the main checkout. Its Sections 2.2–2.4 already describe spectral pose optimization, the PoU perspective approximation, and candidate screening/spatial refinement. These core components overlap; the EMBC technical delta is the contrast decomposition and its learning/transfer qualification. The submitted PDF cites XVR/Femur literature but contains no two-basis contrast-augmentation or patient-specific neural-training experiment. See `docs/evidence/2026-12-02-reassessment.json` for the frozen PDF hash and verification records. This technical comparison does not resolve concurrent-submission policy or constitute coauthor approval.

| Dimension | Active *Array* (`ARRAY-D-26-08644` / J34) | EMBC 2027 draft (`paper/embc2027/main.tex`) | Overlap / Disclosure status |
|---|---|---|---|
| Core PoU-FVR projector | Introduced & evaluated | Reused and explicitly cited (`\cite{amre2026array}`) | **Shared renderer** — must be cited & disclosed |
| Two-basis contrast decomposition | Absent | Derived & numerically verified (`src/fvr/xvr_learning.py`) | **New to EMBC** |
| Native XVR learning qualification & learned-start refinement | Absent | `native500` (`docs/evidence/2026-12-02-native500.json`) | **New to EMBC** |
| Synthetic spine CT (VerSe) | Included (`verse-independent-results.json`) | Excluded | **Disjoint** |
| Cadaveric Femur (`n=5`) | Absent | `01` dev, `02/03/05` frozen, `04` amended (`transfer.json`) | **New to EMBC** |
| Ljubljana cerebral DSA (`n=10` + `subject01` smoke) | Absent | Exploratory `n=10` + `n=1` repaired smoke (`transfer.json`, `dfviews.json`) | **New to EMBC** |
| DeepFluoro pelvic specimens (`subject01..06`) | Wide-baseline J34 pairs: `003+017`, `079+098`, `010+016`, `012+036`, `004+024`, `007+011` | Intermediate-baseline `DFVR-COVERAGE-1` pairs: `009-069`, `089-097`, `016-017`, `016-020`, `014-041`, `007-008` | **Same 6 exposed specimens**; **0/6 pairs shared**; **2 single views shared** (`subject03/016`, `subject06/007`). Must be labeled as exposed anatomies and disclosed. |
| Figures & tables | J34 figures (`outputs/array_submission_documents/`) | Newly generated `fig_transfer_coverage.png`, `fig_native_controls.png`, Tables I–II | **Zero reused figures or tables** |

## Evidence roles and excluded drafts

- **DeepFluoro extra views:** six previously exposed anatomies; intermediate-baseline pairs (`9.6°–40.9°`) broaden acquisition coverage without adding independent anatomies.
- **Femur:** five cadaveric specimens; `01` development, `02/03/05` originally frozen transfer (`8/12` full vs `7/12` hybrid), `04` documented linearization amendment.
- **Ljubljana:** ten vessel subjects (adapter-limited, reference-informed exploratory) plus separate `n=1` `subject01` trilinear DiffDRR smoke check (adapter-repair verification only; does not validate the 10-subject batch).
- **Public WBCT:** defaced template/foundation resource (`daebc0c`), not an independent acquired evaluation cohort.
- **Native500 pipeline boundary:** pinned native Trainer/inference with batch 16 and custom fixed-resolution C64/50-step refinement; the upstream model-initialized multiscale `Register` workflow remains unmeasured. Thus native500 does not establish a complete published-XVR speed/accuracy comparison.
- **CPU (`exp39_cpu_edge_benchmark.py`) & ETH scaffold (`exp40_eth_single_plane_runner.py`):** **Removed** from canonical `experiments/` during branch consolidation (immutable historical record retained at git commit `9b69540`). Neither is qualified for registration, neural training, edge deployment, or collaborator delivery.

## Decisions required from co-authors before submission (`needs-user-decision`)

1. **Concurrent-submission / originality sign-off (Pareel Amre, Jinhao Wang, ETH supervisor co-authors):** Review the full `ARRAY-D-26-08644` PDF against this EMBC 2027 draft and verify compliance with IEEE EMBC 2027 and Elsevier *Array* concurrent-submission policies before submission; approve the final overlap disclosure wording.
2. **Authorship, affiliations, AI disclosure, and PDF submission check (Pareel Amre, Jinhao Wang, ETH supervisor co-authors):** Finalize co-author names/affiliations, confirm AI-tool model versions and affected sections, remove internal working-draft acknowledgment text, confirm reciprocal reviewer / exemption, and compile/verify the final 4+1 page IEEE PDF. No Overleaf sharing, emails, invitations, or portal changes are authorized here.
