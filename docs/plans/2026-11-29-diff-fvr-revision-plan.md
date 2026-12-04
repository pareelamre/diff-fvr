# Diff-FVR revision plan

## Primary goal

Prepare a revision that establishes where Fourier candidate screening improves the accuracy–cost tradeoff, using broader acquired-image evaluation, genuinely independent anatomies where feasible, and reproducible comparisons. The resulting claims must match the evidence even if the additional experiments show failures or a smaller benefit.

Status: proposed research plan, 29 November 2026. Array submission ARRAY-D-26-08644 is active; this is preparation for a potential revision, not a response to reviews already received. Creating this plan does not run experiments, purchase compute, alter the submitted manuscript, or contact the journal.

## Starting evidence

The submitted acquired-image experiment uses six DeepFluoro cadaveric specimens, one selected image pair per specimen, and four initializations per method. The 144 registrations compare six methods on the same 24 trials; there are six independent anatomical units. All six specimens informed development and configuration selection. The independent VerSe experiment uses six previously unused CTs with noiseless synthetic parallel projections; it does not validate acquired-image perspective registration. Complete timing comparisons use separate physical-device cohorts of three and two specimens.

The principal weakness is the absence of an untouched acquired-image cohort. More initializations cannot repair that weakness. Additional views of the existing specimens test view coverage but do not create independent anatomies.

The appropriate baseline is the journal worktree at commit `6968f16`, its measured-source records, and the final submitted PDF. The attached `master` checkout contains older experiments and metrics and must not supply the revision baseline. The frozen acquired-image measurements identify source commit `cba875a`; distinguish that measured source from subsequent analysis and presentation changes.

## Phase 0 Establish the exact baseline

**How this serves the primary goal:** Every additional result must be compared with the actual submitted method and evidence, rather than an older implementation with different geometry or memory accounting.

1. Preserve the final submitted PDF and, when available, the journal-generated review PDF, editable manuscript, figure assets, cover letter, and submission receipt. Hash these files and record which assets were generated through later figure replacement or anonymization.
2. Preserve `outputs/journal_j34/manifest.json`, its referenced numeric archive and derived tables, the independent-study protocol and selections, and their hashes. Verify archive contents against the manifest before reuse.
3. Build a short claim-to-evidence table for the submitted abstract, principal accuracy table, runtime figure, memory figure, and independent parallel experiment. Record the denominator, anatomy, geometry, device, source record, and development or test status of each claim.
4. Record the executable environment and dataset versions needed to reproduce the submitted configuration. Do not rerun the complete old batch merely to establish file identity.

**Documentation and reusable patterns:** `outputs/journal_j34/README.md`; `outputs/journal_j34/manifest.json`; `docs/JOURNAL_SESSION_ANALYSIS.md:3–39`; `docs/JOURNAL_REPLICATION.md`; `docs/METHOD_NAMING.md:12–26`.

**Deliverable:** immutable baseline inventory and claim-to-evidence table in a new revision evidence directory.

**Verification:** submitted numbers reconcile with the preserved tables; every asset has an identified source; historical incremental-memory results remain distinct from full process measurements. Any missing editable source is recorded before manuscript rewriting.

## Phase 1 Freeze the research questions and protocol

**How this serves the primary goal:** Choices made before examining new outcomes prevent the new evaluation from becoming another development benchmark.

The primary question is whether the frozen PoU-FVR screening plus four-candidate nanodrr refinement retains useful registration performance while reducing computational cost against the frozen 64-candidate nanodrr search on new acquired-image cases. This is initially an estimation question, not a claim of clinical equivalence or statistical superiority.

Freeze the following before the full experiment:

- Dataset and specimen roster, acquisition identifiers, deterministic view-pair selection, geometry requirements, exclusions, overlap checks, and the distinction between development and test data.
- Preprocessing, physical coordinate conventions, initialization tiers, candidate pool, seeds, screening and refinement settings, hardware conditions, and runtime limits. Begin with `experiments/journal_protocol.py:11–41`; any change gets a new protocol version and rationale.
- Primary endpoints: per-specimen registration-error summaries, success counts at the existing 2 mm evaluation threshold, and paired computational cost. Report the complete distribution and failures. The threshold remains an experimental criterion, not proof of clinical acceptability.
- One primary comparator. Keep other methods as secondary comparisons or diagnostic controls. Do not choose the fastest comparator or analysis subset after seeing outcomes.
- A test-set access rule: cases used to debug or tune the method become development cases. Preserve an untouched remainder for final testing. If the new cohort is too small for both, qualify geometry on separate calibration data or synthetic fixtures and keep the limitation explicit.
- A sample-size rationale based on desired precision for the selected endpoint and the number of independent specimens. Use existing effects only to explore uncertainty and compute needs; do not invent a universal minimum sample size or target significance by increasing repeated starts.

**Deliverable:** versioned protocol, evaluation roster, exclusion policy, analysis specification, and cost estimate based on a small non-test pilot.

**Verification:** the roster and protocol are hashed before final outcomes; primary and secondary analyses are distinguishable; no outcome-driven stopping rule is allowed. Proposed cohort size and any meaningful accuracy margin must be justified before they support a confirmatory or noninferiority claim.

## Phase 2 Qualify independent data and broaden view coverage

**How this serves the primary goal:** New anatomies address generalization; additional acquired views address the unusually narrow sampling of the existing benchmark.

### Priority A Independent acquired-image cohort

Seek previously unused specimens with CT, acquired radiographs, usable camera geometry, and independent reference registration or landmarks. Prefer a comparable pelvic registration task. A second anatomy or acquisition system is useful but tests transfer as well as anatomy and must be reported separately.

Ljubljana is a candidate to investigate because published DiffPose work evaluates acquired angiography from ten patients. It is not an approved drop-in dataset: confirm access, license, patient overlap, CT or CBCT representation, contrast/subtraction effects, camera coordinates, reference transforms, and compatibility with the two-view rigid task before selecting it. An incompatible dataset must not be made artificially compatible using evaluation reference poses or target-pixel tuning.

If an adapter or modality change needs development, allocate distinct development cases and refreeze the pipeline before testing the untouched cohort. Document the adaptation as part of the method. Establish usable independent case counts before committing to a full run.

### Priority B More views from existing DeepFluoro specimens

Inventory all available images and geometry. Select a reproducible set of additional pairs covering different orientations and angular separations, subject to valid shared rigid anatomy and adequate overlap. Define bins and selection rules from acquisition metadata before inspecting registration outcomes. Account for reused images and nested pairs in analysis.

Retain the original selected pair as a replication anchor. Report additional pairs as expanded view evaluation on development anatomies. Unused views may be new images, but they are not unseen specimens. Do not combine them with an independent cohort into a single unlabeled success percentage.

**Documentation and reusable patterns:** DeepFluoro acquisition example in `experiments/exp32_reviewer_rebuttal_gpu.py:90–110`; upstream [DeepFluoro](https://github.com/rg2/DeepFluoroLabeling-IPCAI2020); standardized [xvr-data](https://huggingface.co/datasets/eigenvivek/xvr-data); candidate motivation in the [DiffPose paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC12505627/). Pin dataset revisions and hashes rather than copying the historical unpinned download unchanged.

**Deliverable:** dataset feasibility table and fixed acquired-image rosters, with subject provenance, task compatibility, licensing, geometry, and development/test status.

**Verification:** no anatomical overlap with development data is claimed as independence; geometry and data access pass before outcome evaluation; excluded cases and reasons are retained. If no suitable independent cohort is available, continue with the narrower technical revision and explicitly retain the generalization limitation.

## Phase 3 Extend and verify the experiment harness

**How this serves the primary goal:** The experiment must actually execute the fixed roster, pair methods fairly, and preserve every attempted case and resource measurement.

The current exp34 harness supports only `subject01` through `subject06` and automatically selects the maximum optical-separation pair. It has no arbitrary-subject or view-roster command-line option. Implement explicit roster and dataset-adapter support as new work; do not invent flags for the existing script.

Reuse the existing isolated-worker, immutable-output, source-hash, paired-initialization, transform-retention, and failure-record patterns. Preserve the submitted configuration as one named protocol version. Extend the summary to the declared roster and nested case/pair/start structure rather than weakening completeness checks.

Geometry verification must include physical units, axes, CT affine, detector intrinsics, image preprocessing, inter-view transforms, and landmark coordinates. Use independent synthetic or analytic fixtures. Do not use final evaluation targets or reference poses to select convention corrections. Ground-truth transforms may define evaluation and the explicitly declared known-relative-geometry task, but cannot serve as an undisclosed initializer.

**Allowed existing interfaces:**

```text
python experiments/exp34_journal_replication.py --data-root DATA --output NEW_OUTPUT
python -m experiments.summarize_journal_replication DATA --output SUMMARY
python -m experiments.summarize_journal_sessions DATA --output SUMMARY
```

These document existing interfaces, not commands to run during planning. CPU smoke requires `--smoke --device cpu` and is not a performance benchmark. New roster interfaces must be documented and tested when implemented.

**Documentation and reusable patterns:** `experiments/exp34_journal_replication.py:54–227,232–285`; `experiments/journal_protocol.py:11–41`; `experiments/process_resources.py`; `docs/JOURNAL_REPLICATION.md`. Extend the existing protocol, summary, session, resource, and geometry tests.

**Verification:** tests reject missing or duplicate cases, altered protocols, mismatched candidates, invalid transforms, and mixed-device timing aggregation. A tiny pilot confirms all required arms execute and records the expected artifacts. Numerical divergence is reported as a method outcome; infrastructure failure is labeled separately and cannot silently remove cases or fabricate a complete batch.

**Engineering gate:** before code changes, follow `aqg-code-construction` and repository AQG rules. Determine sensitivity from actual changes; dataset parsing and trust-boundary changes require the corresponding deep review. This plan does not count as an implementation audit.

## Phase 4 Run the core comparison and targeted controls

**How this serves the primary goal:** The experiments distinguish a useful screening strategy from improvements attributable only to extra optimization, candidate selection, or execution settings.

Run the core hybrid versus 64-candidate nanodrr comparison first on the fixed cohorts. Retain the original six-method development results; do not selectively replace their weaker outcomes. Run the broader six-arm matrix on new data only when its scientific value and pilot cost justify it.

The priority ablation compares four Fourier-selected candidates with four reproducibly random-selected candidates from the same 64-candidate pool, using identical nanodrr refinement settings. The full 64-candidate search remains the reference. Record screening cost and selection seed. This tests the value of screening relative to a cheaper selection control; it does not by itself isolate every mathematical or kernel-level property of Fourier rendering.

Add a small, predefined calibration-perturbation or reduced-view-separation sensitivity experiment if calibration robustness or acquisition tolerance remains a claim. Label synthetic stress separately from acquired-image performance. Expand the parallel synthetic cohort only if needed for the numerical claim; it is lower priority than new acquired-image evidence.

Use exclusive, same-device paired runs, deterministic randomized method order, complete process timing, and separate warm-registration timing. Preserve host process-tree RSS, GPU process memory, allocator measures, sampling gaps, and invalid telemetry records. Estimate the full batch from the pilot and use available local or free resources; paid compute needs separate authorization.

**Deliverable:** complete raw records, run manifest, failure ledger, measured resource profiles, and paired result tables for each cohort and control.

**Verification:** all declared attempts are accounted for; no silent exclusion of failures, timeouts, or slow runs; no pooling across physical GPUs to manufacture one speed ratio; no replacement of unavailable memory measurements with zero.

## Phase 5 Analyze and revise the scientific claims

**How this serves the primary goal:** The revision must communicate what the expanded evidence establishes, including where it contradicts the original favorable result.

Analyze independent specimens as the unit of anatomical generalization. Pairs and initializations remain nested observations. Show per-specimen outcomes and failures before aggregate summaries. When sample size supports it, use specimen-clustered uncertainty estimates that preserve pairing and within-specimen dependence; with few specimens, label intervals exploratory and avoid false precision.

Report latency for all paired attempts and separately for the subset where both methods succeed. Give both denominators and include screening/setup costs. Do not let a success-conditioned speedup conceal a worse success rate. Preserve a clear distinction between registration latency and complete multi-registration worker time. Nonsignificance cannot establish equivalence, and an accuracy-preservation claim requires an independently justified margin and adequate precision.

Update the abstract, methods, results, limitations, figures, and conclusion together. Separate original development, expanded views, independent acquired cases, and synthetic parallel validation. Include a data-flow diagram, cohort table, per-specimen accuracy plot, paired cost plot, and concise failure examples when they aid interpretation.

| New evidence | Revision decision |
|---|---|
| Consistent benefit on independent acquired cases | Extend the claim only to the tested anatomy, acquisition conditions, and budgets |
| Faster but less reliable or less accurate | Report the tradeoff and restrict or remove an accuracy-preservation claim |
| Benefit disappears against random four-candidate refinement | Reassess whether Fourier screening adds value beyond reducing refinement count |
| Independent cohort fails or is incompatible | Report the limitation; do not tune on it and retain the label untouched test |
| Only existing-anatomy view coverage is available | Present a stronger technical characterization without claiming independent anatomical validation |

**Deliverable:** revised manuscript draft, regenerated figures, supplement, and claim-to-evidence table with every changed claim identified. Create a reviewer-response matrix when actual reviews arrive; distinguish requested work from proactive additions.

**Verification:** all numbers derive from validated records; every clinical or generalization statement has appropriate acquired-image evidence; figure denominators and failure counts reconcile; permissions and anonymous-review requirements survive the edits.

## Phase 6 Verify the revision package

**How this serves the primary goal:** A complete, consistent package lets reviewers assess the new evidence and reproduce its conclusions.

Verify the frozen roster, provenance, geometry checks, output completeness, summary derivation, figure inputs, and manuscript numbers. Render the manuscript and inspect all pages, figures, equations, and tables. Preserve source code, environment specification, derived records, and third-party data acquisition instructions without redistributing restricted medical images.

Use a focused review proportional to actual scientific and engineering changes; do not treat an older audit or a smoke run as validation of new experiments. Document any unresolved limitation. Keep the current Array submission active and submit a revision only through an authorized journal workflow after the package is ready.

**Completion criteria:** the core comparison and screening control have complete records; the strongest supported conclusion is explicit; independent acquired-image validation is either completed or transparently unavailable; manuscript and supplement agree; remaining review requests and limitations are listed. A negative result can satisfy this plan if it is fully reported and the claims are corrected.

## Execution order and scope

Start with baseline preservation and protocol/data feasibility. Qualify access and geometry before building a new adapter or purchasing compute. Then implement and test the minimum harness extension, measure pilot cost, run the fixed core matrix and controls, and revise from the validated results.

No calendar or GPU-hour promise is made before the data feasibility check and pilot. Cohort size, a defensible accuracy margin if one is needed, compatible external data, and available free compute are the principal open decisions. Increasing synthetic samples, adding many random restarts, or polishing presentation cannot substitute for those decisions.

Deferred: clinical deployment studies, new prospective patient collection, learned pose-initialization systems, exhaustive parameter sweeps, and unrelated renderer redesigns.
