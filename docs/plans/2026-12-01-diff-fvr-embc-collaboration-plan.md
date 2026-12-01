# Diff-FVR × Jinhao Wang: EMBC 2027 collaboration plan

Updated 1 December 2026 after the collaboration meeting. This plan records the owner's meeting decisions and separates verified evidence from proposed work. It does not withdraw or replace the active Array submission, submit a conference paper, send invitations or email, or authorize purchases.

## Target and publication scope

The collaboration targets the 49th IEEE EMBC in Singapore, 11–15 July 2027. The official full-paper deadline is **24 January 2027, 23:59 Anywhere on Earth** (25 January, 12:59 CET). From 1 December there are 54 days, or seven weeks and five days. The format is **four technical pages plus a fifth reference page, at most 20 references**, not four pages total. Sources: [important dates](https://embc.embs.org/2027/important-dates/), [call for papers](https://embc.embs.org/2027/papers/), [author guidelines](https://embc.embs.org/2027/author-guidelines/).

The owner is first author. Jinhao aims to be corresponding author, with the agreed supervisor participation to be confirmed through names, affiliations and contributions. Work is remote, coordinated by email and Overleaf/Git rather than scheduled weekly meetings. Travel support is a conditional offer if accepted, not a confirmed budget or booking authorization.

**First decision:** define an EMBC contribution distinct from Array manuscript ARRAY-D-26-08644. EMBC requires original work that is not under review elsewhere. Do not submit a shortened version of the active journal manuscript. The recommended new direction is integration with a learned initializer or patient-specific training pipeline, with measured registration/training accuracy–cost tradeoffs. The existing optimization-based coverage expansion supplies methodological grounding and potential supporting evidence, but broader validation alone must not be assumed to resolve manuscript overlap. If learned integration is infeasible, agree a genuinely distinct alternative contribution before proceeding toward submission.

The owner subsequently confirmed interest in using XVR's data and using our renderer to improve the learning pipeline. The source-level experiment design, public-template distinction and training compatibility checks are in `docs/XVR_DATA_AND_LEARNING_20261201.md`. The first proposed change is the predicted-image rendering branch with fixed spatial training targets; this has not yet been implemented or measured.

## Questions already resolved from source

| Meeting question | Verified answer | Owning evidence |
|---|---|---|
| Where does 1.069 mm come from? | Earlier exp31 mean world-frame fiducial mTRE, 18 starts nested in six DeepFluoro specimens; hybrid PoU-Triton plus DiffDRR polish on A100. It is not the nanodrr-hybrid result or the full XVR pipeline. | `outputs/exp31_deepfluoro_gpu_summary.csv`, all-six-subjects hybrid row; `README.md` earlier A100 table |
| How were those starts obtained? | Synthetic perturbations of the supplied reference pose. First start: independent Euler components within ±0.055 rad and translation components within ±7 mm; other two starts: ±0.11 rad and ±12 mm. The relative second-view pose also comes from the annotations. | `experiments/exp31_deepfluoro_gpu_cohort.py`, `run_cohort`, lines 300–312 |
| What does the current journal harness do? | Still a reference-centered perturbation/capture-range study with known relative biplanar geometry. J34 has four starts per specimen and six methods; J35 expands views/subjects and adds a random-four control. Neither is an end-to-end learned-initialization evaluation. | `experiments/exp34_journal_replication.py`, initial/relative pose construction; `experiments/journal_protocol.py` |
| Does XVR use a learned initializer? | The pinned published DeepFluoro experiment scripts call `xvr register model` with a checkpoint. `ModelPose` runs `predict_pose` on the acquired image, corrects the volume frame if a warp is supplied, then initializes iterative registration. The library also supports fixed/DICOM/restart initializers, so name the actual experimental mode. | [pinned DeepFluoro script](https://github.com/eigenvivek/xvr/blob/e5d135ca1aa3deb8eb4989dbbbd12d8277128b6c/experiments/scripts/deepfluoro/register/de_novo.sh), [ModelPose](https://github.com/eigenvivek/xvr/blob/e5d135ca1aa3deb8eb4989dbbbd12d8277128b6c/src/xvr/register/initializers.py), [inference](https://github.com/eigenvivek/xvr/blob/e5d135ca1aa3deb8eb4989dbbbd12d8277128b6c/src/xvr/model/inference.py) |

These are source/record checks, not a fresh reproduction of exp31 or XVR. The 1.069 mm historical number must not replace the corrected J34 baseline. Also keep world-frame mTRE distinct from XVR's reported camera-frame metric; the upstream evaluator now provides both, plus projection metrics. It is not valid to compare numbers solely because both are called mTRE.

Use the phrase **complete registration search** for optimization latency. A forward rendering time, backward pass, complete optimizer, discarded warmup, repeated benchmark batch and real acquired image sequence are different quantities. Do not attribute all DiffDRR cost to precomputation, claim the historical worker batch was a clinical sequence, or use a milliseconds-per-image number as a full-registration comparison. Fourier preparation also has a setup cost.

## Prioritized work

### 1–3 December: lock claims and the new paper question

- Share a short technical clarification with Jinhao after the owner approves sending: the 1.069 mm provenance, perturbation initialization, reference-derived relative geometry and current limitations. Include actual artifact links rather than a new headline accuracy claim.
- Agree whether the new contribution is faster patient-specific model training, faster refinement from the same learned initializer, or both. State one primary hypothesis and a fallback before large runs. Avoid trying to establish every angle in four technical pages.
- Compare the proposed EMBC outline with the submitted Array paper and document the distinct contribution and reused material. Resolve the publication route before submission preparation.
- Create the private Overleaf project from the official EMBC template, add a paper skeleton and figures/tables placeholders, confirm existing Git entitlement, and invite the agreed collaborators only when that action is explicitly requested. Do not buy an Overleaf plan or share a project publicly. Keep a versioned local/Git mirror.

### 4–10 December: complete rigid benchmark qualification and public-data expansion

- Finish the active source-review remediation, freeze and bounded GPU run: 13 new DeepFluoro pairs plus four untouched Femur specimens, with Femur01 reserved for adapter development. Keep all failed attempts and avoid resampling cases based on results.
- Compare 64-candidate spatial search, Fourier screening plus four-candidate spatial polish, and random initial four with the same spatial polish. The last control tests the value of the complete screening/search stage; it does not isolate ranking from 35 screening optimization steps.
- Report independent anatomy separately from additional views. Treat Femur as bone-anatomy/acquisition transfer and Ljubljana as a separate DSA modality qualification. Do not force the square bone adapter onto rectangular DSA images or tune conventions using final-test targets/reference poses.
- Use a small GPU pilot to measure setup, compilation/warmup, forward/backward, optimizer, worker memory and total cost. The owner has authorized **at most five existing Colab compute units, no purchases** for this pilot/bounded evaluation; monitor the account balance. Estimate expensive DiffDRR subsets before committing to them.

### 11–17 December: qualify learned initialization and one training integration

- Pin the XVR code, checkpoint and actual experiment settings. Reproduce one non-test case with its published learned initializer and spatial refinement. Save the predicted initial pose and all timing stages. Do not substitute reference-centered perturbations for that prediction.
- Feed the **same saved learned initial poses** to the spatial and Fourier/hybrid refinement arms. This isolates refinement while preserving an end-to-end interpretation. Compare initial and final errors, failures and runtime; add the initializer cost to end-to-end totals.
- For a training-loss/renderer integration, qualify the perspective approximation and pose derivatives on independent synthetic fixtures first, then run one development CT. Hold model architecture, sampled poses, augmentation, optimizer, batch size and stopping/compute budget fixed across renderer arms. A faster epoch is insufficient if pose prediction deteriorates.
- Measure CPU and GPU separately on named hardware. The pinned XVR inference implementation contains explicit `.cuda()` calls; CPU support must be implemented and verified rather than inferred from the package's platform support. CPU feasibility is not yet a surgical-edge-device validation.
- Make a go/no-go decision on the learned-training angle by 17 December from correctness, reproducibility and measured compute cost. No unbounded training or extra paid quota is implied by this plan.

### 18 December–7 January: freeze evaluation and build the paper alongside it

- Reserve untouched patients/specimens before any renderer or training adaptation. Report development and final evaluation separately. Reference annotations are for scoring and explicitly declared perturbation studies, not undisclosed initialization or convention tuning.
- Produce three compact figures: pipeline/initialization and timing boundaries; per-specimen accuracy/success versus computational cost; and learning convergence versus elapsed time if that angle qualifies. Show setup and warm costs and include failures.
- Draft Methods and the experimental protocol immediately; add Results only from validated, hash-bound records. Update the abstract and conclusions after the evidence settles.
- Ask Jinhao for only the example cases his group is permitted to share, with explicit coordinate/calibration/reference documentation and permitted processing. Do not expect full knee-dataset access. The group can run the public code on its restricted data and return permitted numerical evidence/configuration without transferring that data to external tools.

### 8–24 January: review and submit a frozen contribution

- 8 January: complete internal draft with real figures and a claim-to-evidence table for all co-authors.
- 15 January: freeze experiments and resolve all numerical/provenance questions; avoid adding a new modality or training objective in the final week.
- 20 January: internal submission-ready deadline; verify the official template, page/reference limits, corresponding-author/presenter responsibilities and reciprocal-review requirement. Record AI assistance according to EMBC's published disclosure policy and have the authors verify every scientific claim and citation.
- 24 January AoE: submit only the agreed distinct, eligible manuscript after owner/co-author approval. No portal action is authorized by this planning document.

## Immediate deliverables

1. A one-page initialization/metric clarification with the exact exp31/J34/XVR distinctions above.
2. The completed public-data qualification and bounded-evaluation artifacts, including failures and compute consumption.
3. An agreed EMBC-versus-Array scope statement and a private manuscript skeleton.
4. A single-case learned-initializer/training integration feasibility report before expanding that new experiment.

Still unperformed: collaborator email/invitation, Overleaf project creation, XVR reproduction/training, restricted knee-data processing, conference submission and travel booking. These must not be described as completed from meeting notes alone.
