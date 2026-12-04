# Native contrast caching: completed learning investigation

Exact density caching reduced measured native-XVR training cost, but the frozen joint improvement criterion failed. All four pairs ran faster; none satisfied every prediction-quality limit. This is exploratory timing evidence, not a demonstrated quality-preserving neural improvement or a Fourier replacement training loss.

Protocol: [frozen study](../plans/2026-12-03-native-contrast-cache.md). Executed source: `beac732fb19741db512d4dcabc04c7b6b3a74307`. Full numerical record: [evidence JSON](../evidence/2026-12-04-native-cache.json).

## Design and execution

One exposed development CT each from DeepFluoro and Femur, two frozen seeds, native/cached arms in reversed order by seed, and one additional native repeat per CT at the first seed. All ten 500-update main jobs and four eight-update integrations completed: 5,000 main and 32 integration updates, with no main failure or deferral. No independent anatomy was added. Four fixed acquired views per CT were reused across models; synthetic validation used 32 fixed native renders per seed, with visibility retained and explicit training-pose overlap rejection. These are learned initializations before spatial refinement.

Both arms used the pinned XVR Trainer.step, native spatial target/prediction renderer, NCC + 0.01 geodesic loss, ResNet34 with group normalization, batch 16, H128, 500 spatial samples, lr 0.001, ten-update warmup, augmentation probability 0.333, public foundation and CT-only warp. Both unwrapped the eager native loss to exclude compiler setup. This resource-adapted schedule does not reproduce published XVR training. Only HU-to-density conversion changed.

## Complete paired results

Runtime includes cache/trainer setup and the complete training loop, including identical observers, hashes, overlap checks, update journals and in-loop validation. It excludes later acquired evaluation and checkpoint export; complete process-wall measurements are reported separately below. Saving is 100 × (1 − cached/native), not the preprocessing speedup.

| Development CT / seed | Training + setup native / cached (s) | Saving | Acquired median native / cached (mm) | Synthetic median native / cached (mm) |
|---|---:|---:|---:|---:|
| deepfluoro01 / 20261203 | 186.81 / 179.70 | 3.80% | 24.15 / 29.36 | 16.29 / 17.96 |
| deepfluoro01 / 20261204 | 186.99 / 173.21 | 7.37% | 33.03 / 26.32 | 20.42 / 18.69 |
| femur01 / 20261203 | 221.92 / 198.79 | 10.42% | 28.41 / 51.31 | 34.71 / 34.21 |
| femur01 / 20261204 | 230.40 / 205.15 | 10.96% | 84.20 / 60.12 | 26.65 / 37.99 |

![Paired training cost and initialization error](../../outputs/native-cache-20261203/cost-quality.png)

Every pair met the frozen minimum 2% timing-saving threshold. None met all quality limits: median acquired and synthetic worsening at most 0.5 mm and every acquired-view worsening at most 1 mm. The first seed worsened acquired medians on both CTs. In the second seed, acquired medians improved, but individual views still worsened; Femur synthetic median also worsened by 11.34 mm. These are engineering guards, not clinical or statistical noninferiority margins. No best checkpoint, view, seed or schedule was selected from acquired outcomes.

## Native-repeat controls

| CT | Original / repeated native acquired median (mm) | Largest absolute per-view difference (mm) | Relative L2 model-state difference |
|---|---:|---:|---:|
| deepfluoro01 | 24.15 / 24.92 | 12.48 | 0.1127 |
| femur01 | 28.41 / 16.85 | 41.18 | 0.1118 |

Native repeats also failed the quality guards. Native/cache relative model-state differences were 0.1102–0.1156, compared with 0.1127/0.1118 for native repeats. This is comparable scale in this sample, not proof that the cache has no effect or that all variability comes from one kernel. The study cannot attribute final-error differences to the cache reliably, establish equivalence, or show better neural convergence.

## Numerical qualification and preprocessing

Initial strict image-byte qualification failed and is preserved. The layout/control probe found zero density error and identical strides, while repeated rendering of the identical native tensor also differed by about 4e-8 relative L2. The pinned renderer uses CUDA scatter_add_; [PyTorch documents possible CUDA nondeterminism](https://docs.pytorch.org/docs/stable/generated/torch.Tensor.scatter_add_.html). This identifies a source of native rendering variation, not the sole cause of whole-training divergence.

Before any training outcome, the protocol documented numerical image tolerances and added native repeats. Density equality remained strict: all 37 contrasts on both real CTs were byte-identical. Full native losses matched; pose-gradient relative errors were 3.30e-6 and1.32e-6. All revised image, mask/visibility, full-loss and gradient gates passed.

| CT | Median native / cached conversion (ms) | Component speedup | Cache setup (s) | Break-even updates | Two cached basis tensors (MiB) |
|---|---:|---:|---:|---:|---:|
| deepfluoro01 | 19.555 / 3.294 | 5.94× | 0.102 | 6.28 | 204.0 |
| femur01 | 55.768 / 10.686 | 5.22× | 0.093 | 2.06 | 678.2 |

Interleaved conversion measurements used five warmups and three rounds with reversed native/cache order. Basis memory excludes tiny scalar tensors; the cache has a real storage cost even when sampled whole-process peaks coincide.

## Full resources and provenance

| CT / seed | Complete worker wall native / cached (s) | Peak GPU native / cached (GiB) | Peak process-tree RSS native / cached (GiB) |
|---|---:|---:|---:|
| deepfluoro01 / 20261203 | 201.94 / 193.69 | 8.07 / 8.07 | 3.18 / 3.18 |
| deepfluoro01 / 20261204 | 199.80 / 187.54 | 8.07 / 8.07 | 3.18 / 3.18 |
| femur01 / 20261203 | 237.47 / 213.79 | 9.41 / 9.41 | 4.94 / 4.94 |
| femur01 / 20261204 | 244.88 / 219.52 | 9.41 / 9.41 | 4.94 / 4.94 |

All 16 revised profiled workers passed telemetry checks on Tesla T4 `GPU-db1e9804-1a18-e232-04cb-d53af0d35fb3`; sampled peaks may miss transients and process-tree RSS can double-count shared pages. Main controller elapsed 2152.96 s against a measured-cost estimate 5330.75 s and 7,200 s bound. Packages: PyTorch 2.14.1+cu130, DiffDRR 0.6.1, NumPy 2.4.6, timm 1.0.31; full environment freeze is archived.

All 118 execution-snapshot files, including every src/experiments/tests file, were independently matched to the origin commit after CRLF-to-LF normalization. Exact original CRLF bytes are preserved in the source archive, and all qualification/integration/main identities and archive bytes match exactly. The deployment snapshot excludes nonexecuted repository data, other documents and root demo/CI drivers; it is not the complete 665-file public tree. The execution Git snapshot is 0af931e401d89f1d5c8252b34d7d9324a60216ce; the source archive SHA-256 is 706e0c9873176864c69560d8569983d71ca585f3d61e8b291f8c993e78f4abd4.

Independent verification checked source membership/content, archive hashes/CRC, all worker result hashes, same physical GPU, complete update/dispatch counts, all finite metric journals and recomputed four paired verdicts plus both native controls. The 25 cache/protocol unit tests and four-module compile check pass. Deep source audit aud_HfJhvciKhW was adjudicated as adj-UcGvoO95bTpsPrqz with 12 merged findings addressed. Post-run Semgrep 1.188.0 p/python scanned all four new execution modules with zero findings/errors; metrics were off, no login/CI upload, and installation was isolated after training.

Three public numerical/log/source archives are hash-bound in the evidence JSON. They contain no dataset images or model weights, including inside the execution source archive. Fourteen checkpoint files are secured in two independently hash-verified private archives outside Git; each checkpoint index matches its public summary hash. Colab dfvr-native-cache is stopped, with zero active assignments and zero usage rate. Observed account balance changed 82.32→80.85 existing units; this is an account-level observation, not isolated per-worker billing. No purchase was made.

## Interpretation and next technical requirement

The exact contrast-density decomposition is a useful implementation optimization, with measured complete-loop savings on these settings. The frozen overall improvement verdict remains false because prediction preservation and native-repeat stability were not established. Treat the outcome as promising execution-cost evidence and unstable short-run learning, not an accuracy gain or proof of quality equivalence. No model used a Fourier replacement loss.

Before a quality-preserving learning claim, establish a reproducible native optimization baseline and quantify seed/run variability over an adequately converged schedule on a development/evaluation split. Any further comparison must retain all views, use independent anatomy for external validation and be frozen before outcomes. The present results do not authorize favorable-seed selection, post hoc tolerance relaxation or a clinical/generalization claim. The previous negative Fourier-input pilot, primary registration cohorts, submitted Array manuscript, frozen J34 measurements and the manuscript Figure 1 remain unchanged.
