# Fourier training-loss speed: measured gain, unresolved prediction variability

Completed 5 December 2026 through Colab CLI on one physical T4. Replacing the gradient-enabled predicted-image renderer in native XVR with PoU-FVR using 2×2×2 blocks (Fourier2) reduced full training-step time on both exposed CTs. The saving survives charged setup over 32 updates. Prediction quality varies markedly between identical-seed Fourier repeats, however, and memory failures prevented the frozen 500-update comparison. This demonstrates computational throughput in a short pilot, not faster convergence or a quality-preserving learning improvement.

## Runtime result

Numbers below are medians across the two counterbalanced worker repeats. Speed ratios divide those medians; setup-plus-loop includes all 32 updates, validation, hashes and journals. Steady-step medians use measured updates 11–32. Both repetitions use the same seed, not independent patients or statistical replicates.

| CT and comparison | Native steady step (s) | Fourier steady step (s) | Step speedup | Native setup + loop (s) | Fourier setup + loop (s) | Total saving |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Pelvis: cached native vs Fourier2 | 0.986 | 0.530 | 1.86x | 45.73 | 36.55 | 20.1% |
| Femur: uncached native vs Fourier2 | 1.139 | 0.557 | 2.04x | 60.48 | 51.55 | 14.8% |

The femur comparison includes Fourier's native-density cache because both cached-native workers failed. It does not isolate the Fourier contribution as cleanly as the pelvis comparison. The pelvis Fourier step medians were 0.531/0.528 s versus 0.965/1.007 s for cached native; femur medians were 0.554/0.560 s versus 1.139/1.138 s for uncached native.

External whole-worker medians, including startup, verification, acquired inference and checkpoint export, were 60.37→51.92 s on pelvis and 74.01→69.30 s on femur. The latter saving was inconsistent: Fourier's second femur worker took 74.85 s versus 74.22 s for its uncached-native counterpart. These are 32-update costs; no 500-update speed ratio was measured.

The configuration with 4×4×4 blocks illustrates the setup tradeoff: on pelvis its steady step was 0.663 s, but setup-plus-loop was 54.04 s versus 45.73 s for cached native. A faster update alone did not make this short run faster overall.

![Runtime and acquired initialization error for the two counterbalanced repeats](../../outputs/fourier-training-speed-20261204/speed-quality.png)

Each point is a complete 32-update worker. Colours and markers identify methods; 1/2 label original/reversed execution order. Lines connect repeated runs, not independent subjects or confidence intervals. Vertical values are medians over four exposed acquired views, before registration refinement; they do not capture every-view or synthetic-validation failures. [Vector PDF](../../outputs/fourier-training-speed-20261204/speed-quality.pdf) and [SVG](../../outputs/fourier-training-speed-20261204/speed-quality.svg) are available.

## Prediction quality and repeatability

Native repeats produced identical final model hashes on each CT. Pelvis native/cache models also matched exactly. Fourier repeats shared initial model, optimizer and scheduler states and identical target/input/pose/contrast streams, but final weights and predictions differed.

| CT | Native acquired median, both repeats (mm) | Fourier2 acquired medians (mm) | Native synthetic median (mm) | Fourier2 synthetic medians (mm) |
| --- | ---: | ---: | ---: | ---: |
| Pelvis | 45.34 | 33.30 /58.54 | 56.11 | 64.71 /61.68 |
| Femur | 114.26 | 109.96 /71.19 | 121.67 | 97.49 /86.29 |

The frozen descriptive limits require synthetic-median degradation ≤0.5 mm, median paired acquired-view degradation ≤0.5 mm and every acquired-view degradation ≤1 mm. Pelvis Fourier2 fails in both repeats; femur fails in the first repeat despite its improved median. One acquired femur view worsened 25.33 mm in that repeat. Only the second femur repeat met all descriptive limits. These limits are not clinical equivalence, and these large absolute initialization errors are not converged published-XVR results.

The cause of Fourier repeat variability has not been localized. Do not attribute it to a particular kernel or equate finite, nonzero image gradients with accurate or repeatable gradients. Earlier derivative-qualification limitations remain unchanged. The next useful learning investigation is reproducible Fourier backward/optimization behaviour, followed by matched-quality training cost; raw renderer speed alone does not settle it.

## Failures and separate allocator diagnostic

All 16 pilot attempts remain in the archive: 12 completed workers, two cached-native femur CUDA OOM failures on update 2, and two Fourier4 femur workers terminated with exit−9 before returning a summary. The latter reached approximately 10.91 GiB sampled process-tree RSS; host-memory pressure is plausible but not confirmed. They must not be relabelled as measured GPU OOMs.

The completed workers provide 384 accepted updates; the two failed cached workers returned one measured update each. The pilot also recorded 14 discarded restoring warmup updates. The admission decision correctly remains `incomplete_or_unpaired_pilot`; no configuration was admitted to 500 updates. This is an incomplete pilot, not a negative finding of no Fourier speedup.

A separately declared diagnostic reran only the failed cached-native femur workload with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`. All 32 updates completed in 71.65 s whole-worker time, with an 11.97 GiB sampled GPU peak. Initial/input/source receipts and the final model hash matched the original uncached-native femur worker exactly. This supports a feasible allocator workaround for this execution, not a 500-update guarantee or proof that fragmentation was the sole cause. The probe does not replace failed pilot rows and its timing is not compared across allocator modes. See the [diagnostic plan](../plans/2026-12-05-fourier-training-allocator-probe.md), [verified result](../evidence/2026-12-05-fourier-training-allocator-probe.json) and [PyTorch allocator documentation](https://docs.pytorch.org/docs/2.15/notes/cuda.html#optimizing-memory-usage-with-pytorch-cuda-alloc-conf).

## Reproducibility and boundaries

- [Frozen speed protocol](../plans/2026-12-04-fourier-training-speed.md), source `dfba715caf2114f23eb7137b091eb0b101ab29a7`; execution snapshot `fb5da32762584fc223a162f87535146623426ed9`. The 153 source files, exact archive/Git blobs, executed imports, upstream bytes, public input hashes, worker journals, resource/result bindings, comparisons and admission decision were independently checked.
- [Pinned native XVR Trainer](https://github.com/eigenvivek/xvr/blob/e5d135ca1aa3deb8eb4989dbbbd12d8277128b6c/src/xvr/model/trainer.py), batch 16, 128-pixel images, 500 ray samples, eager NCC + 0.01 geodesic loss, Adam, seed 20261205, 500-update LR horizon and 10-update LR warmup. Original pelvis/femur camera, crop, background subtraction and patient warp conventions remain distinct. Fourier uses 64 samples per block axis, padding 2 and FP32 real/imaginary spectra. Both target generation and acquired inference remain native. No acquired-quality tuning selected a configuration.
- Restoring warmup checked actual optimizer advancement and exact model/optimizer/scheduler restoration. Every completed Fourier update exercised Triton slice and pinhole-warp forward/backward paths and had a finite image-loss gradient. Setup includes FFT, warmup, initial validation and receipt finalization; GPU-event intervals are secondary diagnostics. Sampled resource peaks can miss short transients.
- GPU `GPU-cb6d4ee8-5842-6764-aa3b-70d40e56b06c`, driver 580.82.07. Actual package/runtime settings are in [machine-readable evidence](../evidence/2026-12-04-fourier-training-speed.json). Controller 956.58 s; preparation plus launch 1039.18 s. Private collection and the separate diagnostic are outside that pilot launch total.
- [Final public archive](../../outputs/fourier-training-speed-20261204/final-evidence.zip): 2,421,787 bytes, SHA256 `a875ec27c28c5cc74774ab39ea9e3006181c10d4da951cbbb8cd96542c896c0b`. The [allocator archive](../../outputs/fourier-training-speed-20261204/allocator-probe-evidence.zip) is separately hashed in its evidence JSON. [Verification tools](../../outputs/fourier-training-speed-20261204/verification-tools.zip) reproduce the checks and figure. Thirteen checkpoints were retained outside Git; every digest matches its public worker summary. [Artifact verification](../evidence/2026-12-05-fourier-training-artifact-verification.json).
- An initial preparation-parser failure produced no training updates and is retained in [attempt1](../../outputs/fourier-training-speed-20261204/attempt1-evidence.zip). A subsequent incomplete run finished before the chat resumed; its temporary VM expired before collection. Only its [launch receipt](../../outputs/fourier-training-speed-20261204/attempt2-launch-receipt.json) survives, so none of its worker timings or update counts contribute to these results. The collected rerun uses the same fixed source/settings and a different physical T4.
- Deep review `aud_0KpVPKL6Bb` completed with four reviewers. All 28 findings were adjudicated in `adj-DJCau44HQCgdyWAU`: 24 fixed, 4 rejected with primary-source evidence; [disposition record](2026-12-04-fourier-training-speed-adjudication.md). No second audit was run for this logical change. Focused regression tests and Python 3.10–3.13 clean CI passed for the measured source. Semgrep was unavailable; no SAST pass is claimed.
- The owned runtime was released after automatic collection; final live balance 71.39 existing compute units, no active assignments and 0 units/hour. No purchases, emails, portal changes, primary manuscript/Figure 1 edits or changes to the production renderer/frozen journal measurements were made.
