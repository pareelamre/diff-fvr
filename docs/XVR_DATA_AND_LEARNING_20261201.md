# XVR datasets and a Fourier-rendering learning experiment

Source inspection and public-data inventory, 1 December 2026. This is a proposed experiment, not evidence that Fourier rendering already improves training or real-image registration. Source code is pinned to XVR `e5d135ca1aa3deb8eb4989dbbbd12d8277128b6c`; dataset metadata to `eigenvivek/xvr-data` revision `7a46053ffba5cd3e10779b27cb0d010d0c06178b`.

## The data we can use

| Hosted component | Verified inventory | Role in our work |
|---|---|---|
| DeepFluoro | Six specimens, 366 acquired views | Existing development data; additional views and a first learning-adapter prototype |
| Femur | Five specimens, 49 acquired views | Independent bone dataset; subject01 development, subjects02–05 reserved final rigid evaluation |
| Ljubljana | Ten subjects, 20 acquired-view metadata files | Cerebral angiography/DSA transfer; requires separate intensity and predominantly rectangular-camera qualification |
| WBCT | One public CT template, one mask and README; 433,363,291 bytes total | Coordinate-frame/template resource, not a fourth independent acquired-X-ray evaluation cohort |

The [dataset card](https://huggingface.co/datasets/eigenvivek/xvr-data/blob/main/README.md) identifies the first three registration datasets and their original references/licenses. The [XVR reproduction instructions](https://github.com/eigenvivek/xvr#experiments) run three datasets and three checkpoint strategies: patient-specific de novo, finetuned and foundation. Do not count these nine configurations as nine datasets or independent subjects.

The WBCT README identifies the public template as **defaced AutoPET subject PETCT_f1ca0f7c4c**, not the original restricted training template. It describes DICOM-to-NIfTI conversion, centering and MOOSE-Z bone masks, and states CC BY 4.0 for the defaced images. Source: [pinned WBCT README](https://huggingface.co/datasets/eigenvivek/xvr-data/blob/7a46053ffba5cd3e10779b27cb0d010d0c06178b/wbct/README.md). The hosted volume is 432,079,889 bytes and the mask 1,282,460 bytes; it has been inventoried, not downloaded or evaluated here. Exact original foundation pretraining must not be claimed from this one public template.

DeepFluoro is CC BY-NC 4.0; the hosted Femur and Ljubljana remixes are described as author-permitted under their original CC BY-NC-ND 4.0 licenses. Preserve attribution and original licenses. Raw volumes/radiographs do not belong in Git, a paper repository, an audit request or public notebook outputs.

The acquired bone inputs and additional-view selection already exist in `outputs/coverage-20261130/acquisition-v4`. The bone case identities are unchanged from the earlier outcome-independent roster. More DeepFluoro views improve view coverage, not independent anatomy. Ljubljana is inventory only; its images have not been treated as compatible bone validation.

## Separate dataset profiles before evaluation

The published scripts use substantially different geometries and pose priors. These are **nominal synthetic training cameras**, not replacements for each acquired image's calibration. Angles below are ZXY Euler degrees; translations and detector pitch are millimetres. They must not be copied into J34's ZYX reference-perturbation protocol.

| Training profile | Rotation ranges r1 / r2 / r3 | Translation ranges tx / ty / tz | SDD / height / pixel pitch |
|---|---|---|---|
| DeepFluoro pelvis | 135–225 / −45–45 / −15–15 | −150–150 / 450–1000 / −150–150 | 1020 / 128 / 2.1764375 |
| Femur | 75–270 / −20–20 / −20–20 | −75–75 / 650–950 / 0–100 | 1150 / 128 / 2.31796875 |
| Ljubljana vessels | −45–105 / −5–5 / −5–5 | −25–25 / 700–800 / −25–25 | 1250 / 128 / 2.31 |

Pinned source scripts and explicit flags, with source hashes, are saved in `outputs/xvr-learning-20261201/published-parameters.json`. This records shell arguments, not fully resolved CLI defaults. Published de novo training uses 30,000 iterations; finetuning uses 500 iterations from the WBCT checkpoint with a case warp. Both explicitly set Hausdorff weight to zero. Ljubljana training supplies no CT mask argument; its effective foreground/loss behaviour must be checked separately.

Preprocessing and registration also differ:

- **Pelvis:** upstream registration uses selected bone labels, crop 100, scales 24/12/6 and linearization.
- **Femur:** crop 20, scales 16/8/4, linearization, background subtraction and equalization normally apply, followed by a separate restart stage. **Subject04 is already linearized:** the first stage disables all three operations and the restart has its own equalization/crop settings. Our coverage runner rejects that case until a separate intensity adapter is qualified. Its reserved case remains in the planned roster and is not silently discarded.
- **Vessels:** Ljubljana is paired 2D/3D DSA, predominantly rectangular detectors, without the bone CT mask supplied in those scripts. Upstream excludes maximum-intensity projection files and uses different pose ranges and image processing. It remains inventory-only in our current harness.

Source: pinned [pelvis](https://github.com/eigenvivek/xvr/blob/e5d135ca1aa3deb8eb4989dbbbd12d8277128b6c/experiments/scripts/deepfluoro/register/de_novo.sh), [femur](https://github.com/eigenvivek/xvr/blob/e5d135ca1aa3deb8eb4989dbbbd12d8277128b6c/experiments/scripts/femur/register/de_novo.sh) and [vessel](https://github.com/eigenvivek/xvr/blob/e5d135ca1aa3deb8eb4989dbbbd12d8277128b6c/experiments/scripts/ljubljana/register/de_novo.sh) registration scripts. Their differing stage counts also affect end-to-end time.

For each dataset, qualify coordinates, units, detector geometry, polarity/log transform, density or contrast model, masks, image normalization, crop, resolution and optimizer settings on designated development inputs. Freeze the resulting profile before final acquired-view outcomes. Never choose preprocessing by whichever held-out reference-pose score looks best. For learning, also freeze pose sampling, augmentation and all active loss weights across both rendering arms.

DeepFluoro01 and Femur01 development masks were acquired and content-verified; their shapes and affines match their existing CTs. The manifest is `outputs/xvr-learning-20261201/development-mask-manifest.json`. This is input qualification only, not a trained model or registration result.

## Where our renderer could enter learning

DiffDRR is the rendering component; **XVR and DiffPose are learning/registration pipelines using differentiable rendering**. The pinned [XVR trainer](https://github.com/eigenvivek/xvr/blob/e5d135ca1aa3deb8eb4989dbbbd12d8277128b6c/src/xvr/model/trainer.py) has two rendering roles:

1. Sample synthetic poses and generate training X-rays without renderer gradients.
2. Predict poses with the network, render those predictions with gradients, and form image/mask/pose losses before updating the network.

Its implementation traces camera rays through `grid_sample` and accumulates channels in `render_samples`; it is not sufficient to replace only a `DRR.forward` call elsewhere. The [loss](https://github.com/eigenvivek/xvr/blob/e5d135ca1aa3deb8eb4989dbbbd12d8277128b6c/src/xvr/model/loss.py) includes image NCC, geodesic pose error, Dice and Hausdorff mask terms. An image-only Fourier projection is therefore not a complete drop-in replacement for the published training objective.

**Recommended first hypothesis:** with spatially rendered training targets fixed, a Fourier/PoU predicted-image branch can reduce training time to a predeclared pose-accuracy target without an unacceptable loss on held-out acquired radiographs. This is an accuracy–cost hypothesis; neither faster iterations nor better final error has been demonstrated yet.

Start with a fixed, patient-specific bone CT. That setting gives the FFT/preparation cost a chance to amortize. Whole-body foundation training with many changing volumes or random CT patches is a later problem, because preparation may recur on each input.

## Minimum informative experiment

1. **Qualify the adapter:** use DeepFluoro or Femur01 development inputs only. Match camera conventions, units, cropping, density, image scale and field of view. Verify all six pose derivatives against finite differences, then compare loss-gradient directions with the spatial renderer over declared pose ranges. Preserve a deterministic synthetic fixture independent of final acquired-image targets.
2. **Reproduce the learning baseline:** pin the XVR checkpoint/training configuration and establish a short, successful original loop. Disable external image logging. Record initialization, target generation, all loss terms, sample rejection, batch size, iterations and the effective dependency environment.
3. **Hold targets fixed:** use the same spatially generated targets, sampled poses, augmentation draws, initial network weights and optimizer settings across arms. First isolate the predicted-image renderer. Do not generate both target and prediction with the same approximation and interpret low training loss as validation against real X-rays.
4. **Preserve loss comparability:** an initial gradient/correctness probe may retain spatial mask rendering while swapping the predicted intensity image. This is not automatically a speedup. For a useful speed experiment, either support the required projected channels/masks or use a clearly labelled NCC+geodesic ablation with those same terms in both baseline and proposed arms, while retaining the original full-loss baseline separately. Do not silently drop segmentation losses only from the proposed method.
5. **Measure learning, not only projection:** report elapsed training time to a fixed validation-error target, final error at equal wall time, final error at equal updates, failures, preparation/compile costs and memory. Evaluate learned initialization before refinement and the complete registration after identical refinement. Use the same error definition and the same acquired views for all arms.
6. **Expand only after feasibility:** freeze the protocol before final specimens/views are evaluated. Train/test distinctions for patient-specific methods must be explicit: fitting on a test patient's CT with synthetic poses is part of that workflow, while tuning on the held-out acquired X-ray reference poses is not. It does not demonstrate a network that generalizes to completely unseen CTs without fitting.

## Compatibility risks to resolve before a speed claim

- **Contrast augmentation changes the volume being projected.** XVR samples a bone-attenuation multiplier every step before converting HU to normalized density. A Fourier cache built once for one density volume would change the augmentation if reused blindly. A validated decomposition into cached density bases may help because projection is linear, but density normalization and sample/mask thresholds must remain equivalent. Recomputing the FFT each step is also a valid measured baseline and may eliminate the benefit.
- **Segmentation and visibility are part of training.** Per-label accumulation and sample-keep masks affect both losses and accepted training distributions. A faster image renderer with different retained examples is not a controlled comparison.
- **The perspective approximation may work differently across wide pose ranges.** Good local screening does not establish a good learning signal over the full training-pose distribution.
- **CPU needs actual implementation work.** The pinned trainer, inference and module initialization contain explicit CUDA calls. Desktop CPU, Apple MPS and a surgical edge device are separate measured platforms, not interchangeable claims.
- **The spatial comparator must be competitive.** Use the actual pinned XVR rendering path and an efficient nanodrr comparison where it supports the same objective/derivatives. Keep hardware, resolution, precision and batching visible. Do not compare only with an inefficient full-search configuration to claim universal renderer superiority.

## Paper positioning and current status

This learning integration could provide a distinct EMBC collaboration contribution beyond the Array paper's optimization/screening study, subject to agreement on manuscript overlap. The earlier **1.069 mm** number remains an exp31 perturbation result (18 starts, six specimens, PoU plus DiffDRR), not evidence for the proposed learned pipeline.

Completed here: pinned-source inspection, three registration-dataset inventories, dataset-specific profile extraction, development-mask qualification, identification of the public WBCT template and the two training rendering roles. Still pending: a working learning adapter, gradient qualification in that adapter, baseline training reproduction and comparative training outcomes. Colab L4/T4 CLI allocations returned 503; a browser T4 request independently reported “No backend with GPU available.” Balance remains 115.36 units, with zero active assignments. None of the authorized five-unit allowance has been consumed. Kaggle version3 remained queued and was cancelled before execution (zero seconds); version2 failed before registration. No job is left running unattended.
