# Experiment 67: learned starts on every evaluated view, and the capture limit

Frozen on 19 December 2026, before any run of these studies. Known when it was written: the results of exp54, exp65 and
exp66, the 160-start capture sweep (Fourier-first search below 2 mm on all 160 starts) and the eight-start XVR pilot
(6/8). Both gaps below were found in those results, so these are follow-ups on exposed cohorts, not confirmatory tests.

## Questions

1. **Learned starts (`views`).** The biplanar results start from perturbed reference poses. Does the Fourier-first search
   also register from the poses XVR predicts?
2. **Capture limit (`range`, `vessel-range`).** Fourier-first search never failed in the sweep, so the sweep does not show
   where it stops working. In the sweep's far tier, spatial search also drew its candidates from a box smaller than the
   perturbation. Where does each method fail once the starts are wider and the box of spatial search is widened with them?

## Fixed method

The Fourier-first search (`hybrid-SDS-SH80`) runs unchanged: proposal grid of ±15° in 5° steps, translation from image
correlation, PoU-FVR screen, successive-halving spatial refinement. Objective, preprocessing, view geometry and
optimizer settings are exp54's. The spatial search (`spatial-C64`) optimizes 64 candidates for 50 steps. Its second arm,
`spatial-C64-matched`, is the same search with two changes: its candidates come from a wider box, and the first of the 64 is
the start itself. The difference between the two spatial arms is therefore not a pure box effect. The number of candidates
stays 64 in every box, so wider boxes are sampled more thinly; a failure of spatial search at a wide tier can reflect that
density.

## Study 1: `views`

- All 91 views of the exp64 roster (DeepFluoro subject02-06: 52; femur subject02-05: 39). No view is left out.
- Each view is the first view of one pair. Its partner is chosen from camera metadata only, by the rule that chose the
  paper's pairs: on femur the view with the largest angular separation; on DeepFluoro the view whose separation is nearest
  to two thirds of the specimen's largest separation. Views flagged by the XVR authors are not used as partners. Ties go
  to the lower view name. The pairs overlap and share partners, so they are not independent.
- Two starts per pair: exp65's archived predictions for the first view (native and Fourier initializer, 2000 updates).
  The inter-view geometry is known, as in the other biplanar experiments.
- Arms: `hybrid-SDS-SH80`, `spatial-C64` (16°/22 mm), `spatial-C64-matched` (16°/100 mm). XVR misses mostly in
  translation. The wider box contains the reference for 104/104 pelvic and 54/78 femoral predictions, against 55/104 and
  24/78 for the original box; the other femoral predictions are rotated too far. It was sized on these predictions'
  errors, which favors spatial search. Spatial successes are also reported for the starts whose reference lies in the box.
- Endpoints, per dataset and initializer: starts below 2 mm per arm; paired gains and losses of the hybrid against each
  spatial arm and against XVR's own single-view refinement of the same prediction (exp65, `xvr-pyramid`); success by
  initial mTRE. The single-view comparison also differs in the number of images, and the paper must say so.

## Study 2: `range` and `vessel-range`

- Tiers (per component): far 0.30 rad/30 mm, far-45 0.45 rad/45 mm, far-60 0.60 rad/60 mm. The far tier continues the
  sweep's seeds: its first two starts per specimen are the sweep's own.
- Bone: the 11 pairs of exp66, four starts per tier (132 starts). Vessels: Ljubljana subject02-10, two starts per tier
  (54 starts).
- Arms: `hybrid-SDS-SH80` and `spatial-C64-matched`. The matched box keeps the wide tier's margin over the perturbation
  limit (4.5°, 4 mm): 22°/34 mm, 30°/49 mm, 39°/64 mm. It contains the reference for every planned start. On vessels the spatial arm runs on the far tier only, because one
  of its starts takes about ten minutes; the two wider vessel tiers therefore have no baseline.
- Endpoints: starts below 2 mm by tier and by initial mTRE, paired gains and losses, per cohort. The far tier repeats 40
  sweep starts, whose Fourier-first outcome was known (40/40). Agreement with the sweep is reported, a start is counted
  once in any pooled number, and results are also given for the new starts alone.

## Rules

- Success is final mTRE below 2 mm. A start that raises an error counts as a failure. Intervals come from a specimen
  bootstrap (10 000 draws, seed 67) and are descriptive.
- All planned starts are reported, whatever the outcome. There is no tuning or rerun based on results. A case is rerun
  only if the machine or the session failed, and then as a whole in a new launch. An arm that times out or crashes by
  itself is not rerun: its planned starts count as failures. The timeouts are several times the longest earlier run.
- No time is reported from these runs: two cases share one host, one per GPU, and compilation caches are kept.
- Reference poses define the perturbed starts and the mTRE. They choose no candidate and stop no optimization.
- Compute: Kaggle's free T4 quota. No purchase. Inputs are fetched on the worker from the pinned public revision and
  checked against the catalog. No image or checkpoint enters the payload or the results.
