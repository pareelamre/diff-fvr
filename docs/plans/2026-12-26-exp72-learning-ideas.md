# exp72: three small tests of Fourier rendering with a learned initializer

Written before any of its runs. Preliminary: one training seed, and patients that earlier experiments already used. A passed rule means
"worth a full experiment", not a result for the paper.

Common to all tests: Tesla T4, the unchanged Fourier-first two-view search (`hybrid-SDS-SH80` of exp66), known geometry between the two views,
success = final mTRE below 2 mm. A start that fails or raises counts as a failure. Two jobs share one host, so times are only indicative.

## Idea 1: train briefly, let the search do the rest

- Patients: exp64's nine. Pairs: the 91 of exp67's `views` study, one per X-ray.
- Networks: XVR's pose-only recipe with training images drawn by PoU-FVR (exp70's `pose-fourier`), from XVR's public foundation network, with
  0, 50, 100, 200 and 500 updates. Each length has its own warmup-cosine schedule. 0 updates is the foundation network itself.
- The network sees the first view of a pair; the search starts from its prediction.
- Reference: exp67's archived results of the two 2000-update networks on the same pairs (femur subject04 from exp71).
- Femur subject04 ends close to the 2 mm limit from every start (exp71), so the rule uses the other 82 pairs. Its nine pairs are reported apart.
- **Passes** if some length of at most 200 updates succeeds on at least 79 of the 82 pairs (at most three lost; both references have 82).

## Idea 2: let the search teach the network

- The 500-update networks of idea 1. Per patient, four X-rays are the first ones (two for the patients with five X-rays; X-rays flagged by the
  XVR authors are not used): the first of the sequence, then always the one whose viewing direction is farthest from those chosen. They are paired among themselves and registered by the search from the network's own
  prediction. The recovered poses are the labels, right or wrong; from the reference poses the search uses only the
  known geometry between two views.
- 200 more updates. `adapted`: each batch of 16 holds the labelled X-rays and synthetic images. `control`: the same updates with the same synthetic images only.
- `fixed`: no training; one rigid correction per patient (label times inverse prediction in the CT frame: mean rotation, median translation).
  `control_fixed`: the same correction for the `control` network. For `fixed`, a check on the archived
  2000-update networks before this plan gave medians of 29.7 to 20.4 and 23.4 to 21.7 mm on the pelvis, and 31.1 to 26.1 and 32.8 to 23.3 mm on the femur.
- Endpoint: mTRE of the network's prediction on the X-rays that are not among the first ones.
- **Passes** if the median error of `adapted` is at most 0.75 times that of `control` and below those of `fixed` and `control_fixed`, and `adapted` has the lower
  median than `control` in at least six of the nine patients.

## Idea 3: learn which image frequencies the coarse search should trust

- Pairs and starts: the 11 pairs of exp67's `range` study and its tiers `far-45` and `far-60` (88 starts, same seeds). The unchanged search
  succeeded on 61 of 88. Its rotation grid covers 15 degrees, the starts are up to 26 and 34 degrees off per axis. All arms therefore use a 35-degree grid
  with the same 5-degree step.
- `plain`: the wider grid, nothing else. `learned`: the edge images of X-ray and rendering are weighted by a radial gain with 12 knots, in the correlation and in the
  score of the coarse search. `flat`: the same code with equal weights, because the score differs from the plain one.
- Learning: for each patient from the other ten only. Six random starts per pair (own seeds, up to 0.6 rad and 60 mm, needed rotation inside the grid), real X-rays as targets;
  the weights and one temperature are fitted so that rotations within 5 degrees of the reference score above random ones. The screen and refinement after the
  coarse search are unchanged.
- **Passes** if `learned` succeeds on at least five more starts (gained minus lost) than `plain`, and than `flat`.
- If only the wider grid helps, that is reported as such; it is not a learning result.

## Execution

Two private Kaggle kernels, one for ideas 1 and 2 (`starts`) and one for idea 3 (`weights`), about 1.5 to 2.5 h each. Each begins with a small complete run and stops if it fails.
No tuning after results are seen. A case is repeated only if the machine or the session failed.
