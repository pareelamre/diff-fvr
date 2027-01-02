# Experiment 81: does registration from a network's prediction still work with instruments in the X-ray?

Status: plan, written on 31 December 2026 before any of its code or runs. Nothing runs before Pareel's OK.

> Added on 2 January 2027, when the plan was published: the practice runs are done and no version of the method met the rule, so the 75 test pairs were **not** run
> ([results](../../outputs/refinement-budget-20261205/instruments/README.md)). exp79 and exp80, which the plan names, belong to a study that is not published yet. One sentence about drafts of the paper was left out;
> nothing else was changed.

## Why

- During an operation, wires, screws, drills and retractors are often in the X-ray. None of our experiments tested that, neither for the networks nor for the search.
- It is a known difficulty: a comparison of similarity measures from 1998 (Penney et al., IEEE Trans. Med. Imaging 17:586) reports that instruments strongly affect some of them. Two web searches on
  31 December 2026 found no test of pose networks such as XVR with instruments in the image. That does not prove that none exists; it is checked again before the paper says anything about it.
- It belongs to the learning part of the paper: a network predicts the pose, and the question is whether prediction and search survive an image that differs from the training.

**What we expect.** XVR's training already erases random rectangles of its images in a third of the cases (`RandomErasing` in its augmentation, pinned version), so its predictions may suffer little. The search
has no such protection: it compares image edges, and metal has the strongest edges in the image.

## Question

From the pose that a patient's network predicts, does the Fourier-first search still end below 2 mm when both X-rays contain instruments?

## Instruments

Real X-rays with simulated instruments, because our data sets have a CT and reference poses but no images made for this question.

- **Solids, not pasted pictures.** Each instrument is a solid with a fixed place in the CT. Its shadow is computed for both X-rays with their cameras, so both show the same object. The reference pose is used for
  drawing only; neither the network nor the search gets the drawing or a mask.
- **Brightness.** The X-ray's intensity is multiplied by 0.05 + 0.95 exp(-attenuation x length). Attenuation at 60 keV: steel 0.95 per mm, titanium 0.35 per mm. A 2.5 mm steel wire then lets about 14% of the light
  through. The 5% stand for scattered light. The shadow is blurred by one detector pixel.
- **Three versions of every pair:**

| Version | Content | Share of the X-ray covered |
|---|---|---|
| `none` | the X-ray as it is | 0 |
| `wires` | two steel wires, 2.5 mm thick, 150 mm long | 0.5 to 3% (first estimate: 1.4%) |
| `tools` | the same wires, a titanium screw (7.3 x 80 mm), a drill or sleeve (20 mm thick, 120 mm long), a retractor blade (30 x 100 x 2 mm) | 8 to 15% |

- Places and directions are random around the centre of the bone, with a seed made from the pair's name. A drawing outside the stated share in either X-ray is replaced by the next one of the same seed. This happens
  before any network or search sees an image, and the list of drawings is committed before the runs.

**Check of the drawing, before any search:** the same solids are put into an empty volume and rendered with NanoDRR for both X-rays of one pelvic and one femoral practice pair. Drawing and rendering must agree within
one pixel. (Our documentation once had the image columns mirrored; this check would find that.)

## Method under test, unchanged

- **Network:** one per patient, exp68's recipe: pose loss only, 2000 updates with XVR's own augmentation, seed 20261227, about 4 minutes. No instrument and no acquired X-ray takes part in the training.
- **Start:** the network's prediction for the first X-ray, made on the same version of the image that the search gets.
- **Search:** `hybrid-SDS-SH80`, the paper's Fourier-first search with all its settings. The exact relative position of the two X-rays is given, as in the paper.
- **For comparison, on `tools` only:** `spatial-C64`, the paper's spatial search, from the same start.

## Pairs

`2026-12-31-exp81-pairs.json`, drawn from names, camera data and earlier pair lists only. No pair occurs twice, in either order. `angle_deg` is the angle between the two viewing directions: 27 to 42 degrees for the
pelvic and 26 to 72 for the femoral test pairs. (exp80 gave the whole turn between the two camera positions, which is at least as large.)

- **Practice, 52 pairs:** specimen 01 (24 pelvic pairs, the first eight of each angle group of exp80's harder set) and Femur01 (exp80's 28 harder pairs).
- **Test, 75 pairs:** 45 pelvic pairs of DeepFluoro02, 04, 05 and 06 (exp67's, each once) and 30 femoral pairs of Femur02, 03 and 05 in new combinations: every X-ray once as the first, with the farthest partner that no
  pair list had used, none more than three times as partner.
- **Left out:** Femur04 (doubtful reference pose) and DeepFluoro03 (few usable pairs, reported apart in exp75 and exp79 as well).
- **exp79's 152 pairs stay closed.** None of them is in the list, and the program tested there takes no part. The femoral X-rays themselves are the same;
  there are no others.

## Rule

A version **passes** if at least 95% of the pelvic and 90% of the femoral pairs end below 2 mm, the limits of exp79 and exp80. On the test pairs that is **43 of 45 and 27 of 30**. `wires` and `tools` are judged
separately; nothing is averaged.

| True share of pairs the search misses | 1% | 3% | 5% | 10% | 20% |
|---|---|---|---|---|---|
| Chance to pass on the pelvis (43 of 45) | 99% | 85% | 61% | 16% | 0% |
| Chance to pass on the femur (27 of 30) | 100% | 99% | 94% | 65% | 12% |

If `none` itself misses these limits, the pairs are too hard for the question. Then there is no verdict, only the count of pairs solved in `none` and lost with instruments.

## Order of the work

1. **Code and its tests, one AI review, check of the drawing.**
2. **Practice**, Fourier-first search on all three versions.
   - `wires` and `tools` both reach 95% and 90% (23 of 24 and 26 of 28): go to step 4 with the unchanged method.
   - Otherwise step 3.
3. **Remedies, at most three practice runs,** named now so that none is invented after seeing results:
   - *Leave metal out:* pixels much darker than bone are found in the X-ray itself, widened by a few pixels and ignored in every image comparison.
   - *Teach the network:* random instruments are drawn into its training images, which PoU-FVR renders anyway.
   - Both together.

   The simplest remedy that reaches the limits on both versions is taken, and its count on `none` may not fall. If none does, there is **no test**: the paper names instruments as a limit, with the practice numbers.
4. **Freeze** program, settings and drawings in a commit, then **one test run** on the 75 pairs. No setting is changed and no pair repeated because of its result. A pair that stops with an error runs once more in all
   versions; if it stops again it counts as unsolved.

Reported whatever happens: solved pairs per version and patient; pairs solved in `none` and lost with instruments; error of the network's prediction per version; the largest final error; `tools` with the Fourier-first
against the spatial search on the same pairs (exact sign test).

## What the paper could say

| Outcome | Sentence |
|---|---|
| Both versions pass | With simulated wires and larger instruments in both X-rays, the search still corrected the predictions of the networks (counts). |
| Only `wires` passes | It holds for wires, not for larger instruments. |
| Predictions get worse, the search still corrects them | The search makes up for what instruments cost the network. This would be the strongest result for the paper. |
| Nothing passes | Instruments are a limit of the method; the numbers replace the present sentence that they were not tested. |

It takes two or three sentences or one table row.

## What this cannot show

- **Real instruments.** No hands, cables, moving tools, scatter or automatic exposure. A public data set with instruments, CT and reference poses would be stronger; none is known to us.
- **New patients.** All were used in earlier experiments, and pairs of one patient share X-rays and a network. 75 pairs are not 75 independent cases.
- **An inexact C-arm position.** It is given exactly here. exp80 measured how much an error costs.
- **Training chance.** One network per patient.

## Cost

One Colab T4. Times are from exp66, exp68 and exp75; the spatial search (about 30 s) is an estimate from the ratios in the paper. No times will be reported, so the runs may also be split over two GPUs.

| Part | Hours |
|---|---|
| Loading, check of the drawing | 0.3 |
| Practice: two networks, 52 pairs in three versions (25 s each) | 1.3 |
| Test: seven networks | 0.6 |
| Test: 75 pairs, three versions Fourier-first and one spatial | 2.5 |
| **Together, if practice needs no remedy** | **about 4.7** |
| Each remedy tried in practice, at most three | 0.7 to 1.1 |

**At most about 8 hours.** No purchase. X-rays with and without instruments stay on the Colab machine and are deleted with it. The femur data may not be passed on in changed form, so only numbers leave the machine; an
example picture for the paper can only come from DeepFluoro.

## Changes before the first run (1 January 2027)

Found while the list of drawings was made from camera data, before any X-ray was altered and before any run:

- **Where the instruments are.** "Around the centre of the bone" does not work: several pelvic pairs aim at different sides of the pelvis, two share no bone landmark at all, and then the centre lies outside one
  of the images. Instead each X-ray has an aim, the point of its central ray at the depth of the bone, and each instrument is placed around a random point between the two aims.
- **A second set.** If 300 drawings of one screw, drill and blade do not cover 8 to 15% of both X-rays, a second set is added. This concerns two test pairs (DeepFluoro04, 000-036 and 005-036) and no practice pair.
- **Result:** wires cover 0.6 to 2.6% and all instruments together 8 to 15% of every X-ray. The list is `2027-01-01-exp81-drawings.json`.
- Instruments may pass through each other in a drawing. Real ones cannot; for the brightness of the shadow it makes little difference.
