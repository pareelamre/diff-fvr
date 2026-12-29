# exp76: is Femur04's shift in the reference pose or in our registration?

Plan with its rules, frozen before the run: `docs/plans/2026-12-29-exp76-reference-check.md`, with the corrected poses in
`docs/plans/2026-12-29-exp76-corrections.json`. Run on 29 December 2026 on one Colab Tesla T4 from commit 42c185a, 2 hours in all.

    python -m experiments.exp76_reference_check aggregate --camera-root <DeepFluoro and femur data> \
        --views outputs/exp67-20261219/views/exp67-results.zip \
        --repeat outputs/refinement-budget-20261205/femur04-repeat/colab/views-results.zip \
        --results colab/exp76-results.zip --out final/summary.json \
        --source-sha256 2c4221a14c4078dee6f361c9710bec5634ae1d29026a81ca49c2b0f7c3e94ad7

## Result

**By the plan's table, the archived reference pose of Femur04 is the likely cause** of its common 2.15 mm shift. All three tests point there.

| Test | Rule | Found | Answer |
| --- | --- | --- | --- |
| 1. Archived poses | leftover error with one shift on the CT side at most half of that on the camera side | 0.52 mm against 1.75 mm (2.22 mm without a shift; 7 pairs) | CT side |
| 2. Simulated X-rays | common shift at most 0.5 mm and at least 8 of 9 pairs within 1 mm, for both kinds of images | shift 0.01 and 0.05 mm; 9 of 9 pairs within 0.06 and 0.11 mm | cleared |
| 3. Real X-rays that the shift was not fitted to | corrected pose better in mutual information on at least 8 of 9, and better than at least 38 of 40 random shifts | 9 of 9; 40 of 40 | passed |

Second opinion in test 3: the plain intensity correlation is better on 7 of 9 X-rays and also beats 40 of 40 random shifts.

What follows, as fixed in the plan: the paper's 166 of 180, the 2 mm limit and the comparison with spatial search stay. The paper may say in one or two
sentences that the reference is the likely cause, with ConRef cited. No success count against corrected poses goes into the abstract.

**Not excluded:** a property of this specimen's real X-rays that shifts bone edges and that neither kind of simulated image contains. The two X-rays of a
pair also share the archived geometry between them. "Likely" is as far as this goes; an independent reference for this specimen does not exist here.

## The other eight specimens (no verdict planned)

| Specimen | Pairs | Common shift, real X-rays (mm) | Common shift, simulated X-rays (mm) | Test 3: better on |
| --- | ---: | ---: | ---: | ---: |
| Femur02 | 11 | 0.38 | 0.02 | 7 of 11 |
| Femur03 | 10 | 0.91 | 0.02 | 4 of 10 |
| Femur05 | 9 | 0.74 | 0.02 | 9 of 9 |
| DeepFluoro02 | 21 | 0.87 | **0.61** | 20 of 28 |
| DeepFluoro03 | 5 | 0.52 | **0.58** | 5 of 5 |
| DeepFluoro04 | 10 | 1.15 | **0.49** | 11 of 15 |
| DeepFluoro05 | 11 | 1.14 | **0.48** | 8 of 15 |
| DeepFluoro06 | 5 | 0.92 | **0.51** | 7 of 7 |

## Found on the way: our own half-voxel error on the pelvis

The search found the true pose of simulated femur X-rays, but ended about 0.5 mm off on the pelvis. **This error is ours.** What follows was
looked for after the results were seen (`offset-check/`).

- **Cause.** Before refinement, `_calibrate_nanodrr_pair` (exp33) tries 27 half-voxel offsets of the CT between DiffDRR and NanoDRR and keeps the most
  similar images. Both renderers put the CT's centre at the same point, so the right offset is zero. They convert Hounsfield units differently, though, and
  that makes a wrong offset look slightly better. On a made-up CT the step picks zero when both get the same density, and (0, 0.5, 0.5) voxels when each uses its own.
- **Where.** Five of the six pelvis CTs were moved by 0.5 mm along one axis (04, 05, 06) or two (02, 03). DeepFluoro01 and all five femurs were not, so
  the verdict on Femur04 is not touched.
- **Proof on the real CTs.** One pair per specimen, simulated X-rays, offset set to zero: the error falls from 0.47-0.61 mm to 0.03-0.16 mm. The final loss
  does not change, so the search itself cannot notice the offset.
- **Effect on saved results.** The offset moves the final pose by exactly this shift (within 0.07 mm on ten GPU searches), so the saved pelvis registrations can be
  recounted without running them again:

| Pelvis registrations below 2 mm | As saved | Without the offset | Median error (mm) |
| --- | ---: | ---: | ---: |
| exp67, Fourier-first, trained natively / with Fourier loss | 52 / 52 of 52 | 52 / 52 of 52 | 0.99 -> 0.91 |
| exp67, spatial search, trained natively / with Fourier loss | 41 / 40 of 52 | 40 / 40 of 52 | 1.08 -> 0.94 / 1.11 -> 0.97 |
| exp67, spatial search with wider cloud | 30 / 35 of 52 | 30 / 35 of 52 | 1.26 -> 1.06 / 1.11 -> 0.97 |
| exp75, new X-rays, `full` and `slim`, fine-tuned network | 143 of 143 | 143 of 143 | 1.10 -> 0.93 |
| exp75, new X-rays, `full` and `slim`, public network | 131 of 143 | 131 of 143 | 1.11 -> 0.98 |
| exp66, all three methods, both start tiers | 12 of 12 each | 12 of 12 each | 1.13 -> 1.07 |

- **No Fourier-first count changes.** Spatial search from natively trained networks loses one pair (DeepFluoro03 010-016, 1.39 -> 2.02 mm). From networks trained
  with the Fourier loss one pair is lost and one gained. The largest error on the new X-rays falls from 1.87 to 1.53 mm.
- Single specimens can get worse against the archived reference: the DeepFluoro03 pair of the GPU test goes from 0.56 to 1.18 mm. The references have errors of their own,
  so only the simulated X-rays show which offset is right.
- Both compared methods had the same offset. Search times do not depend on it. The calibration step itself renders 27 offsets instead of one, which belongs to the setup time.
- **Not recounted:** exp54, exp55 and the older studies that use the same step (exp33, exp34, exp52, exp53).

## Checks

- All 100 tasks completed on one GPU; none failed, none was repeated, nothing was tuned. The trial before it (Femur05) is in the archive and does not count.
- Test 1 gives the same file before and after the run. The archive's checksum was compared with the original on the machine.
- A second count in plain code (`final/second_count.py`) gives the recorded errors within 0.0001 mm, the common shifts within 0.01 mm and the same counts.
- AI review of the code before the run: aud_XCdmRPZcJF, 11 findings, the accepted ones fixed first.
