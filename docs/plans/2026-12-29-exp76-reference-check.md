# exp76: is Femur04's shift in the reference pose or in our registration?

Plan frozen 29 December 2026, before the tests below were run.

## Why

In the EMBC paper, Fourier-first search ends below 2 mm on 166 of 180 starts predicted by a network. All 14 misses belong to femur
subject04 (Femur04) and end 2.05 to 2.5 mm from the archived reference pose. The errors of every pair of this specimen are similar,
which would fit a reference pose that is off by one common shift. It would also fit an error of our own.

A look at the archived poses, made **before** this plan and therefore exploratory, gave:

- The displacements of the landmarks agree between the pairs of a specimen. Femur04: common shift 2.15 mm, scatter around it 0.30 mm
  (median). Other specimens: common shifts of 0.38 to 1.15 mm, scatter 0.15 to 0.35 mm.
- 156 of 182 Fourier-first registrations can be compared with pairs that share no X-ray with them. 142 are below 2 mm and 88 below
  1 mm from the archived reference; all 156 are below 1 mm from the mean of those other pairs.

From outside: ConRef (arXiv 2611.26758, 19 November 2026) reports a discrepancy of up to 2.06 mm for the references of the same femur
dataset, without naming the specimen in its text. It describes these references as one rigid transform per CT between bone and marker,
so an error would be common to all X-rays of a specimen. It gives no independent reference for its specimen F4, because the two bone
pins disagree. Whether F4 is our subject04 is not stated.

The CT volumes have 1 mm voxels, so a half-voxel mistake would shift poses by 0.5 mm along each axis at most.

## Data

The 91 pairs of exp67's `views` study (`docs/plans/2026-12-19-exp67-roster.json`), with exp71's repeat for femur subject04
(`docs/plans/2026-12-25-exp71-roster.json`). Registrations are the archived ones of the arm `hybrid-SDS-SH80`. A pair counts as one:
its two starts are averaged first.

For the pair (A, B), T is the estimated and R the archived pose of X-ray A, both mapping camera to CT coordinates. An error on the CT
side is a common transform M with T = M R; an error on the camera side is a common transform C with T = R C.

## Test 1: CT side or camera side (archived poses)

M and C are each fitted (rigid, least squares over the landmarks) to all pairs that share no X-ray with the pair under test, and then
predict its pose. The residual is the mean landmark distance between predicted and estimated pose.

**Rule, for Femur04:** the shift is on the CT side if the median residual with M is at most half of the one with C, on the camera
side if it is at least twice as large, otherwise undecided. A wrong reference requires "CT side". An error of our registration could be on
either side, so this test can speak against the reference explanation but cannot prove it.

## Test 2: does our registration shift simulated X-rays? (Tesla T4)

The unchanged search runs again on X-rays simulated with DiffDRR at the archived reference pose, so the true pose is known exactly.
Everything else is exp67's: camera data, pairs, settings, seeds, and the start predicted by the natively trained network. The search itself
never uses DiffDRR images, only PoU-FVR and NanoDRR.

- `clean`: DiffDRR image of the CT, all 91 pairs.
- `altered`: bone attenuation times 2.5, Gaussian blur of 1 pixel, the intensity curve x^0.7 and 2% Gaussian noise; the 39 femur
  pairs. It imitates images that differ from the CT's projection without moving anything.

The common shift is computed as for the archived registrations.

**Rule, for Femur04:** our registration is *cleared* if in both kinds the common shift is at most 0.5 mm and at least 8 of 9 pairs end
within 1 mm of the true pose. It is *responsible* if in either kind the common shift is at least 1.1 mm (half of the shift found) and
its direction agrees with the shift found (cosine at least 0.7). Otherwise undecided.

## Test 3: which pose explains an unused X-ray better? (Tesla T4)

For every X-ray of a specimen, M is fitted without any pair that contains this X-ray. DiffDRR images (256 by 256) at the archived reference
pose R and at the corrected pose M R are compared with the acquired X-ray by two measures that our search does not optimize:
normalized mutual information (32 bins) and the correlation of the plain intensities. The search's own edge measure is reported as well,
without a role in the rule. A border of 1/8 of the image is left out, as in the search. As a yardstick, the same is done for 40 shifts of the same size as M in random directions (seed 20261229).

**Rule, for Femur04 (9 X-rays):** *passed* if M R is better than R in normalized mutual information on at least 8 of 9 X-rays (one-sided
sign test: p = 0.02) and in the mean over the X-rays M R beats at least 38 of the 40 random shifts. The intensity correlation is
reported as a second opinion; if it points the other way on at least 8 of 9 X-rays, the test is undecided.

## Verdict

| Test 1 | Test 2 | Test 3 | Verdict |
| --- | --- | --- | --- |
| CT side | cleared | passed | the archived reference pose of Femur04 is the likely cause |
| any | responsible | any | our registration causes at least part of the shift |
| anything else | | | open |

Not excluded by a verdict against the reference: a property of this specimen's real X-rays that shifts bone edges and that neither
kind of simulated image contains. The two views of a pair also share the archived relative camera geometry.

The other eight specimens get the same numbers without a verdict.

## What it changes

1. The paper's 166/180, the 2 mm limit and the comparison with spatial search stay, whatever comes out. No success count
   against corrected poses goes into the abstract.
2. If the reference is the likely cause, the paper may say so in one or two sentences next to the Femur04 result, with ConRef cited.
3. If our registration is responsible, the paper names it as a limitation, and the cause is looked for before anything else is built on it.
4. If open, the paper says only that the errors are common to all pairs of the specimen.
5. A run is repeated only if it fails technically. Nothing is tuned.

Expected time on one T4: 130 searches of about 35 s and 9 image tasks of about 60 s, 1.5 hours with preparation.
