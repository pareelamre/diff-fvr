# exp73: is a few seconds of patient training enough when the Fourier search follows?

Written on 26 December 2026 and frozen by the commit that adds step 1's code, before any run; corrected once, see the last section. It follows idea 1 of exp72
(`outputs/refinement-budget-20261205/learning-ideas/README.md`), whose runs are not counted here.

## Question and claim

If it passes, the paper may say: about 12 seconds of patient-specific training (100 updates) starts the two-view Fourier-first search as well as
2000 updates do. Two simpler explanations have to be ruled out first: that a wider search needs no patient training, or no network at all.

What stored results already say (femur without subject04, 30 pairs):

- Public network without patient training: 0/30. Its starts are turned by up to 88 degrees about one axis, 12 of 30 by more than 35.
- 100 updates: 29/30. No start is turned by more than 35 degrees.
- 2000 updates: Fourier-first search 30/30 from both networks, spatial search 12/30 and 4/30.
- On the pelvis every view lies within 33 degrees of the patient's middle view, and the public network alone gave 50/52. The pelvis can
  therefore not show that training matters; it only shows that short training does no harm.

## Patients and pairs

All eleven bone patients, one pair per X-ray, paired as in exp67. Nine patients have archived pairs (91). DeepFluoro subject01 (25 X-rays) and
femur subject01 (10) were not part of exp72; their X-rays are those of exp61, without DeepFluoro's 003, which XVR's authors flagged (no other
flagged X-ray is in a pair either). Their pairs are in `docs/plans/2026-12-26-exp73-pairs.json`. The femur dataset has five patients and this project has
used all of them, so this is not a test on unseen patients.

- **Main group:** femur without subject04, 40 pairs in four patients. Subject04 (9 pairs) ends at the 2 mm limit from every start and is reported apart.
- Pelvis: 77 pairs in six patients.

Success is a final mTRE below 2 mm. A start whose search raises an error counts as a failure. If a whole pair has no result, the analysis stops: it is
repeated if the machine or the session failed, and otherwise counted as failed and explained. Results are given per patient as well.

## Step 1: can the search do without patient training? (about 2 GPU hours)

Fourier-first search with the 35-degree grid of exp72:

- `public`: from the public network's prediction. Femur.
- `standard`: no network. The start is the middle of XVR's training range, placed in the patient's CT as XVR places its training poses. Femur views
  span up to 195 degrees, so three starts (105, 172.5, 240 degrees) are searched and the result with the lowest image loss counts. Pelvis: one
  start (180 degrees). The other angles and the position are the middle of the range (femur 0, 0 degrees and 0, 800, 50 mm; pelvis 0, 0 and 0, 725, 0).
  How often any of the three starts succeeded is reported too, but does not count, because choosing it would need the reference. A start whose
  search failed cannot be chosen; the number of failed starts is reported.

**Stop rule:** if `public` or `standard` solves at least 36 of the 40 femur pairs, patient training is not needed and step 2 is not run.
If `standard` solves at least 74 of 77 pelvis pairs, the pelvis is not used as evidence for learning, whatever step 2 gives. Fewer solved pairs would
not show that the pelvis needs a network, because the only start may lie too far away. The number of pairs whose reference lies outside the grid of
every standard start is therefore reported for both regions; it changes no rule.

Known before the run: every femur view lies at most 33 degrees per axis of the grid from its nearest standard start, and 8 of the 366
pelvis views lie more than 35 degrees from theirs. The no-network search therefore has a real chance. The starts were set by XVR's range, not by these numbers.

## Step 2: the experiment (about 5 GPU hours)

Networks: XVR's pose-only recipe with training images drawn by PoU-FVR, as in exp72. Each training is a fresh process, so its full time counts.

| Start | Search | Pairs | Purpose |
| --- | --- | --- | --- |
| 100 updates, three training runs with new seeds | Fourier-first | femur, pelvis | main result and how much it varies |
| 2000 updates, one run | Fourier-first | femur | same recipe, long training |
| 100 updates, first run | spatial, 64 candidates | femur | does an ordinary search manage from these starts? |
| 100 updates, first run | same search as Fourier-first, drawn by NanoDRR | femur | what the Fourier renderer itself adds: time |

**Passes** if all four hold:

1. Each of the three runs solves at least 36 of the 40 femur pairs, and at most 3 fewer than 2000 updates.
2. Each run solves at least 74 of the 77 pelvis pairs.
3. The mean of the three runs is at least 5 femur pairs above `public` and above `standard`.
4. The first run solves at least 5 more femur pairs with Fourier-first than with the spatial search from the same starts.

Reported whatever happens: the time from loading the CT to the final pose, with loading, training and search apart, and the NanoDRR version's
success and time. If it solves the same pairs, as in exp66, the wide search explains the success and the Fourier renderer the speed; the paper must say it that way.

## Left out

- The spatial search with the wider candidate cloud: it solved fewer pairs than the normal one in both regions from both 2000-update networks (exp67).
- 50, 200 and 500 updates: exp72 has them. 100 is fixed here as the length, not chosen from these runs.
- Ideas 2 and 3, vessels, and single-view registration. The paper must not compare these two-view results with XVR's published single-view numbers.

## Cost

From measured Tesla T4 times (exp66, exp67, exp72):

| Part | Hours |
| --- | ---: |
| Step 1, femur (four starts per pair) and pelvis (one) | 1.7 |
| Step 2, training: 33 short runs and 5 long ones | 0.9 |
| Step 2, Fourier-first search, femur and pelvis | 1.7 |
| Step 2, spatial search, femur | 1.0 |
| Step 2, NanoDRR version, femur | 0.7 |
| Small complete runs before each step | 0.5 |
| **Total** | **6.5** |

One private Colab T4, one job at a time, because times are reported. No tuning after results are seen. A case is repeated only if the machine or the session failed.

## Related work to cite

XVR (arXiv 2503.16309) reports 5 minutes of patient-specific training. Chen and Kong (arXiv 2607.23343) report success for pretraining plus shorter
fine-tuning; their shortest setting takes 0.04 h and loses accuracy (single view, DeepFluoro 42.4% against 84.7%). Neither describes a
candidate search after the network in the parts read so far. Both PDFs must be checked before anything is quoted.

## Correction during step 1 (26 December 2026)

The first version placed the standard starts with the CT alignment that XVR applies to the output of its network. That was wrong: XVR draws its
training poses directly in the patient's CT, moved to its center, and only the network's prediction is aligned. The wrong starts were about
330 mm away along the body. This showed in the trial run: all three starts had nearly the same error of about 400 mm.

The run was stopped after two pairs (femur subject02 04-17 in the trial, femur subject01 04-19); neither was solved from any start. The start errors
of femur subject01 and subject02 had been seen as well. The run is repeated from the beginning with the corrected starts. Pairs, search, success
limit and stop rule are unchanged, and the public network's starts were not affected.
