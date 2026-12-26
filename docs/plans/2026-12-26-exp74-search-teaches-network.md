# exp74: does a network taught by the search make the search shorter?

Written on 26 December 2026, before any of its code or runs. Step 1 is frozen by the commit that adds its code. It follows idea 2 of exp72
(`outputs/refinement-budget-20261205/learning-ideas/README.md`), whose runs are not counted here.

## Question and claim

The first two to four X-rays of a patient are registered by the full Fourier-first search. Their poses are used to teach the patient's network
(200 updates). exp72 found that the network's error on the patient's other X-rays then falls from 27.5 to 13.3 mm. That is only worth having if it
improves a registration.

If both steps pass, the paper may say: the wide search is needed only for the first X-rays of a patient; it teaches the network, and for the later
X-rays a much shorter search from the network's prediction is enough.

## Where a better start can matter

Checked on stored results before this plan was written. exp72's note named one X-ray, a narrower search and no search as possible places.

- **One X-ray: no.** XVR's refinement was run from five networks' starts, with and without a Fourier search before it. Of 52 pelvis X-rays, 47 were
  solved from all ten and 5 from none. Of 39 femur X-rays, 4 were always solved, 31 never and 4 sometimes. Femur starts below 10 mm still end at
  about 4 mm: what remains is mostly the distance along the beam (median 2.7 of 3.2 mm after 2000 updates). A better start does not change that.
- **Full two-view search: no.** It solves 53 of the 54 pairs below from the untaught 500-update start.
- **Local two-view search without the turn grid: yes.** `spatial-C64` in exp67 (femur without subject04): pelvis 62/62 below 30 mm, 17/21 from 30 to 45 mm,
  2/21 beyond; femur 14/28 below 30 mm, 2/32 beyond. It takes 32 to 47 s, though, so it is no use as the short search.

So the experiment asks about a **short Fourier search with two X-rays**, whose known relative position is used as in all two-view results of this project.

## Step 1: short searches from stored predictions (about 1.8 GPU hours, no training)

exp72 stored the pose that every network predicted. Step 1 uses them unchanged (`2026-12-26-exp74-starts.json`, code in `experiments/exp74_short_search.py`).

- **Pairs:** the 59 X-rays that did not teach exp72's networks, each with its partner from exp67. Main group: 54 without femur subject04 (36 pelvis, 18 femur).
  Subject04 (5) ends at the 2 mm limit from every start and is reported apart.
- **Searches**, all of them exp66's Fourier-first search with other sizes:

| Search | Turns tried | Candidates screened | Refined | Time per start |
| --- | --- | ---: | ---: | --- |
| `full` (unchanged) | 343, up to 15 degrees | 64 | 8 | 9 to 10 s (exp72) |
| `slim` | 343, up to 15 degrees | 8 | 2 | 2 to 3 s, estimated |
| `quick` | 27, up to 5 degrees | 8 | 2 | 2 to 3 s, estimated |

  The best candidate gets 80 refinement updates in all three (`slim`, `quick`: two candidates for 40, then the better one for 40).

- **Starts:**
  - `taught`: exp72's network after 200 updates with the labelled X-rays. All three searches.
  - `control`: the same network after the same 200 updates without them. All three searches.
  - `registered`: no network. `slim` from the pose of each X-ray the search has already registered (two or four per patient); the result with the
    lowest image loss counts, and all its searches count towards its time.

Success is a final mTRE below 2 mm. A start whose search raises an error counts as a failure. A missing pair stops the analysis. The order of `taught` and
`control` alternates from pair to pair. Times leave out the first start of each process, because it includes compilation. The time of a search is the median
over the main group of the second start of its process: candidate search, screening and refinement, without loading the CT (about 15 s per process). The order of
the three searches rotates from pair to pair. A search that raises an error leaves no time; the number of timed pairs is reported.

**Step 2 is run only if all four hold in the main group:**

1. `taught` with `quick` solves at least 49 of 54.
2. That is at least 5 more than `control` with `quick`.
3. It is at least 5 more than `control` with `slim`. Otherwise the search can be shortened without teaching.
4. The median time of `quick` is at most half that of `full`.

If one fails, idea 2 ends. If `registered` solves as many pairs as `taught` with `quick`, the paper may claim shorter time only, not more solved pairs.

**Second result, whatever happens to idea 2:** if `control` with `slim` or `quick` solves at most 2 pairs fewer than `control` with `full`, in at most half the
time, a shorter search without teaching is worth its own test on new X-rays. It would need its own plan and is not a result by itself.

## Known before step 1

The turn between a start and the reference, in the grid's own axes, decides which starts a grid can reach (half a grid step added):

| Main group, 54 pairs | Beyond `quick` (7.5 degrees) | Beyond `slim` (17.5 degrees) |
| --- | ---: | ---: |
| `control` | 11 (3 pelvis, 8 femur) | 2 (femur) |
| `taught` | 3 (1 pelvis, 2 femur) | 0 |
| `registered`, nearest one | 20 (4 pelvis, 16 femur) | 2 (femur) |

- The first two conditions therefore have a real chance: teaching brings 8 starts into the reach of `quick` and loses none.
- **The third is doubtful.** `slim` reaches 52 of 54 `control` starts, so it must fail for another reason, such as too few candidates.
  Idea 2 is more likely to end here than to pass. That is why step 1 comes first and trains nothing.
- These 59 X-rays and the predictions are the ones that made idea 2 look good, so a pass in step 1 is a reason for step 2 and not a result.
- **The second X-ray of most femur pairs had already been registered.** This holds for 15 of the 18 femur pairs of the main group, for all 5 of subject04 and for
  no pelvis pair, because exp67's rule often picks the same second X-ray. Where the position relative to a registered X-ray is known, the new pose follows
  without any search. No search here uses this, so they can still be compared, but these pairs only stand in for two new X-rays. Found while the code of
  step 1 was written, before any run; step 2 was changed accordingly.

## Step 2: the full test (about 5.4 GPU hours, only if step 1 passes)

- **Networks:** exp72's recipe unchanged: 500 updates, two to four X-rays registered by `full`, 200 updates with and without them. Two complete repeats with new random
  seeds, in all eleven bone patients. Pelvis subject01 and femur subject01 have not been used for teaching so far.
- **X-rays that teach:** exp72's rule, applied to the X-rays used in earlier experiments.
- **X-rays that test:**
  - Pelvis: X-rays that no experiment of this project has registered or predicted. There are 229 of the 366: 73, 70, 13, 29, 34 and 10 in subjects 01 to 06.
    Left out are the four flagged by XVR's authors, every X-ray named in a result or plan file, and every one whose image an early experiment had
    downloaded. Two early scripts (exp31, exp32) read all 366 to choose pairs by viewing direction, but registered only pairs that are left out here.
    From each patient 12, evenly spaced in the sequence, are registered with a partner from the same new X-rays (exp67's rule), and all 10 of
    subject06: 70 pairs. The network's own error is measured on all 229.
  - Femur: every X-ray that did not teach: 24 in four patients, and 5 of subject04 apart, each with a partner that did not teach either (exp67's rule among these
    X-rays). All femur X-rays were used before.
  - The list is written from file names and camera data and committed before the run. The archives are searched for these X-rays once more before that.
- **Runs:** `taught` and `control` with `slim` and `quick` in both repeats; `full` from both in the first repeat; `registered` once.

**Passes** if all hold in the main group (94 pairs, ten patients):

1. In each repeat `taught` with `quick` solves at least 85 pairs, and at least 9 more than `control` with `quick` and than `control` with `slim`.
2. The 95% interval of the gain over `control` with `quick`, averaged over the repeats, stays above zero when patients are resampled (10,000 draws, seed 74).
3. The median time of `quick` is at most half that of `full`.

Reported on its own: whether the median error of `taught` is at most 0.75 times that of `control` in both regions, and lower in at least 8 of 10 patients, in each
repeat. If only this holds, the paper may say that the prediction improves on new X-rays, together with the fact that registration does not.

Also reported: results per patient; errors by the turn to the nearest X-ray that taught; exp72's fixed correction; the time that teaching costs and the number of
later X-rays after which it is earned back.

## What this cannot show

- **Vessels.** The Ljubljana set has two X-rays per patient and the search needs both, so none is left to test a taught network. No claim about vessels.
- **New patients.** All eleven bone patients were used before. The pelvis X-rays of step 2 are new, their patients are not.
- **A real sequence.** The X-rays that teach are chosen for different viewing directions; in an operation they would be the first ones taken.

## Cost

From measured Tesla T4 times (exp66, exp72, exp73):

| Part | Hours |
| --- | ---: |
| Step 1: three processes per pair, 59 pairs | 1.6 |
| Step 1: preparation and a small complete run | 0.2 |
| **Step 1** | **1.8** |
| Step 2: training, labelling and teaching, eleven patients, two repeats | 1.9 |
| Step 2: predictions on all new X-rays | 0.1 |
| Step 2: searches, 99 pairs | 3.0 |
| Step 2: preparation and a small complete run | 0.4 |
| **Step 2** | **5.4** |

One private Colab T4, one job at a time, because times are reported. No tuning after results are seen. A case is repeated only if the machine or the session failed.

## Related work to cite

Grupp et al. (IJCARS 2020, arXiv 1911.07042) labelled the same 366 pelvis X-rays with an offline registration and trained a network on other specimens; it finds
anatomy and landmarks for a later registration, not the pose. Labels from registration are therefore not new. New here would be a patient's own pose network taught during
the procedure by its own search. A short literature search on 26 December 2026 found no such work, which does not prove that there is none. Only
the abstract was read; the papers must be checked before anything is quoted.
