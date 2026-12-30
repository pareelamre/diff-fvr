# A shared test set: fixed starting poses and one scoring script

Plan of 30 December 2026, written before the build. The result is in [`benchmarks/fixed-starts/`](../../benchmarks/fixed-starts/README.md).

**Corrected during the build, on the same day:**

- The `far` numbers 17 and 25 were in the row "Spatial search, wider cloud". They belong to another version of the spatial search, whose
  search box was fitted to each level of shift. It now has its own row; the wider cloud was not run on `far`.
- "Invalid pose" now means `null`, missing or not finite; these count as failures. Unknown names and matrices that are not rigid stop
  the script with a message, because they are mistakes in the file.
- Step 3 gave 166 of 180 (`near`), 88 of 108 (`far`) and 18 of 24 (`practice`) starts below 2 mm; the archive has 166, 87 and 18.
- A third command, `download`, fetches the 256 files. The scores of the committed results are in `scores.json`.

## Goal

Another researcher should be able to answer "does my method register these X-rays better?" within a day, without rebuilding our
experiments: the same X-rays, the same starting poses, the same error, and our results next to theirs.

Papers on these X-rays usually choose their own pairs and starts, so their success rates cannot be compared. A short search (two
queries, 30 December) found no public test set with fixed starts and a scoring script for them. That is not proof that there is none.

## What goes in

All cases exist already and come from our archived runs. No start is chosen by how a method did on it.

| Part | Pairs of X-rays | Starts | Start error (mm) | Where the starts come from |
| --- | ---: | ---: | --- | --- |
| **near** | 90 | 180 | 1.6 to 93, median 26 | Predictions of two networks per specimen; the 180 starts of the EMBC paper |
| **far** | 9 | 108 | up to 123, median 50 | Random shifts of up to 0.30, 0.45 and 0.60 rad and 30, 45 and 60 mm per axis (exp67 `range`) |
| **practice** | 2 | 24 | up to 101, median 45 | As `far`, on DeepFluoro01 and Femur01 |

- `near` and `far` use DeepFluoro02-06 (pelvis) and Femur02-05. We developed our method on DeepFluoro01 and Femur01, so these two
  become the practice part: users may tune on them and on nothing else.
- **Why `far` is needed:** Fourier-first search solves 166 of the 180 `near` starts, and all 14 misses are Femur04, whose reference
  pose is doubtful. With `near` alone nobody could show an improvement. In `far` it solves 87 of 108.
- Each start belongs to the first X-ray of a pair. A method may use both X-rays or only the first; the results table has a column for it.

**Left out of version 1**

- exp75's 148 pelvis pairs: both searches solve all but one of the starts from the trained networks, so they add 296 runs and little
  information. They can be added later without changing the other parts.
- Vessels: another data set with one pair per patient. Its own published evaluation rules should be read first; the page did not load
  for me.
- A score that compares a method only with itself (do pairs without a common X-ray agree?). It needs no reference pose and works for
  our search, but means nothing for a method that fails on most starts.

## Doubtful X-rays and references

ConRef (arXiv 2611.26758) lists 23 X-rays of these data sets that do not fit the others of the same CT (its Table S2). Its numbering is
the data set's: the four X-rays that it names as left out by XVR are the four marked for DeepFluoro01 and 04 in our file list.

- 7 of the 90 `near` pairs and 1 of the 9 `far` pairs contain a listed X-ray. They stay in, with a mark, and the script also prints
  the results without them.
- Femur04 stays in, and the script also prints the results without it.
- The mark comes from ConRef, never from our own results.

## Score

For each start, the mean distance of the specimen's landmarks between the submitted and the reference pose (mTRE), as in the paper.

1. **Starts below 2 mm**, for each part, for pelvis and femur. A missing pose, `null` or a pose that is not finite counts as a failure.
2. **Starts below 5 mm**: did the method find the right place? Doubts about the references (up to about 2 mm) hardly matter here.
3. Median error of the starts below 5 mm. It must not be used to rank methods that differ by a few tenths of a millimetre.

Time is reported by the user together with the GPU, and is not ranked. No 1 mm limit: ConRef puts four of the five femur references
about 1 mm or more from its own.

## What we already know

Counted again on 30 December from the archived final poses (`near`: 180 starts, `far`: 108):

| Method | X-rays | `near` < 2 mm | `near` < 5 mm | `far` < 2 mm | `far` < 5 mm |
| --- | ---: | ---: | ---: | ---: | ---: |
| XVR's own refinement | 1 | 105 | 158 | not run | not run |
| Spatial search | 2 | 96 | 104 | not run | not run |
| Spatial search, wider cloud | 2 | 69 | 77 | not run | not run |
| Spatial search, box fitted to each level | 2 | not run | not run | 17 | 25 |
| Fourier-first search | 2 | 166 | 180 | 87 | 88 |

The scoring idea works: for all 1624 archived registrations that were scored again (`near`, `far` with practice, exp75, and XVR's), the
error computed from the pose, the reference and the landmarks alone agrees with the recorded one within 0.0002 mm. No image or GPU
is needed for that.

## Files

A new folder `benchmarks/fixed-starts/` in this repository. It is not part of the Python package, so no PyPI release is needed.

- `starts.json`: per start its name, the two X-rays, the part, the mark, and the start itself. `near` stores our networks' poses.
  `far` and `practice` store only the random shift; the script applies it to the reference pose in the user's own download.
  Tested: this gives the archived start errors within 0.0002 mm.
- `fixed_starts.py` with three commands:
  - `download --data DIR` fetches the files of the data set, at the version used here.
  - `prepare --data DIR --out cases.json` checks the user's download, and writes everything a method needs in one file: image paths,
    camera values, start poses, and whether an X-ray is stored as raw intensity or already converted (Femur04 is, and we got this
    wrong once ourselves).
  - `score --data DIR results.json` checks the file, prints the tables above and writes them as JSON.
- `example_diff_fvr.py`: runs the public `register_two_views` on all starts. It is also the template for other methods.
- `results/`: the poses of the methods in the table above, and of the example.
- `README.md`: download, the coordinate system with a check ("score the starting poses themselves; you must get these errors"), the
  result format, the rules, how to add a result by pull request, and whom to cite.

A result file holds the method's name, one X-ray or two, and for each start name a 4x4 pose or `null`.

## Rules for users

1. Same settings for all starts. Tune on the practice part only.
2. Reference poses and landmarks may be used only for scoring. The known position of the two X-rays to each other may be used.
3. Treat every start on its own. The random starts of a pair lie around its reference pose, so their average would give it away.
4. Report all starts, including failures.

These rules rely on honesty: the reference poses are public.

## Licenses

DeepFluoro is CC BY-NC 4.0. The femur data are CC BY-NC-ND 4.0, which does not allow sharing changed versions. We therefore publish
**no images, CT values, landmarks or reference poses**, only file names and our own numbers. Users download the data themselves
(1.4 GB for the files needed) from `eigenvivek/xvr-data`, at the version we used (`7a46053`), which is still the current one. This is my
reading of the licenses, not legal advice.

## Steps

| Step | Work | Computing time |
| --- | --- | --- |
| 1 | `starts.json`, the script and its tests | seconds, on this computer |
| 2 | Archived results as result files; the script must give the counts above | seconds, on this computer |
| 3 | Example with the public function on all 312 starts | 1.5 to 2 hours on one Colab T4 |
| 4 | README; follow it from an empty Colab machine to the final table | about 15 minutes, no GPU |
| 5 | One independent AI review of the script, then a pull request | none |

The time of step 3 follows from exp75: 9 s per search and about 16 s for loading. At worst every start loads the CT again
(312 x 25 s = 2.2 hours).

**Fixed before step 3:** whatever the example gives is published. Its pelvis errors may differ from the archive by up to 0.7 mm, because
the public function leaves out the half-voxel shift of our experiments. Archived and new results stay separate rows.

## Ready to publish when

1. The script gives exactly the counts in the table above, and every start error agrees with the archive within 0.001 mm.
2. Tests cover missing starts, unknown names, poses that are not rigid, and a wrong or incomplete download.
3. A test confirms that no file in the folder contains a reference pose, a landmark or an image.
4. The README works on an empty machine without any other knowledge.

## Limits to state openly

- We chose the pairs and built the starts, and our networks made the `near` starts. The set shows what our method is good at.
- Our method was developed on DeepFluoro01 and Femur01, but the other X-rays were also looked at during the project. For us this is not
  an untouched test.
- Nine specimens and 109 X-rays in `near`; pairs share X-rays and are not independent. The four femur pairs of `far` are also in `near`,
  with other starts.
- The set tests registration from a rough start, not finding the start.

## Paper

The paper does not depend on this. Once the folder is public, one short sentence could point to it; page 4 has one spare line.
