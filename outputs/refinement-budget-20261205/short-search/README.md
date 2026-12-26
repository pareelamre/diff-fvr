# exp74, step 1: does a network taught by the search make the search shorter?

Plan with its rule, frozen before the run: `docs/plans/2026-12-26-exp74-search-teaches-network.md`. Run on 26 December 2026 on one Colab Tesla T4
from commit 24ea669, 110 minutes in all, without any training. The starts are the predictions that exp72's networks had stored.

    python -m experiments.exp74_short_search aggregate --results colab/short-results.zip \
        --source-sha256 12a27214840293ef8ce0d5d6a599ae8878c63e63a46e78c147cda99e5506e275 --out final/summary.json

## Result

**Two of the four conditions failed, so step 2 is not run and exp72's idea 2 ends.**

Pairs below 2 mm, main group (54 pairs without femur subject04), and median time of a search without loading the CT:

| Search | Taught network | Control network | Time (s) |
| --- | ---: | ---: | ---: |
| `full`: 343 turns, 64 candidates, 8 refined | 54/54 | 52/54 | 10.1 |
| `slim`: 343 turns, 8 candidates, 2 refined | 54/54 | 52/54 | 3.6 |
| `quick`: 27 turns, up to 8 candidates, 2 refined | 54/54 | 50/54 | 2.8 |

| Condition | Needed | Found | Verdict |
| --- | ---: | ---: | --- |
| 1. `taught` with `quick` | 49 of 54 | 54 | met |
| 2. Gain over `control` with `quick` | 5 pairs | 4 | **failed** |
| 3. Gain over `control` with `slim` | 5 pairs | 2 | **failed** |
| 4. Time of `quick` relative to `full` | at most 0.5 | 0.28 | met |

- Condition 2 missed by one pair. It is not relaxed, and condition 3 fails clearly: most of the shortening needs no teaching.
- **Teaching helped where it could.** Every short search from the taught network succeeded. With `quick` it gained four pairs and lost none, all of them
  femur pairs of two patients. Four to zero is too few to be told from chance (exact sign test, p = 0.125).
- On the pelvis both networks solved 36 of 36 pairs with every search, so teaching could not improve the count there.

## Second result: the search can be shortened without teaching

The plan's separate rule is met by both short searches: `control` loses at most 2 pairs in at most half the time.

| `control` | Solved | Fewer than `full` | Time relative to `full` |
| --- | ---: | ---: | ---: |
| `slim` | 52/54 | 0 | 0.36 |
| `quick` | 50/54 | 2 | 0.28 |

- `slim` misses the same two pairs as `full`.
- By the plan this is **a reason for its own test on new X-rays, not a result by itself**: these 54 pairs have been used in several experiments.
- `slim` is not free of loss: in femur subject02 08-17 it ended at 1.65 mm, `full` and `quick` at 0.34 and 0.32 mm. In the other 51 pairs that both
  solve, `slim` and `full` differ by at most 0.05 mm.
- The times cover the search only. Loading the CT takes about 15 s per process and is the same for all three.

## Without a network

`slim` from the poses of the patient's X-rays that were already registered (two or four starts, lowest image loss) solved 53 of 54 pairs. All its
starts together take 14.1 s, longer than one `full` search. It is one pair behind `taught` with `quick`, so the plan's limit on the claims (same
number of pairs without a network) does not apply. For 15 of the 18 femur pairs the second X-ray was itself one of the registered ones (see the plan).

## The pairs that were missed

| Pair | Start of `control` | `full` | `slim` | `quick` | Start of `taught` | Its three searches |
| --- | --- | ---: | ---: | ---: | --- | ---: |
| femur subject02 06-17 | 30 mm, 11 degrees | 0.36 | 0.37 | **5.69** | 28 mm, 4 degrees | 0.35 to 0.37 |
| femur subject02 07-17 | 11 mm, 8 degrees | 0.41 | 0.42 | **2.70** | 5 mm, 1 degree | 0.40 to 0.44 |
| femur subject05 20-09 | 93 mm, 25 degrees | **6.54** | **6.38** | **10.88** | 13 mm, 3 degrees | 0.51 to 0.54 |
| femur subject05 21-09 | 138 mm, 20 degrees | **27.76** | **10.13** | **16.34** | 25 mm, 5 degrees | 0.74 |

Final errors in mm. The only pair that `registered` missed is pelvis subject06 005-007 (235 mm); it had two starts, and both searches failed.

- Before the run, 11 `control` starts were known to lie beyond the turns that `quick` tries. It still solved 7 of them; the four it missed
  are among these 11. The refinement presumably covers part of the remaining turn, which was not tested.
- Femur subject04, reported apart: 0 of 5 for both networks and all searches, 2.04 to 2.49 mm, the limit seen in earlier runs.

## Checks

- All 177 processes and 578 searches completed on one GPU; no search failed with an error and none was repeated. Nothing was tuned after results were seen.
- A second count in plain Python, written before the results, gives the same numbers, times and verdicts. Its first version read the pelvis landmarks in the
  wrong storage order; its errors then differed by up to 26.5 mm for searches that had failed by a wide margin, and no pair changed sides. After the
  correction all errors agree within 0.01 mm. Recomputed with the project's own function they agree within 0.0002 mm.
- One training run per network, on patients that were used before. The networks were not kept.
