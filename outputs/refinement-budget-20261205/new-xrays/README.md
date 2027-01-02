# exp75: does the shorter Fourier search hold on new pelvis X-rays?

Plan with its rule and list of pairs, frozen before the run: `docs/plans/2026-12-27-exp75-short-search-new-xrays.md` and `docs/plans/2026-12-27-exp75-pairs.json`.
Run on 27 December 2026 on one Colab Tesla T4 from commit a8d4195, 3.1 hours in all.

    python -m experiments.exp75_new_xrays aggregate --results colab/exp75-results.zip \
        --source-sha256 b6eb828af418f68a6756bbf7e2d7014ad85b08c393aee682ceb239cb9abfcfcc --out final/summary.json

## Result

**The short search passes, from both networks.** It lost none of the pairs that the full search solves.

Pairs below 2 mm, main group (143 pairs, both X-rays never used before), and median time of a search without loading the CT:

| Start from | `full` | `slim` | Lost | Most that may be lost (95%) | Time `full` (s) | Time `slim` (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `trained`: network trained for the patient (500 updates, about 65 s) | 143/143 | 143/143 | 0 | 2.1% | 9.0 | 3.3 |
| `public`: XVR's public network, no training | 131/143 | 131/143 | 0 | 2.3% | 9.0 | 3.4 |

| Condition | Needed | `trained` | `public` |
| --- | ---: | ---: | ---: |
| 1. Lost pairs | at most 2 | 0 | 0 |
| 2. Pairs that `full` solves | at least 124 | 143 | 131 |
| 3. Time of `slim` relative to `full` | at most 0.5 | 0.37 | 0.38 |

- **First check of the whole method on X-rays that had no part in its development:** network training for the patient, then the Fourier search, solved 143 of 143 pairs. The
  median final error is 1.10 mm, the largest 1.85 mm (`full`) and 1.87 mm (`slim`).
- Both searches end in practically the same place. From `trained` they differ by at most 0.05 mm in all main pairs except two (subject02 091-103: 0.61 and 0.86 mm; 022-062:
  1.32 and 1.39 mm).
- Starts from `trained` were up to 106 mm off, median 17 mm; from `public` up to 145 mm, median 27 mm.
- The searches differ by more than 0.5 mm only in four pairs from `public` that neither solves (all end more than 100 mm off).

## What the short search does to the comparison with NanoDRR

> Added on 2 January 2027: NanoDRR drew the full CT with 500 samples per ray here. With the CT at half resolution and 64 samples it is as fast as the Fourier renderer
> ([speed check](../../../docs/plans/2026-12-31-exp78-speed-check.md)).

As the plan expected, **the Fourier renderer's advantage shrinks**. Ten pairs, same GPU, median times; every search solved all ten from both starts:

| Step | Fourier `full` (s) | NanoDRR `full` (s) | Fourier `slim` (s) | NanoDRR `slim` (s) |
| --- | ---: | ---: | ---: | ---: |
| Candidate search | 1.0 | 2.3 | 1.0 | 2.3 |
| Screening | 4.7 | 22.1 | 0.8 | 2.7 |
| Refinement (NanoDRR in all) | 3.4 | 3.1 | 1.6 | 1.6 |
| **Whole search** | **9.0** | **27.6** | **3.3** | **6.7** |
| Fourier faster by | | **3.1 times** | | **2.0 times** |

- **NanoDRR with the short search (6.7 s) is faster than the Fourier renderer with the full one (9.0 s).** The paper may not give the time of `slim` without this.
- The shorter search and the faster renderer add up: Fourier `slim` takes 3.3 s, NanoDRR `full` 27.6 s.
- The plan's 3.8 times for `full` came from the second to fourth start in exp66's processes. Here only the second start is timed, and the ratio is 3.1.
- Whole processes including loading the CT: 25.1 s with `full`, 19.6 s with `slim` (Fourier, main group). The gain of `slim` counts when the CT is already loaded.

## Seen, but not planned: training for the patient did matter

`trained` solved 12 pairs that `public` did not, and none the other way round (exact sign test, p = 0.0005), with `full` and with `slim` alike.

- In all 12 the public network's start was turned by 118 to 172 degrees and 115 to 145 mm off. The search does not look that far. The trained network's starts for
  the same pairs were 8 to 60 mm off.
- Ten of the 12 are of subject05, two of subject01. From starts within 100 mm, `public` solved 130 of 130 pairs.
- This comparison was not in the plan, there is one training per patient, and pairs of one patient are not independent. It suggests what the network is needed for:
  to get the start within the search's reach, not to make it accurate.
- By the plan, `public` passing would allow the sentence that the pelvis needs no training on the patient. **That holds only for shortening the search**; without training,
  12 of 143 pairs stay unsolved with either search.

## Subject03, reported apart

Four of its five pairs were solved by both searches from both starts. The fifth (009-016) ended at 3.1 mm every time. Its second X-rays had been used before and are only
about 10 degrees away.

## What this does not show

- Only the pelvis was tested. The femur has exp74's 18 reused pairs, in one of which `slim` was 1.3 mm worse; vessels were not tested with it.
- The X-rays are new, the patients are not. Pairs of one patient share a network and second X-rays, so the true limits are wider than 2.1% and 2.3%. With no lost
  pair at all, resampling patients cannot show by how much.
- 143 pairs do not show that the method always works: up to 2.1% unsolved would fit the result too, under the same assumption.

## Checks

- All 154 tasks, 316 search processes and 632 searches of the full run completed on one GPU. None failed and none was repeated. Nothing was tuned after results were seen.
- The small run before it (subject03 only) also completed; it is in the archive and does not count.
- A second count in plain Python, written before the results, computes the errors from the final poses and the camera files. It gives the same counts, limits, times and verdicts;
  the errors agree within 0.003 mm.
- The archive's checksum was compared with the original on the machine before the session was stopped.
- AI review of the code before the run: aud_MmGIlEGzhT, 15 findings, the accepted ones fixed first.
