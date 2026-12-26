# exp64 decision note (2026-12-08)

**Correction, 25 December 2026:** the rows of femur subject04 come from wrongly converted X-rays. Successes and decisions do not change, but its
start errors, final errors and times do, and with them the medians and time ratios below. Corrected version: [../femur04-repeat/final/exp64/report.md](../femur04-repeat/final/exp64/report.md).

Final. The preregistered `aggregate` (plan `docs/plans/2026-12-07-exp64-nine-patient-extension.md`) was run unchanged on all
nine patients; output in `final/report.md` and `final/summary.json`. Success = final mTRE < 2 mm.

## Sources

| Patients | Kaggle run | Archive | Folder |
| --- | --- | --- | --- |
| DeepFluoro subject02-06, femur subject05 | kernel a, attempt 2 | c72d1759d65f... | `kaggle-a/full/` |
| Femur subject03 | kernel b, attempt 2 | c72d1759d65f... | `kaggle-b/full/femur-subject03` |
| Femur subject02, subject04 | kernel b, attempt 3 | 633311452f99... | `kaggle-b-attempt3/full/` |

All on Tesla T4. Each patient's training and registration come from the same run (the aggregator checks that the
registered checkpoints are that run's). Secondary 11-patient table: exp61's subject01 rows (native and Fourier R1).

Each run folder keeps the run's `exp64-results.zip` (every output except checkpoints) with its SHA-256. The `full/` and
`smoke/` folders named here are that zip unpacked in place; unpack it there to rerun `aggregate`.

## Deviations from the plan

The plan stays as frozen; deviations are recorded here.

- **Attempt 1** of kernel a stopped after 48 s in the worker's CPU tests, before any training: Kaggle's installed `tests`
  package shadowed the archive's tests folder. Only the launcher changed for attempt 2 (archive c72d1759... unchanged).
- **Start guard.** Attempt 2 stopped femur subject02 and subject04 at exp43's start guard. The guard compared each
  translation component with a relative tolerance, and XVR's float32 Euler round trip changes a near-zero component by
  ~1e-4 mm (cause in `STATUS.md`). Attempt 3 uses exp64's own guard, `check_native_start`: exp43's atol and rtol, with the
  relative part taken on the translation's length (8.4e-3 mm per component at 827 mm, far below the 2 mm success
  threshold). Nothing else changed: the archives differ only in `experiments/exp64_nine_patients.py` and its test. Both
  femur patients were trained and registered again from scratch, as the plan requires after a failure. Attempt 2's
  partial rows for them (9 and 28) are not used.
- **Final-stage check.** The plan's check that "the final-stage resolution equals the pyramid's last stage" was written
  for the xvr-final and fourier-final arms, which the plan dropped. In its place, the aggregator checks that both arms of
  every start ran the protocol's full 3-stage pyramid on the same stage shapes.
- **After the run (audit aud_yjmoENE5nQ).** The committed `exp64_nine_patients.py` differs from the executed ones
  (529821fb... in archive c72d1759... for attempts 1 and 2, 25cb6c3f... in archive 63331145... for attempt 3; the report
  shows each patient's archive and `final/summary.json` also records the exp64 digest). The guard also
  rejects infinite entries, which the tolerance alone let through; every executed start was finite. The aggregator
  (run locally) now fails closed on incomplete or extra rows, nonfinite values, journal or GPU mismatches, differing
  protocols, roster digest and incomplete subject01 inputs. Rerunning it on the same data gives identical numbers.

## Results (nine patients, 91 views)

| Comparison | Starts | Baseline | Fourier | Gained/lost (p) | Patients better | 95% patient-bootstrap interval |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Whole pipeline, pooled | 91 | 51 | 53 | 2/0 (0.5) | 1/9 | +0.000 to +0.071 |
| Whole pipeline, DeepFluoro | 52 | 47 | 47 | 0/0 (1) | 0/5 | +0.000 to +0.000 |
| Whole pipeline, femur | 39 | 4 | 6 | 2/0 (0.5) | 1/4 | +0.000 to +0.143 |
| Refinement, femur (both initializers) | 78 | 10 | 15 | 6/1 (0.125) | 2/4 | +0.000 to +0.125 |
| Refinement, DeepFluoro (both initializers) | 104 | 94 | 94 | 0/0 (1) | 0/5 | +0.000 to +0.000 |

Whole pipeline = Fourier-trained XVR vs native-trained XVR, both followed by XVR's pyramid. Refinement = Fourier search +
pyramid vs pyramid alone, over both initializers.

- **Speed.** Training, native / Fourier: 1.77x median (1.76-1.78 across the nine patients). Whole pipeline: 1.52x
  pooled (1.36-1.70); 1.61x on DeepFluoro, 1.39x on femur. The Fourier search adds time: pyramid / (search + pyramid)
  per start is 0.60 on DeepFluoro and 0.89 on femur.
- **Femur is hard for 500-update initializers.** Median start mTRE: 84 mm native, 56 mm Fourier (DeepFluoro: 21-22 mm).
  Success is 4-8 of 39 views. Subject04 is 0/9 in every arm, and subject05 is 0-1/9.
- **The DeepFluoro intervals are zero-width** because no view changed outcome between arms (0 gained, 0 lost on 52 and 104
  paired starts). That is agreement, not a precision claim.

## Preregistered decisions

- **Matched success (H1): yes.** The pooled interval's lower end is +0.000, above the -0.10 margin. The Fourier
  pipeline registered 53 of 91 views against 51 for the native pipeline, and was 1.52x faster end to end.
- **Femur refinement gain (H2): no.** The femur sign test gives p = 0.125 (6 gained, 1 lost), and only 2 of 4 femur
  patients improve. The rule needs more gains than losses with p < 0.05, and at least 3 of 4. Subject01's 22/30 against
  18/30 is reported as not confirmed on new patients. The direction agrees (15 against 10).

**Limitation.** Both tests count paired starts as independent, but the two initializers of a view share its image, and
the views of a patient share its anatomy and models. The percentile bootstrap resamples only nine patients and can
collapse to a point, as it does on DeepFluoro. The p-values and intervals are therefore optimistic. The matched-success
claim rests on 2 gained and 0 lost pooled views, all in femur subject02; the patients-better counts are the patient-level
check.

## Secondary: 11 patients (adds subject01)

| Group | Comparison | Starts | Baseline | Fourier | Gained/lost (p) | Patients better | 95% interval |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| Pooled | Whole pipeline | 127 | 80 | 80 | 2/2 (1) | 1/11 | -0.047 to +0.046 |
| Femur | Whole pipeline | 49 | 11 | 11 | 2/2 (1) | 1/5 | -0.122 to +0.115 |
| Femur | Refinement | 98 | 22 | 29 | 11/4 (0.118) | 3/5 | +0.021 to +0.120 |
| Pooled | Refinement | 254 | 160 | 167 | 11/4 (0.118) | 3/11 | +0.000 to +0.064 |

## Run-to-run note (not part of the analysis)

Femur subject02 and subject04 ran in both attempts.

- **Native training** reproduced bit for bit: same checkpoint SHA-256 (b35d6c3d..., 40747b66...).
- **Fourier2 training** did not: different checkpoints each attempt.
- **Overlapping registration rows** (`kaggle-b-attempt3/attempt-overlap-check.py`): native xvr-pyramid rows matched. Rows that use the
  Fourier initializer or the Fourier search differed, by up to 94 mm on failed femur subject04 starts. No row
  changed success between attempts: 37 overlapping rows, all below or all above 2 mm in both attempts.

The preregistered analysis uses one run per arm, as planned; this variance is a limitation to state, not a reason to
pool attempts.
