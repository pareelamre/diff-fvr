# exp71: repeat femur subject04 with the right X-ray conversion

Plan frozen 25 December 2026, before any corrected run.

## What went wrong

The X-rays of femur subject04 are stored already linearized (bone bright). All other bone X-rays here are raw (bone dark). XVR's
own scripts therefore switch linearization, background subtraction and equalization off for this patient
(`experiments/scripts/femur/register/finetuned.sh` at e5d135ca), and our two-view code does the same
(`docs/COVERAGE_EXPANSION_20261201.md`). `exp64_nine_patients.py` and the evaluation at the end of
`exp50_fourier_training_speed.py` did not. They converted these images a second time:

| View | Pixels left with any contrast | Correlation with the stored image |
| --- | ---: | ---: |
| subject04, 08 | 11.5% | -0.31 |
| subject04, 21 | 0% (blank image) | undefined |
| subjects 01, 02, 03 and 05, two views each | as intended | -0.997 to -0.998 |

(Local replica of XVR's `read_xray` steps on the two stored views of each femur.) The network, XVR's refinement and the Fourier
search before it all got the wrong image of this patient.

**Invalid, femur subject04 only:** its predictions, start errors and single-view registrations in exp64, exp65, exp68 and exp70, and
the 18 starts of exp67's `views` study taken from exp65's predictions. In the paper these are part of 53/91 and 54/91 (exp65),
of the exp64 and exp68 totals, of 162/180, 95/180, 68/180 and 105/180 (exp67), of the start errors on acquired views, and of the sentence that
Fourier-first search lost all 18 starts of this specimen.

**Not affected:** training and its speed, held-out errors (all simulated), two-view registration from reference-centred starts
(exp54, exp66, exp67 `range`), and all other patients.

## Repeat

The networks were not kept, so they are trained again. Everything except the conversion is as recorded: seed 20261205, samples,
recipes, roster, views, Tesla T4.

| Job | Networks | Repeats |
| --- | --- | --- |
| `short` | native and Fourier, 500 updates | exp64 |
| `long` | native and Fourier, 2000 updates | exp65 |
| `pose` | pose loss only, 2000 updates | exp68 |
| two-view | 18 starts from `long`'s predictions, 9 pairs, 3 methods | exp67 `views` |

The two-view job needs `long`'s predictions: its roster, `docs/plans/2026-12-25-exp71-roster.json`, holds this patient's nine pairs
of `docs/plans/2026-12-19-exp67-roster.json` with only the predicted starts replaced; pairs, seeds, methods and limits stay.
It is written and committed before that job is built. `experiments/exp71_femur04_repeat.py` puts the results into the archived summaries.

Expected Tesla T4 time from the recorded runs of this patient: `short` 45 min, `long` 1 h 30 min, `pose` 35 min,
two-view 55 min. Together about 3 h 45 min. Colab granted one GPU session, so the jobs run one after another.

## Rules, fixed now

1. The new results of this patient replace the old ones in the exp64, exp65, exp68 and exp67 `views` summaries and in the paper,
   whatever they are. No other patient's row changes. The old rows stay in the archives and are called invalid.
2. The analyses and their preset criteria stay: matched success within 10 points, the femur criterion of exp64, exp68's three
   readings. If a reading changes, the paper reports the new one.
3. Before anything is counted, every run must reproduce the digests of samples and initial states of the run it replaces
   (2000 updates: `docs/plans/2026-12-22-exp68-reference.json`, checked by exp68's analysis; 500 updates: exp64's archive). If one
   does not, nothing is replaced until the cause is found. Old and new held-out errors are reported side by side.
4. Training and registration of a patient come from one run, so the repeat's training times count too. That is the only reason;
   the old times were not wrong, and both are reported side by side.
5. A job is repeated only if it fails technically. Nothing is tuned.
6. The wider Fourier search planned for this patient is dropped if Fourier-first search now ends below 2 mm on at least 16 of its
   18 starts; the other patients' 164 starts all did. Otherwise it gets its own plan before any run. Either way rule 1 holds.
7. exp70 is not repeated. Its reading (no advantage over NanoDRR) rests on update times, which this error does not touch. Its
   rows for this patient stay in its record, marked invalid, and are not used in the paper.
