# exp81: does the search still work with instruments in the X-ray?

**No.** With simulated wires and larger instruments in both X-rays, 5 of 52 practice pairs were solved, against 51 of 52 without instruments. Two remedies together bring this to 41 of 52. That is below the
limit set before the runs, so the 75 test pairs were not run.

[Plan](../../../docs/plans/2026-12-31-exp81-instruments.md) with pairs, drawings and rule, and the [settings of the remedies](../../../docs/plans/2027-01-01-exp81-remedies.md); both were written before the runs they describe.
Run on 1 January 2027 on one Colab Tesla T4 each.

## Result

Pairs below 2 mm. Two practice specimens, pelvis (24 pairs) and femur (28 pairs); real X-rays with simulated instruments; starts predicted by a network trained for the patient.

| Method | Instruments | Pelvis (needed: 23 of 24) | Femur (needed: 26 of 28) | Both |
|---|---|---:|---:|---:|
| Unchanged | none | 23 | 28 | 51 of 52 |
| | two wires | 18 | 15 | 33 of 52 |
| | wires, screw, drill, blade | 2 | 3 | **5 of 52** |
| Metal left out of the comparison, network trained with instruments | none | 23 | 26 | 49 of 52 |
| | two wires | 23 | 25 | 48 of 52 |
| | wires, screw, drill, blade | 23 | 18 | **41 of 52** |

- **Both steps suffer.** With all instruments the median error of the network's prediction rises from 15 to 217 mm on the pelvis and from 16 to 44 mm on the femur.
- **The remedies help a lot on the pelvis and not enough on the femur.** They also cost two femur pairs without instruments (26 instead of 28), which the rule did not allow.
- **Each remedy alone** was stopped as soon as a limit was out of reach: leaving out metal after 4 pairs, training with instruments after 9. These counts do not compare the two.

## What this does not show

- Real instruments: the solids are simulated, without hands, cables, scatter that varies or automatic exposure.
- Other specimens: all pairs come from two, and pairs of one specimen share X-rays and a network.
- That no remedy works. Only these two were tried, with settings chosen in advance.

## Files and counting again

`colab/` has the raw results of both runs, without images. `final/` has the summaries.

    python -m experiments.exp81_instruments aggregate --results outputs/refinement-budget-20261205/instruments/colab/remedies-results.zip \
        --source-sha256 96c231f4d0863edc696c8725deee5b74bd26cfb8080399e379851af344816fa4 --phase practice --study pair-both --out summary.json

For the unchanged method use `practice-results.zip`, `--study pair` and `d40a9657aff82b9731e19cdf76a9fd048c6972be32b38bc2d0f3cb1865bd5872`. That run came before the remedies were written; its summary was made again with the present
program and has the same counts. `final/second_count.py` counts without any code of this repository and agrees.

AI review of the code before the runs: aud_5TLoSAJ7qj and aud_IoLOk0PgqN.
