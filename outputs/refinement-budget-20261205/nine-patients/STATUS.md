# exp64 status (2026-12-08)

Final: see `decision.md` and `final/`. History below. Kaggle attempt 2 (archive c72d1759…, both kernels attempt 2, T4) completed:

- Kernel a (DeepFluoro subject02-06, femur subject05): all six patients trained and registered (`kaggle-a/launch-status.json`, ok=true).
- Kernel b (femur subject02-04): subject03 complete. subject02 and subject04 trained, but registration stopped at the
  exp43 initializer guard `check_effective_pose` ("Effective native initializer differs from the frozen learned matrix")
  after 9 and 28 journaled rows (`kaggle-b/full/femur-subject0{2,4}/register/trials.jsonl`).

Cause (subject02, reproduced; subject04's failing start was not journaled): XVR's `Pose` stores the start as ZXY Euler
angles plus `R^T t` and rebuilds `t' = R' (R^T t)`, so float32 rounding in R (~1e-7) becomes ~1e-4 mm in t at |t| ~ 800 mm.
The guard's elementwise `torch.allclose(atol=1e-4, rtol=1e-5)` rejects this when one translation component is near zero.
A numpy float32 replica (`kaggle-b/guard-roundtrip-check.py`) flags exactly the failing start (femur subject02, view 07,
native, xvr-pyramid: 1.2e-4 on one translation entry, 0.14 µm) and passes the other 481 saved starts; the largest
round-trip error across all 482 is 1.9 µm. Not a change of pose.

`provisional-seven-patients/` runs the unchanged preregistered `analyse()` on the seven complete patients. It is not the
preregistered result: the femur decision needs all four femur patients.

## Attempt 3 (pushed 2026-12-08T13:56:33Z)

Femur subject02 and subject04 rerun (training and registration) on kernel b's slug, version 3, archive 633311452f99...,
with exp64's own start guard `check_native_start` (exp43's atol and rtol, rtol on the translation's length). Only
`experiments/exp64_nine_patients.py` and its test changed; see the ledger section "Launch attempt 3".

Attempt 3 completed 2026-12-08 (T4, 4613 s wall; smoke and both patients ok): `kaggle-b-attempt3/`. The final
nine-patient aggregate is in `final/` and the decisions in `decision.md`: matched success yes, femur refinement gain no.
