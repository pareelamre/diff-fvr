# Endoscopy pilot archive status and integration erratum

Status: retired, synthetic-only, quantitatively unvalidated. Original source: a23e1edbf8d34b26eb7db94928e82212c0898142. Integration review: aud_FkWwHvpf9a, three completed voices and one failed voice; no claim of a unanimous four-voice review.

The previous no-go is preserved as the historical project decision to stop. It is not a newly validated scientific conclusion. The original CSV, summary JSON, figure and decision text are immutable archival records. They were not rerun or corrected numerically during branch consolidation. The raw figure contains fixed annotations that are not reliably bound to the plotted run and must not be used as evidence.

## Known limitations confirmed during integration

- Perspective depth uses screen-space linear interpolation rather than reciprocal-depth interpolation; visibility is not an exact pinhole z-buffer.
- Short polyline sampling can omit endpoints, and filtering visible vertices can join disconnected runs. Official P2ILF evaluator parity was not established.
- Selection compares pose-dependent visible subsets and can favor loss of difficult support; absent target cues are not treated consistently across the geometric and spectral arms.
- Smoke/full resume keys omit configuration identity and can mix rows. Direct overwrite semantics differ between API and CLI paths.
- Figure annotations include hardcoded errors, timing, memory and verdict text; overlay/source provenance is incomplete. The old HTML generator also interpolates JSON into an executable script context.
- Sequential whole-process RSS and fixed arm order confound memory attribution. The spectral shift-to-translation mapping uses an approximate mean depth, and returned-pose rankings were not independently validated.
- Behind-camera handling differs across stages. The deformation stress contains a rigid component, and the reported TRE reference is not a best rigid fit to the deformed target.
- Some comments/candidate counts are stale; distortion coverage and several difficult tiers are incomplete, and an inherited wall-clock test can be flaky.

## Disposition

The six source/test files are preserved as `.py.txt` snapshots under [research/archive/endoscopy](../../research/archive/endoscopy/README.md), with Git-blob/hash mappings. They are not imported, installed, exposed by a CLI or discovered as active tests. This removes the retired implementation from the supported runtime; it does not claim that its algorithms were repaired. No original X-ray renderer, frozen journal measurement or active manuscript asset changes as a result.

Any future endoscopy work needs explicit renewed scope, numerical/metric fixes, data permissions and a new pre-outcome evaluation. The present CT-to-X-ray/learning work does not depend on these pilot results.
