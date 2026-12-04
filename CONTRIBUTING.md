# Contributing to Diff-FVR

Start from current `main` and use a descriptive topic branch. Keep a pull request focused on one behavior or research question. Include the problem, resulting behavior, verification and source/evidence references. Discuss large API or methodological changes in an issue before implementation.

## Set up and verify

Use Python 3.10+ in a virtual environment. Install `python -m pip install -e ".[torch,test]"`, then run `python -m unittest discover -s tests -p "test_*.py" -v` and `python tests/test_core_engine.py`. CI checks the base installation without PyTorch, the complete CPU test environment and CLI entrypoints. GPU-specific claims require separately recorded GPU execution; passing CPU CI does not verify them.

For behavior changes, add a focused regression reproducing the problem and retain existing assertions. Avoid tests that only restate implementation details. Run the smallest relevant checks during development and the complete required checks before integration. Keep optional backends optional for the base package. Do not add a dependency for functionality already supplied by the standard library or an existing helper.

## Research evidence

Freeze dataset roles, case/view rosters, settings, seeds, initialization and stopping rules before outcomes. Distinguish acquired images, synthetic targets and development versus evaluation anatomy. Record all attempts, failures and exclusions; repeated starts or views are not independent subjects.

Bind results to the executed source and environment. Report preparation, training/search, refinement and complete-worker costs with their actual boundaries. Record physical GPU identity and sampled-memory limitations. Do not infer neural-training benefit from rendering throughput or image similarity alone. Retain negative results and avoid selecting favorable checkpoints, seeds or finite-difference tolerances after evaluation.

Preserve frozen submission artifacts and result archives. Add an explicitly versioned correction or follow-up instead of overwriting historical measurements. Update the README and evidence index when conclusions change. The separate manuscript repository owns the active EMBC paper; move assets through reviewed, provenance-recorded updates.

## Data, conduct and support

Use minimal synthetic examples in public reports. Do not commit credentials, private patient data, restricted dataset files or model checkpoints. Verify dataset and image-publication permissions independently of the software license. Attribute upstream renderers, datasets and reused code.

Keep discussions respectful, specific and evidence-based. For bugs, include the commit, Python/dependency versions, device, exact command and a minimal reproducer. Send sensitive vulnerability reports through the contact in [SECURITY.md](SECURITY.md), rather than a public issue.
