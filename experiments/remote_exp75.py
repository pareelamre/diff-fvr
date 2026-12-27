"""Build the private T4 job for exp75 (docs/plans/2026-12-27-exp75-short-search-new-xrays.md).

exp67's payload with the six networks first and then one task per pair. The first stage is a small complete run on a pair that the rule does
not use. No credentials, networks or medical images enter the script. This tool only writes files.
"""
import argparse
import base64
import hashlib
import json
from pathlib import Path

from experiments import exp75_new_xrays as exp75, remote_exp64, remote_exp67, remote_exp72
from experiments.exp66_bone_pipeline import input_names
from experiments.remote_exp64 import check_launch, source_archive, write_kernel

CPU_TESTS = ('test_exp75_new_xrays.py', 'test_exp74_short_search.py', *remote_exp72.CPU_TESTS)
EXTRAS = sorted({*remote_exp72.EXTRAS, *(f'tests/{t}' for t in CPU_TESTS), exp75.PLAN, exp75.PAIRS, exp75.exp73.PLAN, exp75.exp73.PAIRS, exp75.exp74.PLAN, exp75.exp74.STARTS})
SESSION_S, RESERVE_S = 6 * 3600, {'network': 900, 'pair': 900}
BODY = remote_exp67.BODY.replace("'experiments.exp67_capture_studies', 'run'", f"'{exp75.MODULE}', 'run'")


def tasks():
    """The networks, then the pairs of all patients in turn, so that a session that ends early has pairs of every patient."""
    by_patient = {}
    for i, c in exp75.planned().items():
        by_patient.setdefault(c['subject'], []).append(i)
    turns = sorted((k / len(ids), s, i) for s, ids in by_patient.items() for k, i in enumerate(ids))
    return [('network', f'{exp75.DATASET}-{s}') for s in by_patient] + [('pair', i) for _, _, i in turns]


SMOKE = [('network', f'{exp75.DATASET}-{exp75.APART}'), ('pair', next(i for i, c in exp75.planned().items() if c['subject'] == exp75.APART))]


def inputs():
    return sorted({f"{c['dataset']}/{c['subject']}/{n}" for c in exp75.planned().values() for n in ['warp.txt', *input_names(c)]})


def build(out, user, attempt=1, allow_dirty=False):
    from experiments.remote_exp52_53 import PIP, PIP_NODEPS
    slug = 'dfvr-exp75' + (f'-{attempt}' if attempt > 1 else '')
    check_launch(slug, 'exp75', SESSION_S, max(RESERVE_S.values()))
    raw, files, origin = source_archive(allow_dirty=allow_dirty, extras=EXTRAS)
    meta = dict(results='exp75', archive_sha256=hashlib.sha256(raw).hexdigest(), origin=origin, files=files, pip_nodeps=PIP_NODEPS, pip_list=PIP + remote_exp64.EXTRA_PIP,
                cpu_tests=list(CPU_TESTS), tasks=tasks(), smoke=SMOKE, inputs=inputs(), reserve_s=RESERVE_S, roster=exp75.exp67.ROSTER,
                session_limit_s=SESSION_S, root='/tmp/dfvr-src-exp75', work='/kaggle/working', data='/tmp/dfvr-data', caches='/tmp/dfvr-caches-exp75')
    code = f"import base64,json\nSOURCE=base64.b64decode('{base64.b64encode(raw).decode()}')\nMETA=json.loads({json.dumps(json.dumps(meta))})\n" + BODY
    compile(code, f'{slug}.py', 'exec')
    receipt = dict({k: v for k, v in meta.items() if k != 'files'}, slug=slug, kernel_sha256=write_kernel(out, user, slug, code), files=len(files))
    (out / 'source-receipt.json').write_text(json.dumps(receipt, indent=1))
    return receipt


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--user', required=True, help='Kaggle account that would own the private kernel')
    p.add_argument('--attempt', type=int, default=1)
    a = p.parse_args()
    receipt = build(a.out, a.user, a.attempt)
    print(json.dumps(dict(tasks=len(receipt['tasks']), inputs=len(receipt['inputs']), **{k: receipt[k] for k in ('slug', 'smoke', 'archive_sha256', 'kernel_sha256', 'origin')}), indent=1))


if __name__ == '__main__':
    main()
