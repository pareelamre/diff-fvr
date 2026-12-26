"""Build the private T4 job for exp74's step 1 (docs/plans/2026-12-26-exp74-search-teaches-network.md).

exp67's payload with one task per pair. The first stage is a small complete run of two pairs. No credentials, networks or medical images
enter the script. This tool only writes files.
"""
import argparse
import base64
import hashlib
import json
from pathlib import Path

from experiments import exp74_short_search as exp74, remote_exp64, remote_exp67, remote_exp72
from experiments.exp66_bone_pipeline import input_names
from experiments.remote_exp64 import check_launch, source_archive, write_kernel

CPU_TESTS = ('test_exp74_short_search.py', 'test_spectral_search.py', 'test_refinement_policies.py', 'test_exp67_capture_studies.py')
EXTRAS = sorted({*remote_exp72.EXTRAS, *(f'tests/{t}' for t in CPU_TESTS), exp74.PLAN, exp74.STARTS})
SESSION_S, RESERVE_S = 4 * 3600, {'short': 900}
SMOKE = ['deepfluoro_subject02_005-098', 'femur_subject04_09-21']
BODY = remote_exp67.BODY.replace("'experiments.exp67_capture_studies', 'run'", f"'{exp74.MODULE}', 'run'")


def tasks():
    return [('short', i) for i in exp74.planned()]


def inputs():
    return sorted({f"{c['dataset']}/{c['subject']}/{n}" for c in exp74.planned().values() for n in input_names(c)})


def build(out, user, attempt=1, allow_dirty=False):
    from experiments.remote_exp52_53 import PIP, PIP_NODEPS
    slug = 'dfvr-exp74-short' + (f'-{attempt}' if attempt > 1 else '')
    check_launch(slug, 'exp74', SESSION_S, max(RESERVE_S.values()))
    raw, files, origin = source_archive(allow_dirty=allow_dirty, extras=EXTRAS)
    meta = dict(results='exp74', archive_sha256=hashlib.sha256(raw).hexdigest(), origin=origin, files=files, pip_nodeps=PIP_NODEPS, pip_list=PIP + remote_exp64.EXTRA_PIP,
                cpu_tests=list(CPU_TESTS), tasks=tasks(), smoke=[('short', p) for p in SMOKE], inputs=inputs(), reserve_s=RESERVE_S, roster=exp74.STARTS,
                session_limit_s=SESSION_S, root='/tmp/dfvr-src-exp74', work='/kaggle/working', data='/tmp/dfvr-data', caches='/tmp/dfvr-caches-exp74')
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
