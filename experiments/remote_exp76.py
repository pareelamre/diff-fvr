"""Build the private T4 job for exp76 (docs/plans/2026-12-29-exp76-reference-check.md).

exp67's payload with one task per pair and one per specimen. The first stage is one pair and one specimen's X-rays that the rules do not
use. No credentials, networks or medical images enter the script. This tool only writes files.
"""
import argparse
import hashlib
import base64
import json
from pathlib import Path

from experiments import exp76_reference_check as exp76, remote_exp64, remote_exp67
from experiments.exp66_bone_pipeline import input_names
from experiments.remote_exp64 import check_launch, source_archive, write_kernel

CPU_TESTS = ('test_exp76_reference_check.py', *remote_exp67.CPU_TESTS)
EXTRAS = sorted({*remote_exp67.EXTRAS, *(f'tests/{t}' for t in CPU_TESTS), exp76.PLAN, exp76.CORRECTIONS, exp76.REPEAT_ROSTER})
SESSION_S, RESERVE_S = 4 * 3600, {'pair': 600, 'images': 1200}
BODY = remote_exp67.BODY.replace("'experiments.exp67_capture_studies', 'run'", f"'{exp76.MODULE}', 'run'")
SMOKE = [('pair', 'femur_subject05_09-24'), ('images', 'femur-subject05')]


def tasks():
    """The specimen of the question first, then the other femurs, whose pairs have two kinds of images."""
    def turn(i):
        c = exp76.planned()[i]
        return f"{c['dataset']}-{c['subject']}" != exp76.SPECIMEN, c['dataset'] != 'femur', i
    names = exp76.specimens()
    return [('pair', i) for i in sorted(exp76.planned(), key=turn)[:9]] + [('images', s) for s in names] + [('pair', i) for i in sorted(exp76.planned(), key=turn)[9:]]


def inputs():
    return sorted({f"{c['dataset']}/{c['subject']}/{n}" for c in exp76.planned().values() for n in input_names(c)})


def build(out, user, attempt=1, allow_dirty=False):
    from experiments.remote_exp52_53 import PIP, PIP_NODEPS
    slug = 'dfvr-exp76' + (f'-{attempt}' if attempt > 1 else '')
    check_launch(slug, 'exp76', SESSION_S, max(RESERVE_S.values()))
    raw, files, origin = source_archive(allow_dirty=allow_dirty, extras=EXTRAS)
    meta = dict(results='exp76', archive_sha256=hashlib.sha256(raw).hexdigest(), origin=origin, files=files, pip_nodeps=PIP_NODEPS, pip_list=PIP + remote_exp64.EXTRA_PIP,
                cpu_tests=list(CPU_TESTS), tasks=tasks(), smoke=SMOKE, inputs=inputs(), reserve_s=RESERVE_S, roster=exp76.exp67.ROSTER,
                session_limit_s=SESSION_S, root='/tmp/dfvr-src-exp76', work='/kaggle/working', data='/tmp/dfvr-data', caches='/tmp/dfvr-caches-exp76')
    code = f"import base64,json\nSOURCE=base64.b64decode('{base64.b64encode(raw).decode()}')\nMETA=json.loads({json.dumps(json.dumps(meta))})\n" + BODY
    compile(code, f'{slug}.py', 'exec')
    receipt = dict({k: v for k, v in meta.items() if k != 'files'}, slug=slug, kernel_sha256=write_kernel(out, user, slug, code), files=len(files))
    (out / 'source-receipt.json').write_text(json.dumps(receipt, indent=1))
    return receipt


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--user', required=True, help='account name written into the script metadata')
    p.add_argument('--attempt', type=int, default=1)
    a = p.parse_args()
    receipt = build(a.out, a.user, a.attempt)
    print(json.dumps(dict(tasks=len(receipt['tasks']), inputs=len(receipt['inputs']), **{k: receipt[k] for k in ('slug', 'smoke', 'archive_sha256', 'kernel_sha256', 'origin')}), indent=1))


if __name__ == '__main__':
    main()
