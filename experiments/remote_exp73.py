"""Build the private T4 jobs for exp73: step 1 (docs/plans/2026-12-26-exp73-short-training.md) and the check across anatomies
(docs/plans/2026-12-26-exp73-across-anatomies.md).

exp72's payload (experiments/remote_exp72.py) with one task per patient. The first stage is a small complete run. No credentials, checkpoints
or medical images enter the script. This tool only writes files.
"""
import argparse
import base64
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

from experiments import exp73_anatomy_check as check, exp73_short_training as exp73, remote_exp64, remote_exp67, remote_exp72
from experiments.learning_protocol import subject_identity
from experiments.remote_exp64 import check_launch, source_archive, write_kernel

CPU_TESTS = ('test_exp73_short_training.py', *remote_exp72.CPU_TESTS)
EXTRAS = sorted({*remote_exp72.EXTRAS, f'tests/{CPU_TESTS[0]}', exp73.PLAN, exp73.PAIRS, exp73.EXP55})
SESSION_S, RESERVE_S = 5 * 3600, 2400


def body(module):
    return remote_exp67.BODY.replace("'experiments.exp67_capture_studies', 'run'", f"'{module}', 'run'")


def inputs(patients=exp73.PATIENTS, pairs=exp73.pairs):
    """The CT, landmarks and CT alignment of every patient, and the X-rays its checks and pairs use."""
    names = set()
    for patient in patients:
        views = {v for c in pairs(patient) for v in c['views']}
        if patient[0] != 'ljubljana':
            views |= set(subject_identity(*patient)['views'])
        names |= {'/'.join((*patient, n)) for n in ['volume.nii.gz', 'fiducials.pt', 'warp.txt', *(f'xrays/{v}.{e}' for v in views for e in ('pt', 'dcm'))]}
    return sorted(names)


def tasks(study, patients):
    return sorted(((study, '-'.join(p)) for p in patients), key=lambda t: not t[1].startswith('femur'))  # the rules' femur patients first


BODY = body(exp73.MODULE)
JOBS = {
    'untrained': SimpleNamespace(module=exp73.MODULE, tests=CPU_TESTS, extras=EXTRAS, inputs=inputs, tasks=lambda: tasks('untrained', exp73.PATIENTS), smoke=['femur-subject02']),
    'across': SimpleNamespace(module=check.MODULE, tests=('test_exp73_anatomy_check.py', 'test_vessel_pipeline.py', *CPU_TESTS),
                              extras=sorted({*EXTRAS, 'tests/test_exp73_anatomy_check.py', 'tests/test_vessel_pipeline.py', check.PLAN}),
                              inputs=lambda: inputs(check.PATIENTS, check.cases), tasks=lambda: tasks('across', check.PATIENTS), smoke=['femur-subject01', 'ljubljana-subject02'])}


def build(out, user, study='untrained', attempt=1, allow_dirty=False):
    from experiments.remote_exp52_53 import PIP, PIP_NODEPS
    job, slug = JOBS[study], f'dfvr-exp73-{study}' + (f'-{attempt}' if attempt > 1 else '')
    check_launch(slug, 'exp73', SESSION_S, RESERVE_S)
    raw, files, origin = source_archive(allow_dirty=allow_dirty, extras=job.extras)
    meta = dict(results='exp73', archive_sha256=hashlib.sha256(raw).hexdigest(), origin=origin, files=files, pip_nodeps=PIP_NODEPS, pip_list=PIP + remote_exp64.EXTRA_PIP,
                cpu_tests=list(job.tests), tasks=job.tasks(), smoke=[(study, p) for p in job.smoke], inputs=job.inputs(), reserve_s={study: RESERVE_S}, roster=remote_exp72.exp67.ROSTER,
                session_limit_s=SESSION_S, root='/tmp/dfvr-src-exp73', work='/kaggle/working', data='/tmp/dfvr-data', caches='/tmp/dfvr-caches-exp73')
    code = f"import base64,json\nSOURCE=base64.b64decode('{base64.b64encode(raw).decode()}')\nMETA=json.loads({json.dumps(json.dumps(meta))})\n" + body(job.module)
    compile(code, f'{slug}.py', 'exec')
    receipt = dict({k: v for k, v in meta.items() if k != 'files'}, slug=slug, kernel_sha256=write_kernel(out, user, slug, code), files=len(files))
    (out / 'source-receipt.json').write_text(json.dumps(receipt, indent=1))
    return receipt


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--user', required=True, help='Kaggle account that would own the private kernel')
    p.add_argument('--study', choices=tuple(JOBS), default='untrained')
    p.add_argument('--attempt', type=int, default=1)
    a = p.parse_args()
    receipt = build(a.out, a.user, a.study, a.attempt)
    print(json.dumps(dict(tasks=receipt['tasks'], inputs=len(receipt['inputs']), **{k: receipt[k] for k in ('slug', 'smoke', 'archive_sha256', 'kernel_sha256', 'origin')}), indent=1))


if __name__ == '__main__':
    main()
