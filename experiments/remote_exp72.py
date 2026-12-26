"""Build the two private T4 kernels for exp72 (docs/plans/2026-12-26-exp72-learning-ideas.md).

exp67's payload (experiments/remote_exp67.py) with exp72's tasks: `starts` runs ideas 1 and 2, one task per patient, and `weights` idea 3.
The first stage is a small complete run. No credentials, checkpoints or medical images enter a script. This tool only writes files.
"""
import argparse
import base64
import hashlib
import json
from pathlib import Path

from experiments import exp67_capture_studies as exp67, exp72_learning_ideas as exp72, remote_exp64, remote_exp67
from experiments.remote_exp64 import check_launch, source_archive, write_kernel

CPU_TESTS = ('test_exp72_learning_ideas.py', 'test_spectral_search.py', 'test_exp67_capture_studies.py')
EXTRAS = sorted({*remote_exp67.EXTRAS, *remote_exp64.EXTRAS, *(f'tests/{t}' for t in CPU_TESTS), 'tests/test_xvr_learning.py', exp72.PLAN,
                  exp72.ARCHIVE})
BODY = remote_exp67.BODY.replace("'experiments.exp67_capture_studies', 'run'", "'experiments.exp72_learning_ideas', 'run'")
RESERVE_S = {'patient': 3600, 'weights': 2400, **{f'range-{v}': 1200 for v in exp72.VARIANTS}}
SESSION_S = 6 * 3600


def tasks(job):
    if job == 'starts':  # the patients with the most X-rays first, so that the two GPUs end together
        count = {p: sum((c['dataset'], c['subject']) == p for c in exp67.roster()['cases']) for p in exp72.PATIENTS}
        return [('patient', '-'.join(p)) for p in sorted(exp72.PATIENTS, key=lambda p: -count[p])], [('patient', 'femur-subject02')]
    return [(f'range-{v}', c) for c in exp67.study_cases('range') for v in exp72.VARIANTS], [('weights', 'all')]


def inputs(job):
    if job == 'starts':
        roster = json.loads((exp72.ROOT / 'docs/plans/2026-12-07-exp64-roster.json').read_text(encoding='utf-8'))['patients']
        cases = [dict(dataset=d, subject=s, views=set(roster[f'{d}/{s}']['views']) | {v for c in exp67.roster()['cases'] if (c['dataset'], c['subject']) == (d, s) for v in c['views']})
                 for d, s in exp72.PATIENTS]
    else:
        cases = [exp67.load_study_case('range', c) for c in exp67.study_cases('range')]
    names = {f"{c['dataset']}/{c['subject']}/{n}" for c in cases
             for n in ['volume.nii.gz', 'fiducials.pt', *(['warp.txt'] if job == 'starts' else []), *(f'xrays/{v}.{e}' for v in c['views'] for e in ('pt', 'dcm'))]}
    return sorted(names)


def build(out, user, job, attempt=1, allow_dirty=False):
    from experiments.remote_exp52_53 import PIP, PIP_NODEPS
    full, smoke = tasks(job)
    slug = f'dfvr-exp72-{job}' + (f'-{attempt}' if attempt > 1 else '')
    check_launch(slug, 'exp72', SESSION_S, max(RESERVE_S[s] for s, _ in full + smoke))
    raw, files, origin = source_archive(allow_dirty=allow_dirty, extras=EXTRAS)
    meta = dict(results='exp72', archive_sha256=hashlib.sha256(raw).hexdigest(), origin=origin, files=files, pip_nodeps=PIP_NODEPS, pip_list=PIP + remote_exp64.EXTRA_PIP,
                cpu_tests=list(CPU_TESTS), tasks=full, smoke=smoke, inputs=inputs(job), reserve_s=RESERVE_S, roster=exp67.ROSTER, session_limit_s=SESSION_S,
                root='/tmp/dfvr-src-exp72', work='/kaggle/working', data='/tmp/dfvr-data', caches='/tmp/dfvr-caches-exp72')
    code = f"import base64,json\nSOURCE=base64.b64decode('{base64.b64encode(raw).decode()}')\nMETA=json.loads({json.dumps(json.dumps(meta))})\n" + BODY
    compile(code, f'{slug}.py', 'exec')
    receipt = dict({k: v for k, v in meta.items() if k != 'files'}, slug=slug, kernel_sha256=write_kernel(out, user, slug, code), files=len(files))
    (out / 'source-receipt.json').write_text(json.dumps(receipt, indent=1))
    return receipt


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--user', required=True, help='Kaggle account that owns the private kernel')
    p.add_argument('--job', choices=('starts', 'weights'), required=True)
    p.add_argument('--attempt', type=int, default=1)
    a = p.parse_args()
    receipt = build(a.out, a.user, a.job, a.attempt)
    print(json.dumps(dict(tasks=len(receipt['tasks']), inputs=len(receipt['inputs']), **{k: receipt[k] for k in ('slug', 'smoke', 'archive_sha256', 'kernel_sha256', 'origin')}), indent=1))


if __name__ == '__main__':
    main()
