"""Build the private T4 job for exp81 (docs/plans/2026-12-31-exp81-instruments.md).

exp67's payload with the networks first and then one task per pair. The first stage runs every step once on a practice pair, for the unchanged method after
a check of the drawing on one pelvic and one femoral pair; nothing else starts if one of these fails. No credentials, networks or medical images enter the script, and the
copies of the X-rays never enter the results. This tool only writes files.
"""
import argparse
import base64
import hashlib
import json
from pathlib import Path

from experiments import exp81_instruments as exp81, remote_exp64, remote_exp67, remote_exp72
from experiments.exp66_bone_pipeline import input_names
from experiments.remote_exp64 import check_launch, source_archive, write_kernel

CPU_TESTS = ('test_exp81_instruments.py', 'test_exp81_remedies.py', *remote_exp72.CPU_TESTS)
EXTRAS = sorted({*remote_exp72.EXTRAS, *(f'tests/{t}' for t in CPU_TESTS), exp81.DRAWINGS, exp81.exp73.PLAN, exp81.exp73.PAIRS})
PHASES = ('practice', 'remedies', 'test')  # the remedies are tried on the practice pairs
SESSION_S, RESERVE_S = 8 * 3600, {'check': 900, 'network': 1800, 'taught': 1800, **dict.fromkeys(exp81.METHODS, 900)}
BODY = remote_exp67.BODY.replace("'experiments.exp67_capture_studies', 'run'", f"'{exp81.MODULE}', 'run'")


def patient(case):
    return f"{case['dataset']}-{case['subject']}"


def pairs(phase):
    return exp81.planned('test' if phase == 'test' else 'practice')


def tasks(phase):
    """The networks, then the pairs of all patients in turn, so that a session that ends early has pairs of every patient. Of the remedies, both
    together come first and are searched in full; the single ones follow pair by pair and end once a limit is out of reach."""
    by_patient = {}
    for i, c in pairs(phase).items():
        by_patient.setdefault(patient(c), []).append(i)
    turns = [i for _, _, i in sorted((k / len(ids), p, i) for p, ids in by_patient.items() for k, i in enumerate(ids))]
    if phase == 'remedies':
        return [(s, p) for s in ('network', 'taught') for p in by_patient] + [('pair-both', i) for i in turns] + [(s, i) for i in turns for s in exp81.ENDS_EARLY]
    return [('network', p) for p in by_patient] + [('pair', i) for i in turns]


def smoke(phase='practice'):
    """Always practice pairs: the small run must show nothing of the test."""
    first = {}
    for c in exp81.planned('practice').values():
        first.setdefault(c['dataset'], c)
    if phase == 'remedies':  # the drawing was checked before the practice
        return [('network', patient(first['femur'])), ('taught', patient(first['femur'])), ('pair-both', first['femur']['id'])]
    return [('check', c['id']) for c in first.values()] + [('network', patient(first['femur'])), ('pair', first['femur']['id'])]


def inputs(phase):
    cases = [*pairs(phase).values(), *(exp81.every()[i] for s, i in smoke(phase) if s not in ('network', 'taught'))]
    return sorted({f"{c['dataset']}/{c['subject']}/{n}" for c in cases for n in ['warp.txt', *input_names(c)]})


def build(out, user, phase='practice', attempt=1, allow_dirty=False):
    from experiments.remote_exp52_53 import PIP, PIP_NODEPS
    slug = f'dfvr-exp81-{phase}' + (f'-{attempt}' if attempt > 1 else '')
    check_launch(slug, 'exp81', SESSION_S, max(RESERVE_S.values()))
    raw, files, origin = source_archive(allow_dirty=allow_dirty, extras=EXTRAS)
    meta = dict(results='exp81', archive_sha256=hashlib.sha256(raw).hexdigest(), origin=origin, files=files, pip_nodeps=PIP_NODEPS, pip_list=PIP + remote_exp64.EXTRA_PIP,
                cpu_tests=list(CPU_TESTS), tasks=tasks(phase), smoke=smoke(phase), inputs=inputs(phase), reserve_s=RESERVE_S, roster=exp81.exp67.ROSTER,
                session_limit_s=SESSION_S, root='/tmp/dfvr-src-exp81', work='/kaggle/working', data='/tmp/dfvr-data', caches='/tmp/dfvr-caches-exp81')
    code = f"import base64,json\nSOURCE=base64.b64decode('{base64.b64encode(raw).decode()}')\nMETA=json.loads({json.dumps(json.dumps(meta))})\n" + BODY
    compile(code, f'{slug}.py', 'exec')
    receipt = dict({k: v for k, v in meta.items() if k != 'files'}, slug=slug, kernel_sha256=write_kernel(out, user, slug, code), files=len(files))
    (out / 'source-receipt.json').write_text(json.dumps(receipt, indent=1))
    return receipt


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--user', required=True, help='Kaggle account that would own the private kernel')
    p.add_argument('--phase', choices=PHASES, default='practice', help='the test runs once, after the practice was reported and released')
    p.add_argument('--attempt', type=int, default=1)
    a = p.parse_args()
    receipt = build(a.out, a.user, a.phase, a.attempt)
    print(json.dumps(dict(tasks=len(receipt['tasks']), inputs=len(receipt['inputs']), **{k: receipt[k] for k in ('slug', 'smoke', 'archive_sha256', 'kernel_sha256', 'origin')}), indent=1))


if __name__ == '__main__':
    main()
