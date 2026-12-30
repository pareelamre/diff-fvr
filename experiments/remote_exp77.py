"""Build the private T4 script for exp77 (docs/plans/2026-12-30-exp77-training-time.md).

exp64's payload (experiments/remote_exp64.py) with exp77's driver and without its registration step. No credentials, checkpoints or
medical images enter the script. This tool only writes files.
"""
import argparse
import json
from pathlib import Path

from experiments import exp64_nine_patients as exp64
from experiments import exp77_training_time as exp77
from experiments import remote_exp64
from experiments.remote_exp64 import assemble

CPU_TESTS = (*remote_exp64.CPU_TESTS, 'test_native_reproducibility.py', 'test_exp77_training_time.py')
EXTRAS = [*remote_exp64.EXTRAS, exp77.PLAN, 'tests/test_native_reproducibility.py', 'tests/test_exp77_training_time.py']
SMOKE = (('deepfluoro', 'subject02'),)
SESSION_S, NEW_PATIENT_RESERVE_S = 2 * 3600, 600


def without_registration(body):
    """exp64's job body, training only."""
    start, end = body.index("        if record['train'] == 0:\n"), body.index("        record['ok'] = ")
    body = body[:start] + body[end:]
    for old, new in (("'experiments.exp64_nine_patients', 'train'", "'experiments.exp77_training_time', 'train'"),
                     ("record['train'] == 0 and record.get('register') == 0", "record['train'] == 0")):
        if body.count(old) != 1:
            raise ValueError('exp64\'s job body changed')
        body = body.replace(old, new)
    return body


BODY = without_registration(remote_exp64.BODY)


def build(out, user, slug, attempt=1, allow_dirty=False):
    return assemble(out, user, slug, 'all', exp64.PATIENTS, exp77.STEPS, 'exp77', attempt, SESSION_S, NEW_PATIENT_RESERVE_S,
                    extras=EXTRAS, cpu_tests=CPU_TESTS, body=BODY, allow_dirty=allow_dirty, smoke=SMOKE)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--user', required=True, help='account name written into the script metadata')
    p.add_argument('--slug', default='dfvr-exp77')
    p.add_argument('--attempt', type=int, default=1)
    a = p.parse_args()
    receipt = build(a.out, a.user, a.slug, a.attempt)
    print(json.dumps({k: receipt[k] for k in ('steps', 'patients', 'smoke', 'archive_sha256', 'kernel_sha256', 'origin')}, indent=1))


if __name__ == '__main__':
    main()
