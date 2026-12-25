"""Build the private T4 scripts that repeat femur subject04 (docs/plans/2026-12-25-exp71-femur04-repeat.md).

exp64's payload with exp64's and exp68's drivers, for this patient only. One script per job, one Colab session each. No
credentials, checkpoints or medical images enter a script. This tool only writes files.
"""
import argparse
import json
from pathlib import Path

from experiments import remote_exp64, remote_exp68
from experiments.remote_exp64 import MAX_SESSION_S, assemble

PLAN = 'docs/plans/2026-12-25-exp71-femur04-repeat.md'
PATIENT = ('femur', 'subject04')
# job -> (updates, launcher whose driver, tests and inputs it uses, results folder, 32-update stage). exp68's driver has no archived
# 32-update run of this patient to pair with, so that job starts with the full run.
JOBS = {'short': (500, remote_exp64, 'exp64', [PATIENT]), 'long': (2000, remote_exp64, 'exp65', [PATIENT]),
        'pose': (2000, remote_exp68, 'exp68', [('femur', 'subject02')])}


def build(out, user, job, attempt=1, session_limit_s=MAX_SESSION_S, allow_dirty=False):
    steps, launcher, results, smoke = JOBS[job]
    return assemble(out, user, f'dfvr-exp71-{job}', job, [PATIENT], steps, results, attempt, session_limit_s, launcher.NEW_PATIENT_RESERVE_S,
                    extras=[*launcher.EXTRAS, PLAN], cpu_tests=launcher.CPU_TESTS, body=launcher.BODY, allow_dirty=allow_dirty, smoke=smoke)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--user', required=True, help='account name written into the script metadata')
    p.add_argument('--job', choices=tuple(JOBS), required=True)
    p.add_argument('--attempt', type=int, default=1)
    a = p.parse_args()
    receipt = build(a.out, a.user, a.job, a.attempt)
    print(json.dumps({k: receipt[k] for k in ('kernel', 'steps', 'patients', 'smoke', 'archive_sha256', 'kernel_sha256', 'origin')}, indent=1))


if __name__ == '__main__':
    main()
