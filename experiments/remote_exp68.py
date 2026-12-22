"""Build the private T4 kernel for exp68 (docs/plans/2026-12-22-exp68-pose-only-control.md).

exp64's payload (experiments/remote_exp64.py) with exp68's driver: one Kaggle script kernel embeds a hash-verified archive
of git-tracked files, fetches the public inputs by digest, runs CPU tests, then a 32-update smoke run of the first patient
of each anatomy, then all nine patients on one GPU. A run whose training samples differ from exp65's fails, so a mismatch
stops the job in the smoke stage. No credentials, checkpoints or medical images enter the script. This tool only writes
files; it allocates no compute.
"""
import argparse
import json
from pathlib import Path

from experiments import exp64_nine_patients as exp64
from experiments import exp68_pose_only_control as exp68
from experiments import remote_exp64
from experiments.remote_exp64 import MAX_SESSION_S, assemble

CPU_TESTS = (*remote_exp64.CPU_TESTS, 'test_exp68_pose_only_control.py')
EXTRAS = [*remote_exp64.EXTRAS, exp68.PLAN, exp68.REFERENCE, 'tests/test_exp68_pose_only_control.py']
BODY = remote_exp64.BODY.replace("'experiments.exp64_nine_patients', ", "'experiments.exp68_pose_only_control', ")
# exp65's slowest PoU-FVR training job (1152 s; a pose-only update does less) and slowest registration of one network
# (femur subject02: 955 s, plus about 120 s of setup and warmup), with a third in reserve.
NEW_PATIENT_RESERVE_S = 3000


def build(out, user, slug, attempt=1, session_limit_s=MAX_SESSION_S, allow_dirty=False):
    return assemble(out, user, slug, 'all', exp64.PATIENTS, exp68.STEPS, 'exp68', attempt, session_limit_s, NEW_PATIENT_RESERVE_S,
                    extras=EXTRAS, cpu_tests=CPU_TESTS, body=BODY, allow_dirty=allow_dirty)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--user', required=True, help='Kaggle account that owns the private kernel')
    p.add_argument('--slug', required=True)
    p.add_argument('--attempt', type=int, default=1)
    p.add_argument('--session-limit-s', type=int, default=MAX_SESSION_S, help='host session limit, at most 12 h')
    p.add_argument('--allow-dirty', action='store_true', help='development only: the receipt then lists the dirty paths')
    a = p.parse_args()
    receipt = build(a.out, a.user, a.slug, a.attempt, a.session_limit_s, a.allow_dirty)
    print(json.dumps({k: receipt[k] for k in ('steps', 'patients', 'smoke', 'archive_sha256', 'kernel_sha256', 'origin')}, indent=1))


if __name__ == '__main__':
    main()
