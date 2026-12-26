"""Build the private T4 script for exp70 (docs/plans/2026-12-25-exp70-training-image-renderers.md).

exp64's payload (experiments/remote_exp64.py) with exp70's driver and its three patients. The 32-update stage also times XVR's
own renderer. No credentials, checkpoints or medical images enter the script. This tool only writes files.
"""
import argparse
import json
from pathlib import Path

from experiments import exp68_pose_only_control as exp68
from experiments import exp70_training_images as exp70
from experiments import remote_exp64
from experiments.remote_exp64 import MAX_SESSION_S, assemble

CPU_TESTS = (*remote_exp64.CPU_TESTS, 'test_xvr_learning.py', 'test_exp70_training_images.py')
EXTRAS = [*remote_exp64.EXTRAS, exp68.PLAN, exp68.REFERENCE, exp70.PLAN, 'tests/test_xvr_learning.py', 'tests/test_exp70_training_images.py']
BODY = remote_exp64.BODY.replace("'experiments.exp64_nine_patients', ", "'experiments.exp70_training_images', ")
# Registering two networks of femur subject02 takes about 1950 s (exp68: 970 s for one) and training them at most 1900 s.
NEW_PATIENT_RESERVE_S = 4500


def build(out, user, slug, attempt=1, session_limit_s=MAX_SESSION_S, allow_dirty=False):
    return assemble(out, user, slug, 'all', exp70.PATIENTS, exp70.STEPS, 'exp70', attempt, session_limit_s, NEW_PATIENT_RESERVE_S,
                    extras=EXTRAS, cpu_tests=CPU_TESTS, body=BODY, allow_dirty=allow_dirty, smoke=exp70.SMOKE)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--user', required=True, help='account name written into the script metadata')
    p.add_argument('--slug', required=True)
    p.add_argument('--attempt', type=int, default=1)
    p.add_argument('--session-limit-s', type=int, default=MAX_SESSION_S, help='host session limit, at most 12 h')
    a = p.parse_args()
    receipt = build(a.out, a.user, a.slug, a.attempt, a.session_limit_s)
    print(json.dumps({k: receipt[k] for k in ('steps', 'patients', 'smoke', 'archive_sha256', 'kernel_sha256', 'origin')}, indent=1))


if __name__ == '__main__':
    main()
