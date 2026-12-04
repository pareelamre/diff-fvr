"""Bound the entire diagnostic controller and recover terminal rows on timeout."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from experiments.learning_protocol import wait_owned_process,write_new
from experiments.derivative_resolution import reconcile
from experiments.derivative_resolution_execution import journal_rows


def supervise(command,timeout=3500):
    process=subprocess.Popen(command,env=dict(os.environ),start_new_session=True)
    started=time.monotonic()
    try:return dict(returncode=wait_owned_process(process,timeout),timed_out=False,wall_s=time.monotonic()-started)
    except subprocess.TimeoutExpired:return dict(returncode=None,timed_out=True,wall_s=time.monotonic()-started)


def main(args):
    command=[sys.executable,'-u','-m','experiments.colab_derivative_resolution']+args.controller_args
    result=supervise(command);out=Path(args.controller_args[args.controller_args.index('--output')+1]);out.mkdir(parents=True,exist_ok=True)
    if result['returncode']!=0 or result['timed_out']:
        recovered=[dict(r,dataset=d,worker_accepted=False) for d in ('deepfluoro','femur') for r in reconcile(journal_rows(out/d),'Supervisor timeout or controller failure')]
        write_new(out/'supervisor-recovery-probes.json',recovered)
    write_new(out/'supervisor.json',dict(result,scope='Entire controller and tracked descendants; controller budget3300, watchdog3500, collection reserve before3600',status='ok' if result['returncode']==0 and not result['timed_out'] else 'incomplete'))
    if result['returncode']!=0 or result['timed_out']:raise SystemExit('Supervised diagnostic incomplete')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('controller_args',nargs=argparse.REMAINDER)
    args=parser.parse_args()
    if args.controller_args[:1]==['--']:args.controller_args=args.controller_args[1:]
    main(args)
