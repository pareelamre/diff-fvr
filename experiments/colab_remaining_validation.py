"""Profile identity-bound development controls after Colab CLI preparation."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from experiments.validation_protocol import (attempt_roster, load_starts, canonical_sha,
    prepared_commands, continuation_ids, validate_result)
from experiments.colab_prepared_runner import load_prepared, export_results
from experiments.learning_protocol import write_new

ROOT = Path(__file__).resolve().parents[1]


def verify_source(root, commit, archive, archive_sha):
    root = Path(root).resolve()
    if root != ROOT:
        raise ValueError('Controller imported from a different source tree')
    for name,module in tuple(sys.modules.items()):
        filename=getattr(module,'__file__',None)
        if filename and name.startswith(('experiments.','src.')) and not Path(filename).resolve().is_relative_to(root):
            raise ValueError('Project helper imported from a different source tree: '+name)
    revision = subprocess.check_output(['git','-C',str(root),'rev-parse','HEAD'],text=True).strip()
    dirty = subprocess.check_output(['git','-C',str(root),'status','--porcelain'],text=True)
    if revision != commit or dirty:
        raise ValueError('Execution source is not the declared clean snapshot')
    if hashlib.sha256(Path(archive).read_bytes()).hexdigest() != archive_sha:
        raise ValueError('Independent source archive identity differs')
    return revision


def build_jobs(prepared, phase, output, approved=None):
    commands = prepared_commands(prepared)
    pilot_ids = {r['id'] for r in attempt_roster(True)}
    if phase == 'derivatives':
        rows = [dict(id='derivatives-'+d,dataset=d) for d in commands]
    else:
        rows = attempt_roster(True) if phase == 'pilot' else [r for r in attempt_roster() if r['id'] not in pilot_ids]
    jobs = []
    for row in rows:
        interpreter, paths = commands[row['dataset']]
        folder = output/row['id']; result = folder/'result.json'
        if phase == 'derivatives':
            cmd = [interpreter,'-m','experiments.exp42_derivative_controls']
        else:
            cmd = [interpreter,'-m','experiments.exp43_native_registration','--mask',paths['--mask']]
            cmd += [arg for key in ('initializer_arm','view','mode')
                    for arg in ('--'+key.replace('_','-'),row[key])]
        cmd += [arg for key in ('--data-root','--upstream') for arg in (key,paths[key])]
        cmd += ['--dataset',row['dataset'],'--output',str(result)]
        jobs.append(dict(**row,command=cmd,folder=folder,result=result,
                         approved=approved is None or row['id'] in approved))
    return jobs


def make_continuation(pilot_root, output, budget_s=10800):
    """Select scope by observed compute cost only; never inspect final accuracy."""
    controller = json.loads((pilot_root/'controller.json').read_text())
    terminal = json.loads((pilot_root/'terminal.json').read_text())
    identity = {k:controller[k] for k in ('source_commit','source_archive_sha256','freeze_canonical_sha256')}
    remaining = max(0.,budget_s-terminal['wall_s'])
    costs = {(r['dataset'],r['mode']):max(1.,r['wall_s'])*1.25
             for r in terminal['attempts'] if r['status']=='complete'}
    prior = {r['id'] for r in attempt_roster(True)}
    candidates = sorted((r for r in attempt_roster() if r['id'] not in prior),
                        key=lambda r:(r['initializer_arm']!='native_ncc_geo',r['id']))
    approved=[];deferred={}
    for row in candidates:
        estimate=costs.get((row['dataset'],row['mode']))
        if estimate is None:
            deferred[row['id']]='No successful matching pilot cost'
        elif estimate > remaining:
            deferred[row['id']]='Conservative measured-cost estimate exceeds remaining compute budget'
        else:
            approved.append(row['id']);remaining-=estimate
    decision=dict(schema='DFVR-CONTINUATION-1',identity=identity,
                  pilot_terminal_sha256=canonical_sha(terminal),approved_attempts=approved,
                  deferred=deferred,budget_s=budget_s,pilot_wall_s=terminal['wall_s'],
                  estimated_remaining_budget_s=remaining,estimated_costs={str(k):v for k,v in costs.items()},
                  rule='NCC/geodesic remaining views first, then mask models; measured wall x1.25; no accuracy selection')
    continuation_ids(terminal,decision,identity)
    write_new(output,decision)
    return decision


def execute_jobs(jobs, output, phase, freeze_sha, runner, budget_s=10800):
    """Predeclared roster survives job setup/worker/validation failures."""
    started=time.monotonic(); deadline=started+budget_s
    rows=[dict(**{k:v for k,v in j.items() if k not in ('folder','result','command','approved')},
               status='unstarted',reason='Not reached') for j in jobs]
    try:
        for index,(job,row) in enumerate(zip(jobs,rows)):
            if not job['approved']:
                row.update(status='deferred',reason='Excluded by recorded compute-cost continuation decision')
                continue
            remaining=deadline-time.monotonic()
            if remaining<=0:
                row['reason']='Compute deadline reached';continue
            t0=time.monotonic()
            try:
                job['folder'].mkdir()
                with (job['folder']/'worker.log').open('x') as log:
                    resource=runner(job['command'],job['folder']/'resources.json',
                        gpu_required=True,stdout=log,env=dict(os.environ,PYTHONPATH=str(ROOT)),
                        protocol_sha256=freeze_sha,result_path=job['result'],
                        timeout_s=min(3600 if phase=='derivatives' else 900,remaining))
                row['resources']=resource
                if resource['status']!='ok' or resource['returncode']!=0:
                    raise RuntimeError('Worker or process telemetry invalid')
                result=json.loads(job['result'].read_text())
                validate_result(job,result,derivatives=phase=='derivatives')
                row.update(status='complete',reason=None)
            except Exception as exc:  # aqg: top-level boundary - every planned job retained
                row.update(status='failed',error=f'{type(exc).__name__}: {exc}',reason=None)
                resource_path=job['folder']/'resources.json'
                if resource_path.is_file():
                    try:
                        row['resources']=json.loads(resource_path.read_text())
                    except (ValueError,OSError) as resource_error:
                        row['resource_error']=str(resource_error)
            finally:
                row['wall_s']=time.monotonic()-t0
            write_new(output/f'attempt-{index:02d}.json',row)
            print('ATTEMPT',job['id'],row['status'],flush=True)
    finally:
        terminal=dict(status='complete' if all(r['status']=='complete' for r in rows) else 'incomplete',
                      attempts=rows,wall_s=time.monotonic()-started,
                      compute_budget_s=budget_s,export_outside_compute_deadline=True)
        write_new(output/'terminal.json',terminal)
    return terminal


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source-root',type=Path,required=True)
    p.add_argument('--source-commit',required=True)
    p.add_argument('--source-archive',type=Path,required=True)
    p.add_argument('--source-archive-sha',required=True)
    p.add_argument('--prepared',type=Path,required=True)
    p.add_argument('--prepared-sha',required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--phase',choices=('pilot','remainder','derivatives'),required=True)
    p.add_argument('--pilot-root',type=Path)
    p.add_argument('--decision',type=Path)
    p.add_argument('--decision-sha')
    args=p.parse_args()
    if args.output.exists() or args.output.with_suffix('.zip').exists():
        raise FileExistsError('Refusing to overwrite an experiment')
    revision=verify_source(args.source_root,args.source_commit,args.source_archive,args.source_archive_sha)
    prepared=load_prepared(args.prepared,args.prepared_sha)
    _,freeze=load_starts();freeze_sha=canonical_sha(freeze)
    identity=dict(source_commit=revision,source_archive_sha256=args.source_archive_sha,
                  freeze_canonical_sha256=freeze_sha)
    approved=None
    if args.phase=='remainder':
        if not (args.pilot_root and args.decision and args.decision_sha):
            raise ValueError('Remainder requires matching pilot and hash-bound scope decision')
        if hashlib.sha256(args.decision.read_bytes()).hexdigest()!=args.decision_sha:
            raise ValueError('Continuation decision hash differs')
        pilot_controller=json.loads((args.pilot_root/'controller.json').read_text())
        if {k:pilot_controller[k] for k in identity}!=identity:
            raise ValueError('Pilot source/protocol differs')
        approved=continuation_ids(json.loads((args.pilot_root/'terminal.json').read_text()),
                                  json.loads(args.decision.read_text()),identity)
    jobs=build_jobs(prepared,args.phase,args.output,approved)
    os.chdir(ROOT)
    from experiments.process_resources import run_profiled
    args.output.mkdir(parents=True,exist_ok=False)
    shutil.copyfile(args.source_archive,args.output/'executed-source.tar.gz')
    if args.decision:
        shutil.copyfile(args.decision,args.output/'continuation-decision.json')
    write_new(args.output/'controller.json',dict(phase=args.phase,**identity,freeze=freeze,
        prepared_sha256=args.prepared_sha,planned_attempts=[j['id'] for j in jobs],
        approved_attempts=[j['id'] for j in jobs if j['approved']],started_unix=time.time()))
    try:
        terminal=execute_jobs(jobs,args.output,args.phase,freeze_sha,run_profiled)
    finally:
        exported=export_results(args.output)
        print('ARTIFACT_READY',exported['path'],flush=True)
    if terminal['status']!='complete':
        raise SystemExit(1)


if __name__=='__main__':
    main()
