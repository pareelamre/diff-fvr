"""Bounded, source-bound native-contrast qualification and learning runs."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from experiments.learning_protocol import write_new
from experiments.process_resources import run_profiled,NvmlMemory
from experiments.native_cache_protocol import execution_identity,verify_archive,estimate_job,pair_checks,compare_checkpoints


def execute(args,rows):
    root=Path(__file__).resolve().parents[1]
    os.chdir(root)
    revision=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    if revision!=args.snapshot or subprocess.check_output(['git','status','--porcelain']).strip():raise ValueError('Execution source differs from clean declared snapshot')
    verify_archive(root,args.archive,args.archive_sha)
    identity=execution_identity(root)
    memory=NvmlMemory();gpu=memory.identity;memory.close()
    if 'T4' not in gpu['name']:raise ValueError('Study requires a physical T4')
    prepared=[json.loads(line) for line in args.prepared.read_text().splitlines()]
    if len(prepared)!=2 or {r['stage'] for r in prepared}!={'deepfluoro','femur'} or any(r['status']!='complete' for r in prepared):raise ValueError('Incomplete prepared input roster')
    paths={}
    for row in prepared:
        cmd=row['result']['command'];paths[row['stage']]={key:cmd[cmd.index(key)+1] for key in ('--data-root','--upstream','--foundation','--warp')}
    jobs=[];decision=None;qualified={}
    if args.phase!='qualification':
        if args.qualification_root is None:raise ValueError('Missing qualification root')
        for dataset in paths:
            path=args.qualification_root/dataset/'qualification.json';q=json.loads(path.read_text())
            resources=json.loads((args.qualification_root/(dataset+'-resources.json')).read_text())
            if not q['passed'] or q['preprocessing_speedup']<=1.2 or q['break_even_updates'] is None or q['break_even_updates']>=500:raise ValueError('Qualification, speed or break-even gate failed')
            if q['identity']!=identity or resources['status']!='ok' or resources['returncode']!=0 or resources['gpu_identity']!=gpu:raise ValueError('Qualification source/dependency/GPU differs')
            qualified[dataset]=path
    if args.phase=='main':
        if args.integration_root is None:raise ValueError('Missing completed integration root')
        estimates=[];gpus=[];sources=[];per_job={}
        for dataset in paths:
            pair=[]
            for arm in ('native','cached'):
                name=f'{dataset}-{arm}-20261203';folder=args.integration_root/name
                pair.append(json.loads((folder/'summary.json').read_text()))
                resources=json.loads((args.integration_root/(name+'-resources.json')).read_text())
                if resources['status']!='ok' or resources['returncode']!=0 or pair[-1]['steps']!=8:raise ValueError('Integration did not complete with valid telemetry')
                gpus.append(resources['gpu_identity']);sources.append(pair[-1]['identity'])
                per_job[(dataset,arm)]=estimate_job(pair[-1],resources);estimates.append((3 if arm=='native' else 2)*per_job[(dataset,arm)])
            check=pair_checks(pair[0],pair[1],8)
            if not check['paired'] or not check['complete']:raise ValueError('Integration pairing/counts failed')
        if any(s!=identity for s in sources) or any(g!=gpu for g in gpus):raise ValueError('Integration source/GPU mismatch')
        decision=dict(approved=sum(estimates)<=7200,identity=identity,estimated_total_s=sum(estimates),budget_s=7200,
            rule='Two seeds plus one native repeat per CT; 1.5(profiled fixed startup + 500 mean complete loop steps + two extra validations); technical/cost checks only')
    shutil.copyfile(args.archive,args.output/'executed-source.tar.gz')
    shutil.copyfile(__file__,args.output/'executed-controller.py')
    if decision:
        write_new(args.output/'continuation.json',decision)
        if not decision['approved']:raise SystemExit('Main training deferred by measured-cost gate')
    if args.phase=='qualification':jobs=[(d,'native',20261203,0) for d in paths]
    elif args.phase=='integration':jobs=[(d,a,20261203,8) for d in paths for a in ('native','cached')]
    else:jobs=[(d,a,s,500) for s in (20261203,20261204) for d in paths for a in (('native','cached') if s==20261203 else ('cached','native'))]+[(d,'native',20261203,500) for d in paths]
    rows[:]=[dict(dataset=d,arm=a,seed=s,steps=n,replicate=args.phase=='main' and i>=8,status='unstarted') for i,(d,a,s,n) in enumerate(jobs)]
    write_new(args.output/'controller.json',dict(phase=args.phase,source_snapshot=revision,source_archive_sha256=args.archive_sha,
        prepared_sha256=hashlib.sha256(args.prepared.read_bytes()).hexdigest(),identity=identity,gpu_identity=gpu,planned=rows,started_unix=time.time()))
    started=time.monotonic()
    deferred_pairs=set()
    for index,(dataset,arm,seed,steps) in enumerate(jobs):
        repeat=decision is not None and index>=8
        name=dataset if steps==0 else f'{dataset}-{arm}-{seed}'+('-repeat' if repeat else '');folder=args.output/name
        cmd=[sys.executable,'-m','experiments.exp45_native_contrast_cache','--dataset',dataset,'--arm',arm,'--steps',str(steps),'--seed',str(seed),'--output',str(folder)]
        for key,value in paths[dataset].items():cmd.extend([key,value])
        if steps:cmd.extend(['--qualification',str(qualified[dataset])])
        if decision:cmd.extend(['--continuation',str(args.output/'continuation.json')])
        remaining=7200-(time.monotonic()-started)
        pair_id=(dataset,seed)
        if decision and index%2==0 and not repeat and sum(per_job[(dataset,a)] for a in ('native','cached'))>remaining:deferred_pairs.add(pair_id)
        if remaining<=0 or pair_id in deferred_pairs or (repeat and per_job[(dataset,arm)]>remaining):
            rows[index].update(status='deferred',reason='Compute deadline or pair-cost reserve reached');write_new(args.output/f'attempt-{index:02d}.json',rows[index]);continue
        try:
            with (args.output/(name+'.log')).open('x') as log:
                result_path=folder/('qualification.json' if steps==0 else 'summary.json')
                resources=run_profiled(cmd,args.output/(name+'-resources.json'),gpu_required=True,stdout=log,
                    env=dict(os.environ,PYTHONPATH=str(root),CUDA_VISIBLE_DEVICES='0',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',WANDB_MODE='disabled',WANDB_DISABLED='true'),
                    result_path=result_path,protocol_sha256=hashlib.sha256((root/'docs/plans/2026-12-03-native-contrast-cache.md').read_bytes()).hexdigest(),timeout_s=min(1800,remaining))
            if resources['status']!='ok' or resources['returncode']!=0 or not result_path.exists():raise ValueError('Worker or telemetry invalid')
            if resources['gpu_identity']!=gpu:raise ValueError('Physical GPU changed')
            rows[index].update(status='complete',resources=resources)
        except Exception as exc:  # aqg: top-level boundary - every planned job retained on worker failure
            rows[index].update(status='failed',error=type(exc).__name__+': '+str(exc))
        write_new(args.output/f'attempt-{index:02d}.json',rows[index]);print('ATTEMPT',name,rows[index]['status'],flush=True)
    paired=[]
    if args.phase in ('integration','main'):
        for seed in ((20261203,) if args.phase=='integration' else (20261203,20261204)):
            for dataset in paths:
                try:
                    folders=[args.output/f'{dataset}-{arm}-{seed}' for arm in ('native','cached')]
                    summaries=[json.loads((f/'summary.json').read_text()) for f in folders]
                    check=pair_checks(*summaries,8 if args.phase=='integration' else 500)
                    for folder,summary in zip(folders,summaries):
                        if hashlib.sha256((folder/'checkpoint.pt').read_bytes()).hexdigest()!=summary['checkpoint_sha256']:raise ValueError('Checkpoint digest mismatch')
                    check['parameter_disagreement']=compare_checkpoints(*(f/'checkpoint.pt' for f in folders))
                    paired.append(dict(dataset=dataset,seed=seed,**check))
                except Exception as exc:  # aqg: top-level boundary - failed pairs remain explicit in results
                    paired.append(dict(dataset=dataset,seed=seed,paired=False,complete=False,demonstrated=False,error=type(exc).__name__+': '+str(exc)))
        repeat_controls=[]
        if args.phase=='main':
            for dataset in paths:
                try:
                    base=args.output/f'{dataset}-native-20261203';repeat=args.output/f'{dataset}-native-20261203-repeat'
                    a=json.loads((base/'summary.json').read_text());b=json.loads((repeat/'summary.json').read_text())
                    for folder,summary in ((base,a),(repeat,b)):
                        if hashlib.sha256((folder/'checkpoint.pt').read_bytes()).hexdigest()!=summary['checkpoint_sha256']:raise ValueError('Native-repeat checkpoint digest mismatch')
                    result=pair_checks(a,b,500);result['parameter_disagreement']=compare_checkpoints(base/'checkpoint.pt',repeat/'checkpoint.pt')
                    repeat_controls.append(dict(dataset=dataset,**result))
                except Exception as exc:  # aqg: top-level boundary - native repeat failure is not hidden
                    repeat_controls.append(dict(dataset=dataset,paired=False,complete=False,quality_within_declared_limits=False,error=str(exc)))
        stable=all(p['paired'] and p['complete'] and p['quality_within_declared_limits'] for p in repeat_controls)
        write_new(args.output/'paired-results.json',dict(pairs=paired,native_repeat_controls=repeat_controls,improvement_demonstrated=all(p['demonstrated'] for p in paired) and stable))
    return dict(pairs=paired,wall_s=time.monotonic()-started)


def main(args):
    args.output.mkdir(parents=True,exist_ok=False)
    seeds=(20261203,20261204) if args.phase=='main' else (20261203,)
    rows=[dict(dataset=d,arm=a,seed=s,status='unstarted') for s in seeds for d in ('deepfluoro','femur') for a in (('native',) if args.phase=='qualification' else ('native','cached'))]
    if args.phase=='main':rows.extend(dict(dataset=d,arm='native',seed=20261203,replicate=True,status='unstarted') for d in ('deepfluoro','femur'))
    write_new(args.output/'planned.json',rows)
    result={};error=None
    try:result=execute(args,rows)
    except (Exception,KeyboardInterrupt) as exc:  # aqg: top-level boundary - preserve gate rejection and all remaining work
        error=type(exc).__name__+': '+str(exc);write_new(args.output/'gate-failure.json',dict(error=error))
        for row in rows:
            if row['status']=='unstarted':row.update(status='deferred',reason='Phase gate or controller failed')
    finally:
        write_new(args.output/'terminal.json',dict(status='complete' if not error and all(r['status']=='complete' for r in rows) else 'incomplete',attempts=rows,error=error,**result))
    if error:raise SystemExit(error)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--phase',choices=['qualification','integration','main'],required=True)
    for name in ('archive','prepared','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--archive-sha',required=True);p.add_argument('--snapshot',required=True)
    p.add_argument('--qualification-root',type=Path);p.add_argument('--integration-root',type=Path)
    main(p.parse_args())
