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

from experiments.learning_protocol import (write_new, use_upstream, FOUNDATION_SHA256,
    WARP_SHA256, CATALOG_LF_SHA256)
from experiments.process_resources import run_profiled, NvmlMemory
from experiments.native_cache_protocol import (execution_identity, verify_archive, estimate_job,
    pair_checks, compare_checkpoints)
from experiments.native_reproducibility import (compare_reproducibility, validate_record,
    controlled_qualification, study_mode, evaluation_issues)

DATASETS=('deepfluoro','femur')
BUDGET_S=7200
FINALIZATION_RESERVE_S=180
WORKER_CAP_S=1800


def job_roster(phase):
    if phase not in ('qualification','integration','main','bounded-main'):raise ValueError('Unknown phase')
    seeds=(20261203,20261204) if phase=='main' else (20261203,)
    rows=[dict(dataset=d,arm=a,seed=s,steps=0 if phase=='qualification' else 8 if phase=='integration' else 500,replicate=False,status='unstarted')
        for s in seeds for d in DATASETS for a in (('native',) if phase=='qualification' else ('native','cached') if s==20261203 else ('cached','native'))]
    if phase in ('main','bounded-main'):rows.extend(dict(dataset=d,arm='native',seed=20261203,steps=500,replicate=True,status='unstarted') for d in DATASETS)
    return rows


def job_name(row):
    return row['dataset'] if row['steps']==0 else f"{row['dataset']}-{row['arm']}-{row['seed']}"+('-repeat' if row['replicate'] else '')


def cost_decision(per_job,remaining,phase="main"):
    values=list(per_job.values())
    if len(values)!=4 or not all(isinstance(v,(int,float)) and 0<v<=WORKER_CAP_S for v in values):
        return dict(approved=False,estimated_total_s=None,reason='Every extrapolated job must fit the worker cap')
    if phase not in ('main','bounded-main'):raise ValueError('Unknown cost roster')
    total=sum(((3 if arm=='native' else 2) if phase=='main' else (2 if arm=='native' else 1))*v for (dataset,arm),v in per_job.items())
    return dict(approved=total+FINALIZATION_RESERVE_S<=remaining,estimated_total_s=total,
        budget_s=BUDGET_S,finalization_reserve_s=FINALIZATION_RESERVE_S,worker_cap_s=WORKER_CAP_S)


def check_deadline(deadline):
    if time.monotonic()>=deadline:raise TimeoutError('Whole-phase deadline reached; no positive verdict')


def accepted_record(root,row,identity,gpu,protocol_hash,input_identity):
    name=job_name(row);folder=root/name;path=folder/('qualification.json' if row['steps']==0 else 'summary.json')
    raw=path.read_bytes();value=json.loads(raw);resources=json.loads((root/(name+'-resources.json')).read_text())
    expected={k:row[k] for k in ('dataset','arm','seed','steps')}
    expected.update(phase='qualification' if row['steps']==0 else 'integration' if row['steps']==8 else 'main',identity=identity,input_identity=input_identity,runtime_end=identity['reproducibility'])
    validate_record(value,resources,expected,raw,protocol_hash,gpu)
    if row['steps'] and evaluation_issues(value):raise ValueError('Incomplete evaluation record')
    return value,resources


def prior_phase(root,phase,identity,gpu,protocol_hash,prepared_sha,inputs):
    controller=json.loads((root/'controller.json').read_text());terminal=json.loads((root/'terminal.json').read_text())
    expected=dict(phase=phase,identity=identity,gpu_identity=gpu,protocol_sha256=protocol_hash,prepared_sha256=prepared_sha,planned=job_roster(phase))
    if any(controller.get(k)!=v for k,v in expected.items()):raise ValueError('Prior controller source/protocol/roster mismatch')
    rows=terminal.get('attempts',[])
    if terminal.get('status')!='complete' or len(rows)!=len(expected['planned']):raise ValueError('Prior phase incomplete')
    records={}
    for plan,row in zip(expected['planned'],rows):
        if any(row.get(k)!=v for k,v in plan.items() if k!='status') or row.get('status')!='complete':raise ValueError('Prior attempt rejected')
        value,resources=accepted_record(root,row,identity,gpu,protocol_hash,inputs[row['dataset']])
        if row.get('resources')!=resources:raise ValueError('Prior attempt telemetry changed')
        records[job_name(row)]=(value,resources)
    return records


def phase_verdict(phase,pairs,repeats,controlled,attempts_complete=True):
    if phase not in ('main','bounded-main'):return dict(observed_native_repeatability=None,observed_native_cache_parity=None,improvement_demonstrated=None)
    expected=4 if phase=='main' else 2
    stable=len(repeats)==2 and all(r.get('paired') and r.get('complete') and r.get('quality_within_declared_limits') for r in repeats)
    exact_repeats=attempts_complete and len(repeats)==2 and all(r.get('reproducibility',{}).get('matched',False) for r in repeats)
    exact_pairs=attempts_complete and len(pairs)==expected and all(r.get('reproducibility',{}).get('matched',False) for r in pairs)
    demonstrated=attempts_complete and len(pairs)==expected and all(p.get('demonstrated',False) for p in pairs) and stable and (not controlled or (exact_repeats and exact_pairs))
    result=dict(observed_native_repeatability=exact_repeats,observed_native_cache_parity=exact_pairs,improvement_demonstrated=demonstrated if phase=='main' else None)
    if phase=='bounded-main':result['bounded_improvement_observed']=demonstrated
    return result


def execute(args,rows,deadline):
    study_mode(args.study)
    root=Path(__file__).resolve().parents[1];os.chdir(root)
    revision=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    if revision!=args.snapshot or subprocess.check_output(['git','status','--porcelain']).strip():raise ValueError('Execution source differs from clean declared snapshot')
    verify_archive(root,args.archive,args.archive_sha)
    identity=execution_identity(root,args.study)
    study_plan=root/('docs/plans/2026-12-04-native-reproducibility-bounded.md' if args.study=='native-reproducibility' else 'docs/plans/2026-12-03-native-contrast-cache.md')
    protocol_hash=hashlib.sha256(study_plan.read_bytes()).hexdigest()
    prepared_sha=hashlib.sha256(args.prepared.read_bytes()).hexdigest()
    memory=NvmlMemory();gpu=memory.identity;memory.close()
    if 'T4' not in gpu['name']:raise ValueError('Study requires a physical T4')
    prepared=[json.loads(line) for line in args.prepared.read_text().splitlines()]
    if len(prepared)!=2 or {r['stage'] for r in prepared}!=set(DATASETS) or any(r['status']!='complete' for r in prepared):raise ValueError('Incomplete prepared input roster')
    paths={}
    for row in prepared:
        cmd=row['result']['command'];paths[row['stage']]={key:cmd[cmd.index(key)+1] for key in ('--data-root','--upstream','--foundation','--warp')}
    inputs={}
    for dataset in DATASETS:
        upstream=use_upstream(Path(paths[dataset]['--upstream']))
        inputs[dataset]=dict(dataset=dataset,subject='subject01',catalog_sha256=CATALOG_LF_SHA256,foundation_sha256=FOUNDATION_SHA256,warp_sha256=WARP_SHA256[dataset],upstream_commit=upstream['commit'],upstream_source_sha256=upstream['source_sha256'])
    qualified={};decision=None;per_job={}
    if args.phase!='qualification':
        if args.qualification_root is None:raise ValueError('Missing qualification root')
        records=prior_phase(args.qualification_root,'qualification',identity,gpu,protocol_hash,prepared_sha,inputs)
        for dataset in DATASETS:
            q,_=records[dataset]
            if not q['passed'] or q['preprocessing_speedup']<=1.2 or q['break_even_updates'] is None or q['break_even_updates']>=500:raise ValueError('Qualification, speed or break-even gate failed')
            if args.study=='native-reproducibility' and not controlled_qualification(q):raise ValueError('Controlled-mode exact qualification failed')
            qualified[dataset]=args.qualification_root/dataset/'qualification.json'
    if args.phase in ('main','bounded-main'):
        if args.integration_root is None:raise ValueError('Missing integration root')
        records=prior_phase(args.integration_root,'integration',identity,gpu,protocol_hash,prepared_sha,inputs)
        for dataset in DATASETS:
            pair=[]
            for arm in ('native','cached'):
                value,resources=records[f'{dataset}-{arm}-20261203'];pair.append(value)
                per_job[(dataset,arm)]=estimate_job(value,resources)
            check=pair_checks(*pair,8)
            if not check['paired'] or not check['complete']:raise ValueError('Integration pairing/counts failed')
            if args.study=='native-reproducibility' and not compare_reproducibility(*pair)['matched']:raise ValueError('Controlled integration lost exact model/input/evaluation agreement')
        decision=cost_decision(per_job,deadline-time.monotonic(),args.phase);decision['identity']=identity
        write_new(args.output/'continuation.json',decision)
        if not decision['approved']:raise ValueError('Main training deferred by measured-cost gate')
    check_deadline(deadline)
    shutil.copyfile(args.archive,args.output/'executed-source.tar.gz');shutil.copyfile(__file__,args.output/'executed-controller.py')
    write_new(args.output/'controller.json',dict(phase=args.phase,study=args.study,source_snapshot=revision,source_archive_sha256=args.archive_sha,
        prepared_sha256=prepared_sha,protocol_sha256=protocol_hash,identity=identity,gpu_identity=gpu,planned=rows,started_unix=time.time(),budget_s=BUDGET_S,finalization_reserve_s=FINALIZATION_RESERVE_S))
    deferred_pairs=set()
    for index,row in enumerate(rows):
        dataset=row['dataset'];arm=row['arm'];seed=row['seed'];steps=row['steps'];repeat=row['replicate']
        name=job_name(row);folder=args.output/name
        cmd=[sys.executable,'-m','experiments.exp45_native_contrast_cache','--study',args.study,'--dataset',dataset,'--arm',arm,'--steps',str(steps),'--seed',str(seed),'--output',str(folder)]
        for key,value in paths[dataset].items():cmd.extend([key,value])
        if steps:cmd.extend(['--qualification',str(qualified[dataset])])
        if decision:cmd.extend(['--continuation',str(args.output/'continuation.json')])
        remaining=deadline-time.monotonic()-FINALIZATION_RESERVE_S;pair_id=(dataset,seed)
        if decision and index%2==0 and not repeat and sum(per_job[(dataset,a)] for a in ('native','cached'))>remaining:deferred_pairs.add(pair_id)
        if remaining<=0 or pair_id in deferred_pairs or (repeat and per_job[(dataset,arm)]>remaining):
            row.update(status='deferred',reason='Compute deadline or pair-cost reserve reached');write_new(args.output/f'attempt-{index:02d}.json',row);continue
        row['status']='running'
        try:
            with (args.output/(name+'.log')).open('x') as log:
                result_path=folder/('qualification.json' if steps==0 else 'summary.json')
                resources=run_profiled(cmd,args.output/(name+'-resources.json'),gpu_required=True,stdout=log,
                    env=dict(os.environ,PYTHONPATH=str(root),CUDA_VISIBLE_DEVICES='0',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',WANDB_MODE='disabled',WANDB_DISABLED='true'),
                    result_path=result_path,protocol_sha256=protocol_hash,timeout_s=min(WORKER_CAP_S,remaining))
            accepted_record(args.output,row,identity,gpu,protocol_hash,inputs[dataset]);check_deadline(deadline)
            row.update(status='complete',resources=resources)
        except Exception as exc:  # aqg: top-level boundary - every failed worker retained
            row.update(status='failed',error=type(exc).__name__+': '+str(exc))
        write_new(args.output/f'attempt-{index:02d}.json',row);print('ATTEMPT',name,row['status'],flush=True)
    paired=[];repeats=[]
    def compare_rows(left,right):
        check_deadline(deadline)
        if left['status']!='complete' or right['status']!='complete':raise ValueError('Rejected worker attempt cannot contribute to verdict')
        values=[];folders=[]
        for row in (left,right):
            value,resources=accepted_record(args.output,row,identity,gpu,protocol_hash,inputs[row['dataset']])
            if row['resources']!=resources:raise ValueError('Attempt telemetry changed')
            folder=args.output/job_name(row)
            if hashlib.sha256((folder/'checkpoint.pt').read_bytes()).hexdigest()!=value['checkpoint_sha256']:raise ValueError('Checkpoint digest mismatch')
            values.append(value);folders.append(folder)
        result=pair_checks(*values,left['steps']);result['reproducibility']=compare_reproducibility(*values)
        result['parameter_disagreement']=compare_checkpoints(*(f/'checkpoint.pt' for f in folders));check_deadline(deadline)
        return result
    if args.phase in ('integration','main','bounded-main'):
        lookup={(r['dataset'],r['arm'],r['seed'],r['replicate']):r for r in rows}
        roster=[(d,s,False) for s in ((20261203,) if args.phase in ('integration','bounded-main') else (20261203,20261204)) for d in DATASETS]
        if args.phase in ('main','bounded-main'):roster.extend((d,20261203,True) for d in DATASETS)
        for dataset,seed,repeat in roster:
            try:
                left=lookup[(dataset,'native',seed,False)];right=lookup[(dataset,'native' if repeat else 'cached',seed,repeat)]
                check=compare_rows(left,right)
            except Exception as exc:  # aqg: top-level boundary - rejected comparison remains explicit
                check=dict(paired=False,complete=False,demonstrated=False,error=type(exc).__name__+': '+str(exc))
            (repeats if repeat else paired).append(dict(dataset=dataset,seed=seed,**check))
        check_deadline(deadline)
        verdict=phase_verdict(args.phase,paired,repeats,args.study=='native-reproducibility',all(r['status']=='complete' for r in rows))
        write_new(args.output/'paired-results.json',dict(phase=args.phase,pairs=paired,native_repeat_controls=repeats,**verdict))
    return dict(pairs=paired)


def main(args):
    started=time.monotonic();deadline=started+BUDGET_S
    args.output.mkdir(parents=True,exist_ok=False);rows=job_roster(args.phase)
    write_new(args.output/'planned.json',rows);result={};error=None
    try:result=execute(args,rows,deadline)
    except (Exception,KeyboardInterrupt) as exc:  # aqg: top-level boundary - preserve gate rejection and remaining work
        error=type(exc).__name__+': '+str(exc);write_new(args.output/'gate-failure.json',dict(error=error))
        for row in rows:
            if row['status'] in ('unstarted','running'):row.update(status='deferred',reason='Phase gate or controller failed: '+error)
    finally:
        elapsed=time.monotonic()-started
        write_new(args.output/'terminal.json',dict(status='complete' if not error and elapsed<BUDGET_S and all(r['status']=='complete' for r in rows) else 'incomplete',attempts=rows,error=error,wall_s=elapsed,budget_s=BUDGET_S,deadline_exceeded=elapsed>=BUDGET_S,**result))
    if error:raise SystemExit(error)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--study',choices=['contrast-cache','native-reproducibility'],required=True)
    p.add_argument('--phase',choices=['qualification','integration','main','bounded-main'],required=True)
    for name in ('archive','prepared','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--archive-sha',required=True);p.add_argument('--snapshot',required=True)
    p.add_argument('--qualification-root',type=Path);p.add_argument('--integration-root',type=Path)
    main(p.parse_args())
