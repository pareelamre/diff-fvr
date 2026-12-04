"""Profile and independently validate the complete two-CT frequency diagnostic."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from experiments.learning_protocol import write_new,use_upstream
from experiments.native_cache_protocol import verify_archive,execution_identity
from experiments.validation_protocol import prepared_commands
from experiments.process_resources import run_profiled,NvmlMemory
from experiments.fourier_frequency import roster,summarize_band,evidence,reconcile,SIGMAS
from experiments.fourier_frequency_inputs import input_receipt,upstream_receipt


def journal_rows(folder):
    p=folder/'trials.jsonl'
    if not p.exists():return []
    rows=[]
    for line in p.read_bytes().splitlines():
        try:rows.append(json.loads(line))
        except (ValueError,TypeError):continue  # a killed process can leave its last line partial
    return rows


def validate_worker(raw,resources,dataset,identity,gpu,protocol,inputs,upstream):
    value=json.loads(raw)
    if resources.get('status')!='ok' or resources.get('returncode')!=0 or resources.get('gpu_identity')!=gpu or resources.get('protocol_sha256')!=protocol or resources.get('result_sha256')!=hashlib.sha256(raw).hexdigest():raise ValueError('Invalid worker/resource binding')
    expected=dict(schema='DFVR-FOURIER-FREQUENCY-1',status='complete',dataset=dataset,identity=identity,runtime_end=identity['reproducibility'],protocol_sha256=protocol,input_identity=inputs,upstream_identity=upstream,cuda_uuid=gpu['uuid'])
    if any(value.get(k)!=v for k,v in expected.items()):raise ValueError('Worker source/runtime/input/GPU receipt differs')
    rows=value.get('rows',[])
    computed=[summarize_band(rows,s) for s in SIGMAS]
    if not all(s['complete_roster'] for s in computed) or any(r.get('status')!='complete' for r in rows) or computed!=value.get('summaries'):raise ValueError('Invalid diagnostic roster or summaries')
    refs={(r['sigma'],r['range_index'],r['contrast']):r['alignment']['grad_spatial'] for r in rows if r['renderer']=='spatial500'}
    for row in rows:
        derived=evidence(row,refs[(row['sigma'],row['range_index'],row['contrast'])])
        if derived.get('evidence_error') or any(row.get(k)!=v for k,v in derived.items()):raise ValueError('Raw gradient/FD/backend evidence missing or inconsistent')
    return value,computed


def decision(rows):
    states={str(s):{r['dataset']:next((b['reason'] for b in r.get('summaries',[]) if b['sigma']==s),'incomplete') if r['status']=='complete' else 'incomplete' for r in rows} for s in SIGMAS}
    complete=len(rows)==2 and {r['dataset'] for r in rows}=={'deepfluoro','femur'} and all(r['status']=='complete' for r in rows)
    candidates=[s for s in SIGMAS if complete and all(v=='qualified' for v in states[str(s)].values()) and len(states[str(s)])==2]
    state='incomplete' if not complete else 'qualified_for_confirmation' if candidates else 'unresolved_reference' if any('unreliable_reference' in v.values() for v in states.values()) else 'no_qualifying_frequency_improvement'
    return dict(gate_state=state,per_sigma_reasons=states,qualified_sigmas=candidates,selected_sigma=max(candidates) if candidates else None,
        confirmation_panel_status='requires_new_preoutcome_freeze' if candidates else 'not_justified',learning_improvement_demonstrated=False,trained_updates=0)


def main(args):
    args.output.mkdir(parents=True,exist_ok=False);started=time.monotonic()
    rows=[dict(dataset=d,status='unstarted') for d in ('deepfluoro','femur')];error=None
    write_new(args.output/'planned.json',rows)
    try:
        root=Path(__file__).resolve().parents[1]
        if subprocess.check_output(['git','-C',str(root),'rev-parse','HEAD'],text=True).strip()!=args.snapshot or subprocess.check_output(['git','-C',str(root),'status','--porcelain']).strip():raise ValueError('Clean declared snapshot required')
        import torch
        if torch.get_num_threads()!=2 or os.environ.get('OMP_NUM_THREADS')!='2' or os.environ.get('MKL_NUM_THREADS')!='2':raise ValueError('Controller and workers require explicit OMP/MKL threads2')
        verify_archive(root,args.archive,args.archive_sha);identity=execution_identity(root,'fourier-frequency')
        protocol=hashlib.sha256((root/'docs/plans/2026-12-04-fourier-frequency.md').read_bytes()).hexdigest()
        memory=NvmlMemory();gpu=memory.identity;memory.close()
        if 'T4' not in gpu['name']:raise ValueError('Declared diagnostic requires T4')
        prepared_raw=args.prepared.read_bytes();paths=prepared_commands([json.loads(l) for l in prepared_raw.splitlines()])
        write_new(args.output/'controller.json',dict(identity=identity,gpu_identity=gpu,protocol_sha256=protocol,prepared_sha256=hashlib.sha256(prepared_raw).hexdigest(),planned=rows))
        shutil.copyfile(args.archive,args.output/'executed-source.tar.gz')
        if hashlib.sha256((args.output/'executed-source.tar.gz').read_bytes()).hexdigest()!=args.archive_sha:raise ValueError('Retained source archive changed')
        for index,row in enumerate(rows):
            dataset=row['dataset'];folder=args.output/dataset;result=folder/'result.json';row['status']='running'
            if index==1 and rows[0]['status']=='complete':
                estimate=1.5*rows[0]['resources']['worker_wall_s'];remaining=3600-(time.monotonic()-started)
                write_new(args.output/'measured-feasibility.json',dict(second_case_estimate_s=estimate,remaining_s=remaining,first_case_gpu_peak_bytes=rows[0]['resources']['peak_process_gpu_bytes'],scope='Heuristic from the first CT; not a runtime guarantee'))
                if estimate>remaining:
                    row.update(status='deferred',reason='Measured pilot cost reserve exceeds remaining diagnostic budget');write_new(args.output/f'attempt-{index:02d}.json',row);continue
            _,params=paths[dataset]
            command=[sys.executable,'-u','-m','experiments.exp46_fourier_frequency','--dataset',dataset,'--data-root',params['--data-root'],'--upstream',params['--upstream'],'--output',str(folder)]
            try:
                inputs=input_receipt(params['--data-root'],dataset);upstream=upstream_receipt(use_upstream(Path(params['--upstream'])))
                remaining=3600-(time.monotonic()-started)
                if remaining<=0:raise TimeoutError('Diagnostic total budget reached')
                with (args.output/(dataset+'.log')).open('x') as log:
                    resources=run_profiled(command,args.output/(dataset+'-resources.json'),gpu_required=True,stdout=log,env=dict(os.environ,PYTHONPATH=str(root),OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',DFVR_REPRO_MODE='warn'),result_path=result,protocol_sha256=protocol,timeout_s=min(1800,remaining))
                raw=result.read_bytes();value,computed=validate_worker(raw,resources,dataset,identity,gpu,protocol,inputs,upstream)
                if value['rows']!=journal_rows(folder):raise ValueError('Final records differ from incremental journal')
                row.update(status='complete',resources=resources,summaries=computed)
            except Exception as exc:  # aqg: top-level boundary - independent CTs and failures retained
                row.update(status='failed',failure_code=type(exc).__name__,error=type(exc).__name__+': '+str(exc))
            write_new(args.output/f'attempt-{index:02d}.json',row);print('ATTEMPT',dataset,row['status'],flush=True)
    except (Exception,KeyboardInterrupt) as exc:  # aqg: top-level boundary - preserve startup/interruption
        error=type(exc).__name__+': '+str(exc)
        for row in rows:
            if row['status'] in ('unstarted','running'):row.update(status='deferred',reason=error)
    finally:
        terminal_probes=[]
        for row in rows:
            terminal_probes.extend(dict(r,dataset=row['dataset'],worker_accepted=row['status']=='complete') for r in reconcile(journal_rows(args.output/row['dataset']),row.get('error',row.get('reason','No returned worker record'))))
        write_new(args.output/'terminal-probes.json',terminal_probes)
        elapsed=time.monotonic()-started;complete=error is None and all(r['status']=='complete' for r in rows) and elapsed<3600
        terminal=dict(status='complete' if complete else 'incomplete',error=error,attempts=rows,wall_s=elapsed,budget_s=3600,deadline_exceeded=elapsed>=3600,terminal_probes=216)
        write_new(args.output/'terminal.json',terminal)
    final=decision(rows)
    if terminal['status']!='complete':final.update(gate_state='incomplete',qualified_sigmas=[],selected_sigma=None,confirmation_panel_status='not_justified')
    final['terminal_sha256']=hashlib.sha256((args.output/'terminal.json').read_bytes()).hexdigest();write_new(args.output/'decision.json',final)
    if terminal['status']!='complete':raise SystemExit(error or 'Incomplete diagnostic; terminal accounting retained')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('archive','prepared','output'):p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--archive-sha',required=True);p.add_argument('--snapshot',required=True)
    main(p.parse_args())
