"""Same-pose native FP32/loss64/full64 diagnostic, never a learning claim."""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from experiments.learning_protocol import write_new,json_safe
from experiments.native_precision import ARMS,arm_types,objective,load_cases,roster,validate_rows
from experiments.derivative_resolution import sample_derivatives,assess
from experiments.fourier_frequency import configure_threads
from experiments.native_cache_protocol import execution_identity,verify_archive
from experiments.native_reproducibility import capture_warnings,assert_runtime
from experiments.derivative_resolution_execution import archive_matches_identity,journal_rows

PLAN='docs/plans/2026-12-04-native-precision.md'
PANEL='docs/plans/2026-12-04-native-precision.json'


def worker(args):
    import torch
    from diffdrr.data import read,transform_hu_to_density
    from diffdrr.pose import RigidTransform
    from experiments.learning_protocol import use_upstream,verify_upstream_modules,make_training_drr
    from experiments.fourier_frequency_inputs import input_receipt,upstream_receipt
    from experiments.exp36_xvr_learning import PROFILES
    from src.fvr.xvr_learning import render_xvr_spatial,_se3_exp_single
    from uuid import UUID
    root=Path(__file__).resolve().parents[1];args.output.mkdir(parents=True,exist_ok=False)
    cases=[r for r in load_cases(root/PANEL) if r['dataset']==args.dataset];planned=roster(cases);rows=[];metadata={};started=time.monotonic()
    write_new(args.output/'planned.json',planned)
    with capture_warnings() as warnings,(args.output/'trials.jsonl').open('x') as journal:
        def record(identity,evaluate):
            try:row=dict(identity,status='complete',**evaluate())
            except Exception as exc:  # aqg: top-level boundary - every arm has terminal evidence
                row=dict(identity,status='failed',error=type(exc).__name__+': '+str(exc))
            row=json_safe(row);rows.append(row);journal.write(json.dumps(row,allow_nan=False)+'\n');journal.flush()
        try:
            configure_threads();identity=execution_identity(root,'fourier-resolution');upstream=use_upstream(args.upstream)
            from xvr.register.losses import GradientMultiscaleNormalizedCrossCorrelation2d
            from xvr.utils import XrayTransforms
            verify_upstream_modules(upstream);device=torch.device('cuda')
            metadata.update(identity=identity,source_archive_sha256=args.archive_sha,input_identity=input_receipt(args.data_root,args.dataset),upstream_identity=upstream_receipt(upstream),cuda_uuid='GPU-'+str(UUID(str(torch.cuda.get_device_properties(0).uuid).removeprefix('GPU-'))),protocol_sha256=hashlib.sha256((root/PLAN).read_bytes()).hexdigest(),panel_sha256=hashlib.sha256((root/PANEL).read_bytes()).hexdigest())
            for name,module in tuple(sys.modules.items()):
                path=getattr(module,'__file__',None)
                if path and (name.startswith('experiments.') or name.startswith('src.fvr')):
                    p=Path(path).resolve()
                    if not p.is_relative_to(root) or hashlib.sha256(p.read_bytes()).hexdigest()!=identity['files'].get(p.relative_to(root).as_posix()):raise ValueError('Imported source differs')
            subject=read(str(args.data_root/args.dataset/'subject01/volume.nii.gz'),orientation='AP');profile=PROFILES[args.dataset]
            drr32=make_training_drr(subject,profile).to(device);drr64=copy.deepcopy(drr32).to(dtype=torch.float64)
            metric32=GradientMultiscaleNormalizedCrossCorrelation2d().to(device);metric64=copy.deepcopy(metric32).to(dtype=torch.float64);transforms=XrayTransforms(profile['height'])
            hu=subject.volume.data.squeeze(0).to(device);densities={c:transform_hu_to_density(hu,c) for c in {r['contrast'] for r in cases}}
            for case in cases:
                with torch.no_grad():target,_,keep=render_xvr_spatial(drr32,densities[case['contrast']],None,RigidTransform(torch.tensor(case['truth_matrix'],device=device)),n_samples=500)
                digest=hashlib.sha256(target.cpu().contiguous().numpy().tobytes()).hexdigest()
                for arm in ARMS:
                    def evaluate(arm=arm):
                        assert_runtime(identity['reproducibility'])
                        if digest!=case['target_sha256'] or not bool(keep.all()):raise ValueError('Original FP32 target not reproduced')
                        rd,ld=arm_types(arm);drr=drr64 if rd==torch.float64 else drr32;density=densities[case['contrast']].to(rd);base=torch.tensor(case['base_matrix'],device=device,dtype=rd);metric=metric64 if ld==torch.float64 else metric32;receipts=[]
                        def function(theta):
                            matrix=_se3_exp_single(theta)@base
                            pred=render_xvr_spatial(drr,density,None,RigidTransform(matrix),n_samples=500)[0]
                            loss=objective(metric,transforms,pred,target,case['sigma'],arm)
                            receipt=dict(theta=str(theta.dtype),pose=str(matrix.dtype),prediction=str(pred.dtype),objective=str(loss.dtype))
                            if receipt!=dict(theta=str(rd),pose=str(rd),prediction=str(rd),objective=str(ld)):raise ValueError('Precision pipeline silently cast')
                            receipts.append(receipt);return loss
                        start=time.perf_counter();raw=sample_derivatives(function,device=device,dtype=rd);torch.cuda.synchronize()
                        assert_runtime(identity['reproducibility'])
                        return dict(derivatives=raw,assessment=assess(raw),dtype_receipt=receipts[0],dtype_calls=len(receipts),target_sha256=digest,arm_wall_s=time.perf_counter()-start)
                    record(dict(case_id=case['id'],arm=arm),evaluate)
            metadata['runtime_end']=assert_runtime(identity['reproducibility'])
        except Exception as exc:  # aqg: top-level boundary - setup failure retains all missing identities
            metadata['setup_error']=type(exc).__name__+': '+str(exc)
        finally:
            done={(r['case_id'],r['arm']) for r in rows}
            for r in planned:
                if (r['case_id'],r['arm']) not in done:record(r,lambda:(_ for _ in ()).throw(RuntimeError(metadata.get('setup_error','Incomplete worker'))))
            complete=len(rows)==12 and all(r['status']=='complete' for r in rows)
            if complete:validate_rows(rows,cases)
            write_new(args.output/'result.json',dict(schema='DFVR-NATIVE-PRECISION-1',status='complete' if complete else 'incomplete',dataset=args.dataset,**metadata,rows=rows,warnings=dict(warnings),wall_s=time.monotonic()-started,trained_updates=0))
    if not complete:raise SystemExit('Precision worker incomplete')


def controller(args,*,worker_module='experiments.exp48_native_precision',plan_path=PLAN,schema='DFVR-NATIVE-PRECISION-1',arms=ARMS,row_validator=validate_rows,extra_validator=None,budget_path=None):
    from experiments.learning_protocol import use_upstream
    from experiments.fourier_frequency_inputs import input_receipt,upstream_receipt
    from experiments.validation_protocol import prepared_commands
    from experiments.process_resources import NvmlMemory,run_profiled
    root=Path(__file__).resolve().parents[1];args.output.mkdir(parents=True,exist_ok=False);started=time.monotonic();attempts=[]
    configure_threads();verify_archive(root,args.archive,args.archive_sha);identity=execution_identity(root,'fourier-resolution');archive_matches_identity(args.archive,identity)
    if identity['snapshot']!=args.snapshot or subprocess.check_output(['git','-C',str(root),'status','--porcelain']).strip() or os.environ.get('CUDA_VISIBLE_DEVICES')!='0':raise ValueError('Clean declared device0 source required')
    monitor=NvmlMemory(device_index=0);gpu=monitor.identity;capacity=monitor.nvml.nvmlDeviceGetMemoryInfo(monitor.handle).total;monitor.close()
    if 'T4' not in gpu['name'] or gpu['nvml_visible_devices'] not in (1,2):raise ValueError('Declared precision diagnostic requires physical T4 GPU0')
    protocol=hashlib.sha256((root/plan_path).read_bytes()).hexdigest();panel=hashlib.sha256((root/PANEL).read_bytes()).hexdigest();cases=load_cases(root/PANEL)
    prepared_raw=args.prepared.read_bytes();paths=prepared_commands([json.loads(l) for l in prepared_raw.splitlines()])
    budgets=json.loads((root/budget_path).read_bytes())['budgets'] if budget_path else None
    write_new(args.output/'controller.json',dict(identity=identity,gpu_identity=gpu,source_archive_sha256=args.archive_sha,gpu_capacity_bytes=capacity,budgets=budgets,protocol_sha256=protocol,panel_sha256=panel,prepared_sha256=hashlib.sha256(prepared_raw).hexdigest(),cases=cases,trained_updates=0))
    for ds in ('deepfluoro','femur'):
        attempt=dict(dataset=ds,status='failed');folder=args.output/ds
        try:
            _,params=paths[ds]
            inputs=input_receipt(params['--data-root'],ds);upstream=upstream_receipt(use_upstream(Path(params['--upstream'])))
            remaining=3300-(time.monotonic()-started)-60
            if remaining<=0:raise TimeoutError('Precision diagnostic reserve reached')
            if budgets:
                estimate=budgets[ds]['estimated_worker_s']
                if ds=='femur' and attempts and attempts[0].get('resources'):estimate=max(estimate,1.5*attempts[0]['resources']['worker_wall_s'])
                if estimate>min(1080.,remaining,1800.) or budgets[ds]['estimated_peak_bytes']>.7*capacity:raise RuntimeError('Frozen empirical cost/headroom reserve does not fit')
                attempt['feasibility']=dict(estimated_worker_s=estimate,remaining_s=remaining,estimated_peak_bytes=budgets[ds]['estimated_peak_bytes'],capacity_bytes=capacity)
            command=[sys.executable,'-u','-m',worker_module,'--worker','--dataset',ds,'--data-root',params['--data-root'],'--upstream',params['--upstream'],'--output',str(folder),'--archive-sha',args.archive_sha]
            with (args.output/(ds+'.log')).open('x') as log:
                resources=run_profiled(command,args.output/(ds+'-resources.json'),gpu_required=True,gpu_index=0,stdout=log,env=dict(os.environ,PYTHONPATH=str(root)),result_path=folder/'result.json',protocol_sha256=protocol,timeout_s=min(1800,remaining))
            raw=(folder/'result.json').read_bytes();value=json.loads(raw)
            expected=dict(schema=schema,status='complete',dataset=ds,identity=identity,source_archive_sha256=args.archive_sha,runtime_end=identity['reproducibility'],input_identity=inputs,upstream_identity=upstream,cuda_uuid=gpu['uuid'],protocol_sha256=protocol,panel_sha256=panel,trained_updates=0)
            if any(value.get(k)!=v for k,v in expected.items()) or resources['status']!='ok' or resources['returncode']!=0 or resources['gpu_identity']!=gpu or resources['protocol_sha256']!=protocol or resources['result_sha256']!=hashlib.sha256(raw).hexdigest():raise ValueError('Precision worker/resource binding differs')
            row_validator(value['rows'],[r for r in cases if r['dataset']==ds])
            if extra_validator is not None:extra_validator(value)
            if value['rows']!=journal_rows(folder,strict=True):raise ValueError('Raw journal differs')
            attempt.update(status='complete',resources=resources)
        except Exception as exc:  # aqg: top-level boundary - both independent CT attempts are retained
            attempt['error']=type(exc).__name__+': '+str(exc)
        attempts.append(attempt);write_new(args.output/(ds+'-attempt.json'),attempt)
    terminals=[]
    for case in cases:
        rows=journal_rows(args.output/case['dataset'])
        for arm in arms:
            found=[r for r in rows if r.get('case_id')==case['id'] and r.get('arm')==arm]
            accepted=next(a['status']=='complete' for a in attempts if a['dataset']==case['dataset'])
            terminals.append(dict(found[0],worker_accepted=accepted) if len(found)==1 else dict(case_id=case['id'],arm=arm,status='not_returned' if not found else 'invalid_evidence',worker_accepted=False))
    complete=all(a['status']=='complete' for a in attempts) and time.monotonic()-started<3300
    write_new(args.output/'terminal.json',dict(status='complete' if complete else 'incomplete',source_archive_sha256=args.archive_sha,attempts=attempts,terminal_rows=terminals,wall_s=time.monotonic()-started,trained_updates=0))
    if not complete:raise SystemExit('Precision controller incomplete')


def guarded_controller(args,**spec):
    from experiments.localization_evidence import recover
    root=Path(__file__).resolve().parents[1];cases=load_cases(root/PANEL);arms=spec.get('arms',ARMS)
    try:controller(args,**spec)
    except (Exception,SystemExit,KeyboardInterrupt) as exc:  # aqg: top-level boundary - trusted frozen roster survives startup/interrupt
        args.output.mkdir(parents=True,exist_ok=True)
        rows=recover(cases,args.output,arms)
        if not (args.output/'terminal.json').exists():write_new(args.output/'terminal.json',dict(status='incomplete',error=type(exc).__name__+': '+str(exc),terminal_rows=rows,source_archive_sha256=getattr(args,'archive_sha',None),trained_updates=0))
        write_new(args.output/'controller-recovery.json',rows)
        raise SystemExit('Controller incomplete; trusted terminal roster retained') from exc


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--worker',action='store_true');p.add_argument('--dataset',choices=('deepfluoro','femur'))
    for key in ('data-root','upstream','archive','prepared'):p.add_argument('--'+key,type=Path)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--archive-sha');p.add_argument('--snapshot')
    args=p.parse_args();worker(args) if args.worker else guarded_controller(args)
