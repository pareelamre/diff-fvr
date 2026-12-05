"""Bounded500-update follow-up; numerical training remains the audited exp50 worker."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import runpy
import sys
import time
from experiments.learning_protocol import write_new,json_safe

SCHEMA='DFVR-ALLOCATOR-TRAINING-COMPARISON-1'
ENTRY='experiments/exp51_fourier_training_comparison.py'


def runtime_receipt():
    from experiments.allocator_training_protocol import effective_allocator
    torch=sys.modules['torch'];probe=torch.empty(8*1024*1024,dtype=torch.uint8,device='cuda')
    result=effective_allocator(torch);del probe;return result


def worker(args,forwarded):
    # Check before any Torch import; runpy temporarily binds __main__ to exp50.
    from experiments.allocator_training_protocol import allocator_environment,PLAN,RECIPE,cache_inventory
    if 'torch' in sys.modules:raise RuntimeError('Allocator wrapper imported Torch prematurely')
    allocator=allocator_environment(os.environ);root=Path(__file__).resolve().parents[1]
    protocol=hashlib.sha256((root/PLAN).read_bytes()).hexdigest()
    if os.environ.get('DFVR_COMPARISON_PROTOCOL_SHA256')!=protocol:raise ValueError('Enclosing study protocol differs')
    if forwarded[:1]!=['--worker']:raise ValueError('Expected native numerical worker arguments')
    receipt=dict(schema=SCHEMA,pid=os.getpid(),allocator=allocator,environment={k:os.environ.get(k) for k in ('PYTORCH_CUDA_ALLOC_CONF','PYTORCH_ALLOC_CONF','CUDA_VISIBLE_DEVICES')},cache_initial=cache_inventory(os.environ,require_empty=True),wrapper_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),study_protocol_sha256=protocol,recipe_protocol_sha256=hashlib.sha256((root/RECIPE).read_bytes()).hexdigest())
    write_new(args.environment_receipt,receipt)
    sys.argv=['experiments.exp50_fourier_training_speed']+forwarded
    effective={}
    try:runpy.run_module('experiments.exp50_fourier_training_speed',run_name='__main__',alter_sys=True)
    finally:
        try:effective=runtime_receipt()
        except Exception as exc:  # aqg: top-level boundary - failed runtime attestation remains explicit
            effective=dict(error=type(exc).__name__+': '+str(exc))
        end=dict(pid=os.getpid(),initial_receipt_sha256=hashlib.sha256(args.environment_receipt.read_bytes()).hexdigest(),effective_allocator=effective,cache_final=cache_inventory(os.environ))
        write_new(args.environment_receipt.with_name(args.environment_receipt.stem+'-end.json'),end)
    if effective.get('expandable_segments_observed') is not True:raise RuntimeError('Effective allocator unverified')


def validate(value,resources,environment,job,phase,steps,metadata,root,folder,environment_end):
    from experiments.exp50_fourier_training_speed import SCHEMA as WORKER_SCHEMA,SEED
    from experiments.learning_protocol import FOUNDATION_SHA256,WARP_SHA256
    expected=dict(schema=WORKER_SCHEMA,seed=SEED,status='complete',identity=metadata['worker_identity'],source_archive_sha256=metadata['source_archive_sha256'],protocol_sha256=metadata['recipe_protocol_sha256'],gpu_uuid=metadata['gpu_identity']['uuid'],dataset=job['dataset'],arm=job['arm'],repeat=job['repeat'],phase=phase,steps=steps,runtime_end=metadata['worker_identity']['reproducibility'],foundation_sha256=FOUNDATION_SHA256,warp_sha256=WARP_SHA256[job['dataset']])
    if any(value.get(k)!=v for k,v in expected.items()):raise ValueError('Numerical worker identity/status differs')
    actual=json.loads((folder/'summary.json').read_bytes())
    if actual!=value or resources['status']!='ok' or resources['returncode']!=0 or resources['gpu_identity']!=metadata['gpu_identity'] or resources['result_sha256']!=hashlib.sha256((folder/'summary.json').read_bytes()).hexdigest() or resources['protocol_sha256']!=metadata['study_protocol_sha256']:raise ValueError('Worker/profiler/study binding differs')
    if environment['allocator']!='expandable_segments:True' or environment['wrapper_sha256']!=metadata['worker_identity']['files'][ENTRY] or environment['study_protocol_sha256']!=metadata['study_protocol_sha256'] or environment['recipe_protocol_sha256']!=metadata['recipe_protocol_sha256'] or environment['environment'].get('PYTORCH_CUDA_ALLOC_CONF')!='expandable_segments:True' or environment['environment'].get('PYTORCH_ALLOC_CONF') not in (None,'','expandable_segments:True') or environment['environment'].get('CUDA_VISIBLE_DEVICES')!='0':raise ValueError('Allocator/source/protocol receipt differs')
    if environment['pid'] not in resources['observed_pids']:raise ValueError('Environment receipt is not from the profiled worker')
    environment_path=folder.parent/(folder.name+'-environment.json')
    if environment_end['pid']!=environment['pid'] or environment_end['initial_receipt_sha256']!=hashlib.sha256(environment_path.read_bytes()).hexdigest() or environment_end['effective_allocator']!=dict(backend='native',expandable_segments_observed=True):raise ValueError('Effective allocator attestation differs')
    from experiments.allocator_training_protocol import CACHES
    for key in CACHES:
        initial=environment['cache_initial'][key];final=environment_end['cache_final'][key]
        expected_cache=str((Path(metadata['cache_root'])/folder.name/key).resolve())
        if initial['path']!=expected_cache or final['path']!=expected_cache or initial['files'] or initial['sha256']!=hashlib.sha256(b'{}').hexdigest() or final['sha256']!=hashlib.sha256(json.dumps(final['files'],sort_keys=True).encode()).hexdigest():raise ValueError('Compilation cache was not cold or receipt differs')
    rows=[json.loads(line) for line in (folder/'training.jsonl').read_bytes().splitlines()]
    if rows!=value['rows'] or [r['step'] for r in rows]!=list(range(1,steps+1)) or value['counts']!=dict(target=steps,prediction=steps,model=steps):raise ValueError('Actual update journal/counts differ')
    if not value['image_to_pose_probe']['connected'] or value['warmup_optimizer_steps']!=[1.]:raise ValueError('Warmup or gradient path differs')
    if any(value[k] is not True for k in ('finite','kept_positive','parameters_changed')):raise ValueError('Invalid measured workload')
    expected_config=dict(batch_size=16,n_total_itrs=500,n_warmup_itrs=10,n_grad_accum_itrs=1,n_samples=500,lr=.001,weight_ncc=1.,weight_geo=.01,weight_dice=0.,weight_haus=0.)
    if any(value['config'].get(k)!=v for k,v in expected_config.items()):raise ValueError('Numerical recipe differs')
    if job['arm']=='fourier2' and value['fourier_config']!=dict(blocks=[2]*3,block_res=64,pad_mult=2,spectra_real_imag_dtype='torch.float32'):raise ValueError('Fourier configuration differs')
    import math
    for row in rows:
        if not all(math.isfinite(v) for v in row['metrics'].values()) or not math.isfinite(row['image_loss_gradient_norm']) or not math.isfinite(row['seconds']) or row['seconds']<=0:raise ValueError('Nonfinite measured update')
        if job['arm']=='fourier2' and (row['backend']!=dict(triton_slice=1,triton_warp=1,torch_slice=0,torch_warp=0) or row['backward']!=dict(triton_slice_backward=1,triton_warp_backward=1)):raise ValueError('Fourier backend fallback or missing backward')
        if job['arm']=='cached' and (any(row['backend'].values()) or any(row['backward'].values())):raise ValueError('Cached control invoked a Fourier backend')
    if value['imports_start']['diffdrr_files']!=value['imports_end']['diffdrr_files'] or value['diffdrr_source']!=value['imports_start']['diffdrr_files']:raise ValueError('Installed DiffDRR source drift')


def controller(args):
    from experiments.allocator_training_protocol import PLAN,RECIPE,ALLOCATOR,CACHES,integration_roster,main_roster,admit,complete,reports_complete,allocator_environment
    from experiments.native_cache_protocol import execution_identity,verify_archive
    from experiments.derivative_resolution_execution import archive_matches_identity
    from experiments.fourier_frequency import configure_threads
    from experiments.fourier_training_speed import prepared_speed_commands,comparisons
    from experiments.process_resources import NvmlMemory,run_profiled
    root=Path(__file__).resolve().parents[1]
    started=time.monotonic();rows=[];metadata={};admitted=False;common=[];owns_output=False
    planned=[dict(r,phase='pilot',steps=32) for r in integration_roster()]+[dict(r,phase='main',steps=500) for r in main_roster()]
    try:
        args.output.mkdir(parents=True,exist_ok=False);owns_output=True;write_new(args.output/'roster.json',planned)
        roots=[p.resolve() for p in (args.output,args.private_root,args.cache_root)]
        if any(a.is_relative_to(b) or b.is_relative_to(a) for i,a in enumerate(roots) for b in roots[i+1:]):raise ValueError('Evidence/private/cache roots must be disjoint')
        configure_threads();allocator_environment(os.environ);verify_archive(root,args.archive,args.archive_sha)
        identity=execution_identity(root,'fourier-resolution');identity.update(study='fourier-training-speed',runtime_profile='fourier-resolution');archive_matches_identity(args.archive,identity)
        if identity['snapshot']!=args.snapshot or os.environ.get('CUDA_VISIBLE_DEVICES')!='0':raise ValueError('Wrong source/device selection')
        monitor=NvmlMemory(device_index=0);gpu=monitor.identity;monitor.close()
        if args.gpu_kind not in gpu['name']:raise ValueError('Declared GPU kind differs')
        raw=args.prepared.read_bytes();paths=prepared_speed_commands([json.loads(l) for l in raw.splitlines()])
        metadata=dict(schema=SCHEMA,study='fourier-500-allocator-comparison',worker_identity=identity,gpu_identity=gpu,source_archive_sha256=args.archive_sha,study_protocol_sha256=hashlib.sha256((root/PLAN).read_bytes()).hexdigest(),recipe_protocol_sha256=hashlib.sha256((root/RECIPE).read_bytes()).hexdigest(),prepared_sha256=hashlib.sha256(raw).hexdigest(),allocator=ALLOCATOR,cache_policy='cold_per_worker',cache_root=str(args.cache_root.resolve()))
        write_new(args.output/'controller.json',metadata)
        def execute(job):
            phase=job['phase'];steps=job['steps'];name=f"{phase}-{job['dataset']}-{job['repeat']}-{job['arm']}";folder=args.output/name;record=dict(job,status='failed',planned_job=dict(job))
            try:
                remaining=7200-(time.monotonic()-started)-60
                if remaining<=60:raise TimeoutError('Controller reserve reached')
                environment_path=args.output/(name+'-environment.json')
                command=[sys.executable,'-u','-m','experiments.exp51_fourier_training_comparison','--wrapped-worker','--environment-receipt',str(environment_path),'--worker','--dataset',job['dataset'],'--arm',job['arm'],'--repeat',str(job['repeat']),'--phase',phase,'--steps',str(steps),'--output',str(folder),'--private-root',str(args.private_root),'--archive-sha',args.archive_sha]
                for key in ('data-root','upstream','foundation','warp'):command+=['--'+key,paths[job['dataset']][1]['--'+key]]
                env=dict(os.environ,PYTHONPATH=str(root),PYTORCH_CUDA_ALLOC_CONF=ALLOCATOR,DFVR_COMPARISON_PROTOCOL_SHA256=metadata['study_protocol_sha256'])
                for key in CACHES:
                    cache=args.cache_root/name/key;cache.mkdir(parents=True,exist_ok=False);env[key]=str(cache.resolve())
                write_new(args.output/(name+'-launch.json'),dict(command=command,environment={k:env.get(k) for k in ('PYTORCH_CUDA_ALLOC_CONF','PYTORCH_ALLOC_CONF','DFVR_COMPARISON_PROTOCOL_SHA256')}))
                with (args.output/(name+'.log')).open('x') as log:resources=run_profiled(command,args.output/(name+'-resources.json'),gpu_required=True,gpu_index=0,stdout=log,env=env,result_path=folder/'summary.json',protocol_sha256=metadata['study_protocol_sha256'],timeout_s=min(600 if phase=='pilot' else 1800,remaining))
                value=json.loads((folder/'summary.json').read_bytes()) if (folder/'summary.json').exists() else {}
                environment=json.loads(environment_path.read_bytes())
                endpath=environment_path.with_name(environment_path.stem+'-end.json');environment_end=json.loads(endpath.read_bytes()) if endpath.exists() else {}
                record.update({k:v for k,v in value.items() if k not in job},whole_job_s=resources['worker_wall_s'],resources=resources,environment=environment,environment_end=environment_end,worker_error=value.get('error'),reported_job={k:value.get(k) for k in job})
                validate(value,resources,environment,job,phase,steps,metadata,root,folder,environment_end)
                sources=dict(upstream=value['upstream_identity'],diffdrr=value['diffdrr_source'])
                if not common:common.append(sources)
                if sources!=common[0]:raise ValueError('Cross-worker upstream/source drift')
            except Exception as exc:  # aqg: top-level boundary - every independent attempt remains visible
                record.update(status='failed',validation_error=type(exc).__name__+': '+str(exc))
            rows.append(record);write_new(args.output/(name+'-attempt.json'),json_safe(record));print('COMPARISON_ATTEMPT',job,record['status'],record.get('validation_error'),flush=True)
        for job in planned[:4]:execute(job)
        decision=admit(rows,remaining_s=7200-(time.monotonic()-started)-60);metadata['admission']=decision;write_new(args.output/'admission.json',decision);admitted=decision['run_main']
        if admitted:
            for job in planned[4:]:execute(job)
    except Exception as exc:  # aqg: top-level boundary - failed startup retains full intended roster
        metadata['error']=type(exc).__name__+': '+str(exc)
    finally:
        keys=lambda r:(r['phase'],r['dataset'],r['repeat'],r['arm']);done={keys(r) for r in rows}
        reason='controller_startup_failed' if not rows else 'controller_interrupted_after_admission' if admitted else 'controller_interrupted_during_integration' if metadata.get('error') else metadata.get('admission',{}).get('reason','integration_not_admitted')
        rows.extend(dict(r,status='not_run',reason=reason) for r in planned if keys(r) not in done)
        reports=[]
        try:reports=comparisons(rows)
        except (KeyError,TypeError,ValueError) as exc:metadata['comparison_error']=type(exc).__name__+': '+str(exc)
        finished=complete(rows,admitted) and reports_complete(reports) and not metadata.get('error') and not metadata.get('comparison_error') and time.monotonic()-started<7200
        terminal=dict(metadata);terminal.update(schema=SCHEMA,status='complete' if finished else 'incomplete',rows=rows,comparisons=reports,wall_s=time.monotonic()-started)
        if owns_output:write_new(args.output/'terminal.json',json_safe(terminal))
        else:print(json.dumps(json_safe(terminal)),file=sys.stderr)
    if not finished:raise SystemExit('Comparison incomplete; all attempts retained')


def main(argv=None):
    argv=list(sys.argv[1:] if argv is None else argv)
    if '--wrapped-worker' in argv:
        wrapper=argparse.ArgumentParser(description='Allocator environment wrapper')
        wrapper.add_argument('--wrapped-worker',action='store_true');wrapper.add_argument('--environment-receipt',type=Path,required=True)
        args,forwarded=wrapper.parse_known_args(argv);worker(args,forwarded);return
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('output','archive','prepared','private-root','cache-root'):parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--snapshot',required=True);parser.add_argument('--archive-sha',required=True);parser.add_argument('--gpu-kind',choices=('T4','L4'),default='T4')
    args=parser.parse_args(argv);controller(args)


if __name__=='__main__':main()
