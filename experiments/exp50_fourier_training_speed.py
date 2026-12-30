"""Direct native/Fourier training throughput; old quality gates are not rewritten."""
import argparse
from contextlib import ExitStack
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import random
import statistics
import sys
import time
from experiments.learning_protocol import write_new,json_safe
from experiments.fourier_training_speed import ARMS,POSE_ARMS,INPUT_ARMS,pilot_roster,main_roster,admit,render_counts,SpeedRenderAdapter,state_digest,comparisons,prepared_speed_commands

PLAN='docs/plans/2026-12-04-fourier-training-speed.md'
SCHEMA='DFVR-FOURIER-TRAINING-SPEED-1'
SEED=20261205
# updates -> (phase, XVR n_total_itrs). 32 and 500 keep the recorded schedule. 2000 updates (exp65) need a 2000-update
# schedule: XVR's WarmupCosineSchedule raises the learning rate again once the step passes t_total. 110 updates (exp77) only take times.
BUDGETS={32:('pilot',500),110:('timing',2000),500:('main',500),2000:('long',2000)}


def worker(args):
    import numpy as np
    import torch
    from diffdrr.data import read,transform_hu_to_density
    from diffdrr.pose import RigidTransform
    from experiments.learning_protocol import (use_upstream,verify_upstream_modules,safe_foundation_checkpoint,verify_warp,make_training_drr,subject_identity,FOUNDATION_SHA256)
    from experiments.native_density_cache import NativeDensityCache,density_patch
    from experiments.native_cache_protocol import execution_identity
    from experiments.native_reproducibility import capture_warnings,assert_runtime,render_validation
    from experiments.fourier_frequency import configure_threads
    from experiments.fourier_frequency_inputs import input_receipt,upstream_receipt
    from experiments.exp36_xvr_learning import PROFILES,sample_xvr_poses,compute_mtre_batch,compute_pose_errors
    from experiments.exp42_derivative_controls import observe_backend
    from experiments.derivative_resolution_execution import observe_backward
    from experiments.learning_input_augmentation import require_disjoint
    from experiments.localization_evidence import imported_sources
    from experiments.training_inputs import make_inputs,agreement,check_agreement
    from experiments.validation_protocol import read_network_xray
    from src.fvr.xvr_learning import ContrastDecomposedPoUFVR
    from uuid import UUID
    if BUDGETS[args.steps][0]!=args.phase:
        raise ValueError(f'Phase {args.phase} does not name the {args.steps}-update budget')
    pose_only=args.arm in POSE_ARMS;new_inputs=args.arm in INPUT_ARMS
    started=time.perf_counter();root=Path(__file__).resolve().parents[1];args.output.mkdir(parents=True,exist_ok=False)
    value=dict(schema=SCHEMA,dataset=args.dataset,subject=args.subject,arm=args.arm,repeat=args.repeat,phase=args.phase,steps=args.steps,status='failed',source_archive_sha256=args.archive_sha,seed=SEED,rows=[])
    def sha_tensor(t):return hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
    def sha_model(model):
        h=hashlib.sha256()
        for key,tensor in sorted(model.state_dict().items()):h.update(key.encode());h.update(bytes.fromhex(sha_tensor(tensor)))
        return h.hexdigest()
    def seed():torch.manual_seed(SEED);np.random.seed(SEED);random.seed(SEED)
    sync=torch.cuda.synchronize
    with capture_warnings() as warnings:
      try:
        configure_threads();identity=execution_identity(root,'fourier-resolution');identity.update(study='fourier-training-speed',runtime_profile='fourier-resolution');upstream=use_upstream(args.upstream)
        import xvr.model.trainer as module
        from xvr.model.inference import predict_pose,_correct_pose
        from xvr.io import read_xray
        inputs=input_receipt(args.data_root,args.dataset,args.subject);verify_warp(args.warp,args.dataset,args.subject);pinned=subject_identity(args.dataset,args.subject)
        value.update(identity=identity,input_identity=inputs,upstream_identity=upstream_receipt(upstream),foundation_sha256=FOUNDATION_SHA256,warp_sha256=pinned['warp_sha256'],protocol_sha256=hashlib.sha256((root/PLAN).read_bytes()).hexdigest(),gpu_uuid='GPU-'+str(UUID(str(torch.cuda.get_device_properties(0).uuid).removeprefix('GPU-'))),imports_start=imported_sources(root,identity,upstream,'experiments/exp50_fourier_training_speed.py'))
        private=args.private_root/args.output.name
        if private.resolve().is_relative_to(args.output.resolve()) or args.output.resolve().is_relative_to(private.resolve()):raise ValueError('Private weights must be outside evidence tree')
        private.mkdir(parents=True,exist_ok=False)
        sync();setup_begin=time.perf_counter();safe=private/'safe-foundation.pt';safe_foundation_checkpoint(args.foundation,safe)
        folder=args.data_root/args.dataset/args.subject;profile=PROFILES[args.dataset];seed()
        config=dict(volpath=str(folder/'volume.nii.gz'),maskpath=None,outpath=str(args.output),model_name='resnet34',pretrained=False,norm_layer='groupnorm',orientation='AP',reverse_x_axis=False,lr=.001,batch_size=16,n_total_itrs=BUDGETS[args.steps][1],n_warmup_itrs=10,n_grad_accum_itrs=1,n_samples=500,num_workers=0,ckptpath=str(safe),warp=str(args.warp),weight_ncc=1.,weight_geo=.01,weight_dice=0.,weight_haus=0.,p_augmentation=.333)
        for k in ('alphamin','alphamax','betamin','betamax','gammamin','gammamax','txmin','txmax','tymin','tymax','tzmin','tzmax','sdd','height','delx'):config[k]=profile[k]
        if pose_only:config.update(weight_ncc=0.,geodesic_only=True)  # XVR's own pose-only step: 0.01 d(pose,prediction), no predicted-pose render
        trainer=module.Trainer(**config);trainer.lossfn=getattr(trainer.lossfn,'_orig_mod',trainer.lossfn)
        volume,_,w2g,offset=trainer.load(None,torch.float32,torch.device('cuda'));native=trainer.render_samples
        subject=read(str(folder/'volume.nii.gz'),orientation='AP');expected=make_training_drr(subject,profile).cuda()
        if not torch.equal(volume,subject.volume.data.squeeze(0).cuda()) or not torch.allclose(trainer.drr.affine.matrix,expected.affine.matrix):raise ValueError('Native/Fourier volume or affine differs')
        for key in ('sdd','height','width','delx','dely','x0','y0','reverse_x_axis'):
            if getattr(trainer.drr.detector,key)!=getattr(expected.detector,key):raise ValueError('Camera differs: '+key)
        del expected
        fids=torch.load(folder/'fiducials.pt',weights_only=True,map_location='cpu').float().cuda()
        generator=torch.Generator().manual_seed(SEED+999);poses=sample_xvr_poses(profile,32,generator).cuda().compose(offset)
        with torch.no_grad():val_image,_,keep=render_validation(native,transform_hu_to_density(volume,2.5),None,w2g,poses,8)
        if not bool(keep.any()):raise ValueError('No validation visibility')
        inputs_setup=0.;inputs_renderer=None
        if new_inputs:  # exp70: the training images, and nothing else, come from another renderer
            sync();inputs_begin=time.perf_counter();inputs_renderer=make_inputs(args.arm,subject,trainer.drr,trainer.img_threshold);sync();inputs_setup=time.perf_counter()-inputs_begin
            value['input_renderer']=inputs_renderer.describe()
        needs_density=inputs_renderer is None or inputs_renderer.needs_density
        cache=NativeDensityCache(volume) if args.arm!='native' and needs_density else None;fourier=None;fft_setup=0.
        if new_inputs:
            held_out=cache(volume,2.5) if cache else None
            value['input_agreement']=agreement(val_image,torch.cat([inputs_renderer(held_out,p,2.5)[0] for p in poses.matrix.split(8)]));del held_out;check_agreement(args.arm,value['input_agreement'],keep.cpu().tolist())
        if args.arm.startswith('fourier'):
            sync();fft_begin=time.perf_counter();blocks=int(args.arm[-1]);fourier=ContrastDecomposedPoUFVR.from_diffdrr_subject(subject,grid_blocks=(blocks,)*3,block_res=64,pad_mult=2,use_triton=True).cuda();lattice=fourier.cache_diffdrr_geometry(trainer.drr,128);sync();fft_setup=time.perf_counter()-fft_begin
            if any(getattr(fourier,k).dtype!=torch.float32 for k in ('F_blk_ri_0','F_blk_ri_1')) or fourier.pad_mult!=2:raise ValueError('Fourier precision/padding differs')
            value['fourier_config']=dict(blocks=[blocks]*3,block_res=64,pad_mult=fourier.pad_mult,spectra_real_imag_dtype=str(fourier.F_blk_ri_0.dtype))
        contrast=[None];density_count=[0]
        def density(vol,c):
            contrast[0]=float(c);density_count[0]+=1
            return vol if not needs_density else cache(vol,c) if cache else transform_hu_to_density(vol,c)
        adapter=SpeedRenderAdapter(native,(lambda matrices,c:fourier.forward_from_lattice(matrices,lattice,contrast=c)) if fourier else None,lambda:contrast[0],predicts=not pose_only,inputs=(lambda tmp,matrices:inputs_renderer(tmp,matrices,contrast[0])) if new_inputs else None)
        intervals=('target','model') if pose_only else ('target','model','prediction')
        events={k:torch.cuda.Event(enable_timing=True) for k in ('target_start','target_end','model_start','model_end','prediction_start','prediction_end','end')}
        probe_needed=[True];image_grad=[None]
        def capture_image_grad(g):image_grad[0]=g.detach()
        def render(*params):
            kind='prediction' if torch.is_grad_enabled() else 'target';events[kind+'_start'].record();result=adapter(*params)
            if kind=='prediction':
                if probe_needed[0]:
                    gradient=torch.autograd.grad(result[0].square().mean(),params[3].matrix,retain_graph=True)[0]
                    norm=float(gradient.norm());value['image_to_pose_probe']=dict(connected=bool(torch.isfinite(gradient).all()) and norm>1e-12,norm=norm)
                    if not value['image_to_pose_probe']['connected']:raise ValueError('Image branch does not reach predicted pose')
                    probe_needed[0]=False
                result[0].register_hook(capture_image_grad)
            events[kind+'_end'].record();return result
        trainer.render_samples=render;model_calls=[0];observed_input=[None]
        def before_model(model,inputs):
            if model.training:model_calls[0]+=1;observed_input[0]=inputs[0].detach();events['model_start'].record()
        def after_model(model,inputs,output):
            if model.training:events['model_end'].record()
        def validate():
            trainer.model.eval()
            with torch.no_grad():
                pred=trainer.model(trainer.transforms(val_image))
                if trainer.reframe is not None:pred=pred.compose(trainer.reframe)
                error=compute_mtre_batch(pred,poses,fids)
            trainer.model.train();return dict(mtre_mm=error.cpu().tolist(),median_mtre_mm=float(error[keep].median()))
        initial={k:t.detach().cpu().clone() for k,t in trainer.model.state_dict().items()};optimizer=copy.deepcopy(trainer.optimizer.state_dict());scheduler=copy.deepcopy(trainer.scheduler.state_dict());initial_sha=sha_model(trainer.model)
        optimizer_sha=state_digest(optimizer);scheduler_sha=state_digest(scheduler)
        backend={};backward={}
        with ExitStack() as stack:
            backend=observe_backend(stack);backward=observe_backward(stack)
            stack.enter_context(density_patch(module,density));hooks=[trainer.model.register_forward_pre_hook(before_model),trainer.model.register_forward_hook(after_model)]
            for hook in hooks:stack.callback(hook.remove)
            write_new(args.output/'warmup-started.json',dict(discarded_update=1));sync();warm_begin=time.perf_counter();warm_log,_,_=trainer.step(0,None);sync();warm_s=time.perf_counter()-warm_begin
            value.update(warmup_discarded_updates=1,warmup_s=warm_s)
            if not all(math.isfinite(float(v)) for v in warm_log.values()):raise ValueError('Nonfinite warmup')
            steps_after_warmup={float(v['step']) for v in trainer.optimizer.state.values() if 'step' in v}
            if steps_after_warmup!={1.}:raise ValueError('Warmup did not perform exactly one optimizer update')
            trainer.model.load_state_dict(initial);trainer.optimizer.load_state_dict(optimizer);trainer.scheduler.load_state_dict(scheduler);trainer.optimizer.zero_grad(set_to_none=True)
            if sha_model(trainer.model)!=initial_sha:raise ValueError('Warmup model restore failed')
            if state_digest(trainer.optimizer.state_dict())!=optimizer_sha or state_digest(trainer.scheduler.state_dict())!=scheduler_sha or any(p.grad is not None for p in trainer.model.parameters()):raise ValueError('Warmup optimizer/scheduler/gradient restore differs')
            del initial,optimizer,scheduler
            adapter.counts=dict(target=0,prediction=0);model_calls[0]=0;density_count[0]=0
            sync();validation_start=time.perf_counter();history=[dict(step=0,validation=validate())];sync();initial_validation_s=time.perf_counter()-validation_start
            value.update(config=config,initial_model_sha256=initial_sha,initial_optimizer_sha256=optimizer_sha,initial_scheduler_sha256=scheduler_sha,warmup_optimizer_steps=sorted(steps_after_warmup),validation_sha256=sha_tensor(poses.matrix)+sha_tensor(val_image),validation_poses=poses.matrix.cpu().tolist(),validation_visible=keep.cpu().tolist(),volume_sha256=sha_tensor(volume),fft_setup_s=fft_setup,inputs_setup_s=inputs_setup,warmup_s=warm_s,warmup_discarded_updates=1,initial_validation_s=initial_validation_s)
            receipt_start=time.perf_counter();write_new(args.output/'protocol.json',json_safe(value));stream=hashlib.sha256();pose_stream=hashlib.sha256();prediction_stream=hashlib.sha256();positive=True;seed();sync();value['receipt_finalization_s']=time.perf_counter()-receipt_start;setup_s=time.perf_counter()-setup_begin;value['setup_s']=setup_s
            loop_begin=time.perf_counter();write_new(args.output/'setup-timing.json',dict(setup_s=setup_s,initial_validation_s=initial_validation_s,receipt_finalization_s=value['receipt_finalization_s']))
            with (args.output/'training.jsonl').open('x') as journal:
              for step in range(args.steps):
                write_new(args.output/f'update-{step+1:04d}-started.json',dict(step=step+1))
                before_backend=dict(backend);before_backward=dict(backward);image_grad[0]=None
                assert_runtime(identity['reproducibility']);sync();begin=time.perf_counter();log,_,_=trainer.step(step,None);events['end'].record();sync();elapsed=time.perf_counter()-begin
                row=dict(step=step+1,seconds=elapsed,metrics={k:float(v) for k,v in log.items()},gpu_intervals_s={k:events[k+'_start'].elapsed_time(events[k+'_end'])/1000 for k in intervals},**{f'gpu_after_{intervals[-1]}_s':events[intervals[-1]+'_end'].elapsed_time(events['end'])/1000})
                row.update(backend={k:backend[k]-before_backend[k] for k in backend},backward={k:backward[k]-before_backward[k] for k in backward},image_loss_gradient_norm=float(image_grad[0].norm()) if image_grad[0] is not None else None)
                value['rows'].append(row);journal.write(json.dumps(json_safe(row),allow_nan=False)+'\n');journal.flush()
                if not all(math.isfinite(v) for v in row['metrics'].values()):raise ValueError('Nonfinite measured step')
                if not pose_only and (row['image_loss_gradient_norm'] is None or not math.isfinite(row['image_loss_gradient_norm'])):raise ValueError('Image-loss gradient missing/nonfinite')
                if fourier and (row['backend']!=dict(triton_slice=1,triton_warp=1,torch_slice=0,torch_warp=0) or row['backward']!=dict(triton_slice_backward=1,triton_warp_backward=1)):raise ValueError('Per-update Fourier dispatch differs')
                if new_inputs:
                    drawn=int(args.arm=='pose-fourier')
                    if row['backend']!=dict(triton_slice=drawn,triton_warp=drawn,torch_slice=0,torch_warp=0) or any(row['backward'].values()):raise ValueError('Per-update training-image dispatch differs')
                if adapter.counts!=render_counts(args.arm,step+1) or model_calls[0]!=step+1 or density_count[0]!=step+1:raise ValueError('Incomplete real training dispatch')
                if adapter.target_contrast!=contrast[0] or not torch.equal(adapter.world2grid,w2g.matrix):raise ValueError('Actual target contrast/geometry differs')
                if not pose_only and (adapter.prediction_contrast!=contrast[0] or not torch.equal(adapter.prediction_world2grid,w2g.matrix)):raise ValueError('Actual contrast/geometry differs')
                positive=positive and bool(adapter.target[2].any());require_disjoint(adapter.pose,poses.matrix)
                for t in (*adapter.target,observed_input[0]):stream.update(bytes.fromhex(sha_tensor(t)))
                pose_stream.update(bytes.fromhex(sha_tensor(adapter.pose)));pose_stream.update(repr(contrast[0]).encode())
                if not pose_only:prediction_stream.update(bytes.fromhex(sha_tensor(adapter.prediction_pose)))
                if step+1 in (100,250,args.steps):history.append(dict(step=step+1,validation=validate()))
                if step==0 or step+1==args.steps or (step+1)%100==0:print(args.dataset,args.arm,args.phase,args.repeat,step+1,round(elapsed,4),flush=True)
            sync();loop_s=time.perf_counter()-loop_begin
            value.update(training_loop_s=loop_s,steady_step_s=statistics.median(r['seconds'] for r in value['rows'][10:]),history=history,pose_contrast_sha256=pose_stream.hexdigest(),input_sha256=stream.hexdigest(),prediction_pose_sha256=None if pose_only else prediction_stream.hexdigest())
            write_new(args.output/'completed-loop.json',json_safe({k:value[k] for k in ('training_loop_s','steady_step_s','history','pose_contrast_sha256','input_sha256','prediction_pose_sha256')}))
        trainer.render_samples=native;acquired=[];trainer.model.eval()
        for view in pinned['views']:
            image,intr=read_network_xray(read_xray,folder/'xrays'/f'{view}.dcm',args.dataset,args.subject,profile['crop'])
            pred=predict_pose(trainer.model,trainer.config,image.cpu(),**intr);pred=_correct_pose(pred,str(args.warp),str(folder/'volume.nii.gz'),invert=False)
            gt=RigidTransform(torch.load(folder/'xrays'/f'{view}.pt',weights_only=True,map_location='cpu')['pose'].float().cuda())
            acquired.append(dict(view=view,matrix=pred.matrix.detach().cpu().tolist(),mtre_mm=float(compute_mtre_batch(pred,gt,fids).item())))
        if fourier and (backend['triton_slice']<args.steps+1 or backend['triton_warp']<args.steps+1 or backend['torch_slice'] or backend['torch_warp'] or any(backward[k]<args.steps+1 for k in ('triton_slice_backward','triton_warp_backward'))):raise ValueError('Fourier backend fallback or missing backward')
        finite=all(bool(torch.isfinite(t).all()) for t in trainer.model.state_dict().values());final_sha=sha_model(trainer.model)
        torch.save(dict(model_state_dict=trainer.model.state_dict(),config=trainer.config),private/'checkpoint.pt')
        value.update(status='complete',training_loop_s=loop_s,steady_step_s=statistics.median(r['seconds'] for r in value['rows'][10:]),finite=finite,kept_positive=positive,parameters_changed=initial_sha!=final_sha,final_model_sha256=final_sha,pose_contrast_sha256=pose_stream.hexdigest(),input_sha256=stream.hexdigest(),counts=dict(adapter.counts,model=model_calls[0]),history=history,synthetic_median_mm=history[-1]['validation']['median_mtre_mm'],acquired=acquired,backend=backend,backward=backward,runtime_end=assert_runtime(identity['reproducibility']),imports_end=imported_sources(root,identity,upstream,'experiments/exp50_fourier_training_speed.py'))
        if value['imports_start']['diffdrr_files']!=value['imports_end']['diffdrr_files']:raise ValueError('Installed DiffDRR source drift')
        value['diffdrr_source']=value['imports_start']['diffdrr_files'];value['checkpoint_sha256']=hashlib.sha256((private/'checkpoint.pt').read_bytes()).hexdigest()
        if not finite or not positive or not value['parameters_changed']:raise ValueError('Unusable measured workload')
      except Exception as exc:  # aqg: top-level boundary - every failed training attempt is retained
        value.update(status='failed',error=type(exc).__name__+': '+str(exc))
      finally:
        value.update(warnings=dict(warnings),internal_whole_job_s=time.perf_counter()-started)
        write_new(args.output/'summary.json',json_safe(value))
    if value['status']!='complete':raise SystemExit('Speed worker failed; raw evidence retained')


def controller(args):
    from experiments.native_cache_protocol import execution_identity,verify_archive
    from experiments.derivative_resolution_execution import archive_matches_identity
    from experiments.fourier_frequency import configure_threads
    from experiments.process_resources import NvmlMemory,run_profiled
    root=Path(__file__).resolve().parents[1];args.output.mkdir(parents=True,exist_ok=False);started=time.monotonic();rows=[];metadata={};planned=pilot_roster();main_plan=[];common_source=[]
    write_new(args.output/'pilot-roster.json',planned)
    try:
        configure_threads();verify_archive(root,args.archive,args.archive_sha);identity=execution_identity(root,'fourier-resolution');identity.update(study='fourier-training-speed',runtime_profile='fourier-resolution');archive_matches_identity(args.archive,identity)
        if identity['snapshot']!=args.snapshot or os.environ.get('CUDA_VISIBLE_DEVICES')!='0':raise ValueError('Wrong source or selected device')
        monitor=NvmlMemory(device_index=0);gpu=monitor.identity;monitor.close()
        if 'T4' not in gpu['name']:raise ValueError('Fixed speed benchmark requires T4')
        prepared=args.prepared.read_bytes();paths=prepared_speed_commands([json.loads(l) for l in prepared.splitlines()]);protocol=hashlib.sha256((root/PLAN).read_bytes()).hexdigest()
        metadata=dict(identity=identity,gpu_identity=gpu,protocol_sha256=protocol,source_archive_sha256=args.archive_sha,prepared_sha256=hashlib.sha256(prepared).hexdigest())
        write_new(args.output/'controller.json',metadata)
        def execute(job,phase,steps):
            name=f"{phase}-{job['dataset']}-{job['repeat']}-{job['arm']}";folder=args.output/name;record=dict(job,phase=phase,steps=steps,status='failed')
            try:
                remaining=7200-(time.monotonic()-started)-60
                if remaining<=60:raise TimeoutError('Controller reserve reached')
                _,p=paths[job['dataset']];command=[sys.executable,'-u','-m','experiments.exp50_fourier_training_speed','--worker','--dataset',job['dataset'],'--arm',job['arm'],'--repeat',str(job['repeat']),'--phase',phase,'--steps',str(steps),'--output',str(folder),'--archive-sha',args.archive_sha]
                for option in ('data-root','upstream','foundation','warp'):command+=['--'+option,p['--'+option]]
                command+=['--private-root',str(args.private_root)]
                with (args.output/(name+'.log')).open('x') as log:resources=run_profiled(command,args.output/(name+'-resources.json'),gpu_required=True,gpu_index=0,stdout=log,env=dict(os.environ,PYTHONPATH=str(root)),result_path=folder/'summary.json',protocol_sha256=protocol,timeout_s=min(600 if phase=='pilot' else 1800,remaining))
                raw=(folder/'summary.json').read_bytes();value=json.loads(raw)
                if any(value.get(k)!=v for k,v in dict(schema=SCHEMA,seed=SEED,status='complete',identity=identity,source_archive_sha256=args.archive_sha,protocol_sha256=protocol,gpu_uuid=gpu['uuid'],dataset=job['dataset'],arm=job['arm'],repeat=job['repeat'],phase=phase,steps=steps,runtime_end=identity['reproducibility']).items()):raise ValueError('Worker identity/status binding differs')
                if resources['status']!='ok' or resources['returncode']!=0 or resources['gpu_identity']!=gpu or resources['result_sha256']!=hashlib.sha256(raw).hexdigest() or resources['protocol_sha256']!=protocol:raise ValueError('Profiler/result binding differs')
                if len(value['rows'])!=steps or value['rows']!=[json.loads(l) for l in (folder/'training.jsonl').read_text().splitlines()] or [r['step'] for r in value['rows']]!=list(range(1,steps+1)):raise ValueError('Training journal incomplete')
                sources=dict(upstream=value['upstream_identity'],diffdrr=value['diffdrr_source'])
                if not common_source:common_source.append(sources)
                if sources!=common_source[0]:raise ValueError('Upstream/installed source differs across workers')
                record.update(value,whole_job_s=resources['worker_wall_s'],resources=resources)
            except Exception as exc:  # aqg: top-level boundary - independent attempts continue after a failure
                record.update(status='failed',error=type(exc).__name__+': '+str(exc))
            rows.append(record);write_new(args.output/(name+'-attempt.json'),json_safe(record));print('SPEED_ATTEMPT',job,phase,record['status'],flush=True)
        for job in planned:execute(job,'pilot',32)
        decision=admit(rows,remaining_s=7200-(time.monotonic()-started)-60);write_new(args.output/'admission.json',decision);metadata['admission']=decision
        if decision['run_main']:
            main_plan=main_roster(decision['selected']);write_new(args.output/'main-roster.json',main_plan)
            for job in main_plan:execute(job,'main',500)
    except Exception as exc:  # aqg: top-level boundary - startup failures retain the trusted pilot roster
        metadata['error']=type(exc).__name__+': '+str(exc)
    finally:
        done={(r['phase'],r['dataset'],r['repeat'],r['arm']) for r in rows}
        for phase,steps,jobs in (('pilot',32,planned),('main',500,main_plan)):
            for job in jobs:
                if (phase,job['dataset'],job['repeat'],job['arm']) not in done:rows.append(dict(job,phase=phase,steps=steps,status='not_returned'))
        complete=all(r['status']=='complete' for r in rows) and len(rows)>=16 and not metadata.get('error') and time.monotonic()-started<7200
        try:reports=comparisons(rows)
        except (KeyError,TypeError,ValueError) as exc:
            reports=[];complete=False;metadata['comparison_error']=type(exc).__name__+': '+str(exc)
        metadata['comparisons']=reports
        complete=complete and metadata.get('admission',{}).get('valid_pilot',False) and all(r['paired'] for r in reports)
        write_new(args.output/'terminal.json',json_safe(dict(schema=SCHEMA,status='complete' if complete else 'incomplete',**metadata,rows=rows,wall_s=time.monotonic()-started)))
    if not complete:raise SystemExit('Speed controller incomplete; attempts retained')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--worker',action='store_true');p.add_argument('--dataset',choices=('deepfluoro','femur'));p.add_argument('--arm',choices=ARMS+POSE_ARMS);p.add_argument('--repeat',type=int,choices=(0,1));p.add_argument('--phase',choices=sorted({v[0] for v in BUDGETS.values()}));p.add_argument('--steps',type=int,choices=sorted(BUDGETS))
    for key in ('data-root','upstream','foundation','warp','output','archive','prepared','private-root'):p.add_argument('--'+key,type=Path)
    p.add_argument('--archive-sha');p.add_argument('--snapshot');p.add_argument('--subject',default='subject01');args=p.parse_args();worker(args) if args.worker else controller(args)
