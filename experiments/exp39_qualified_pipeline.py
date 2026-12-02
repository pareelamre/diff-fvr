"""Pinned native XVR development qualification, training and real single-view refinement.

No reference poses enter initialization or search. Subject01 is development only.
Negative qualification prevents a Fourier training-replacement claim.
"""
import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import time

from experiments.learning_protocol import (DEVELOPMENT_VIEWS,make_training_drr,qualifies,
    require_views,run_stages,use_upstream,write_new,verify_development_inputs,verify_mask,
    verify_upstream_modules,json_safe,NativeRenderAdapter,pipeline_status,safe_foundation_checkpoint,verify_warp,
    FOUNDATION_REVISION,FOUNDATION_SHA256,native_image_loss)
from experiments.coverage_validation import require_release


def sha(path):
    from experiments.coverage import digest
    return digest(path)


def run_case(args):
    import numpy as np
    import torch
    from diffdrr.data import read,transform_hu_to_density
    from diffdrr.drr import DRR
    from diffdrr.pose import RigidTransform,convert
    from experiments.exp36_xvr_learning import PROFILES,sample_xvr_poses,make_offset,compute_mtre_batch,compute_pose_errors
    from experiments.exp32_reviewer_rebuttal_gpu import _se3_exp,_sample_multistart_theta
    from src.fvr.xvr_learning import ContrastDecomposedPoUFVR,render_xvr_spatial,compare_gradient_directions,verify_pose_derivatives
    upstream=use_upstream(args.upstream)
    from xvr.model.trainer import Trainer
    from xvr.model.inference import predict_pose,_correct_pose
    from xvr.io import read_xray
    from xvr.register.losses import GradientMultiscaleNormalizedCrossCorrelation2d
    from xvr.utils import XrayTransforms
    verify_upstream_modules(upstream)

    out=args.output;out.mkdir(parents=True,exist_ok=False)
    device=torch.device('cuda')
    profile=PROFILES[args.dataset];folder=args.data_root/args.dataset/'subject01'
    views=DEVELOPMENT_VIEWS[args.dataset]
    verify_development_inputs(args.data_root,args.dataset,'subject01',views)
    input_hashes=require_views(folder/'xrays',views)
    for name in ('volume.nii.gz','fiducials.pt'):input_hashes[name]=sha(folder/name)
    if args.mask:
        verify_mask(args.mask,args.dataset,folder/'volume.nii.gz')
        input_hashes['mask.nii.gz']=sha(args.mask)
    foundation=None
    if args.foundation:
        verify_warp(args.warp,args.dataset)
        foundation=out/'safe-foundation.pt'
        safe_foundation_checkpoint(args.foundation,foundation)
        input_hashes.update(foundation=FOUNDATION_SHA256,warp=sha(args.warp))
    subject=read(str(folder/'volume.nii.gz'),orientation='AP')
    fids=torch.load(folder/'fiducials.pt',weights_only=True,map_location='cpu').float().to(device)
    torch.manual_seed(args.seed);np.random.seed(args.seed);random.seed(args.seed)
    metric=GradientMultiscaleNormalizedCrossCorrelation2d().to(device)
    native_transforms=XrayTransforms(profile['height'])
    def normalized(image):return (image-image.min())/(image.max()-image.min()+1e-6)
    def loss_image(pred,target):return 1-metric(normalized(target),normalized(pred)).mean()
    def training_image_loss(pred,target):return native_image_loss(metric,native_transforms,pred,target)
    def sync():torch.cuda.synchronize()

    from experiments.exp34_journal_replication import code_identity
    identity=code_identity()
    import importlib.metadata
    write_new(out/'environment.json',dict(packages={d.metadata['Name']:d.version for d in importlib.metadata.distributions()}))
    write_new(out/'manifest.json',dict(schema='DFVR-QUALIFIED-PIPELINE-2',upstream=upstream,
        code_identity=identity,dataset=args.dataset,subject='subject01',split='adapter_development',
        views=views,input_sha256=input_hashes,seed=args.seed,
        initialization=dict(mode='whole-body foundation plus native CT reframe' if foundation else 'ImageNet de-novo',
            foundation_revision=FOUNDATION_REVISION if foundation else None),
        training=dict(steps=args.steps,batch=16,samples=500,grad_accum=1 if foundation else 4,
            warmup=min(10,max(4,args.steps//10)) if foundation else min(1000,max(4,args.steps//10)),
            source='native pinned Trainer.step; eager loss, no external logging',reverse_x_axis=False),
        refinement=dict(candidates=args.candidates,spatial_steps=50,screen_steps=15,polish_steps=35,
            controls=['random raw4 plus polish',f'random4 from same Fourier-optimized{args.candidates} plus identical polish'],
            reference_pose_usage='metrics only; no known relative geometry or reference-centred initialization'),
        limits=['development pilot only','shortened upstream run, not full published convergence',
            'sampled process peaks are lower bounds','single seed; no superiority/generalization claim',
            'foundation mode reduces native batch116 to16; bounded custom refinement, not published full-pipeline replication']))

    def qualify():
        qdrr=make_training_drr(subject,profile).to(device)
        hu=subject.volume.data.squeeze(0).to(device)
        gen=torch.Generator().manual_seed(args.seed+77777)
        gt=sample_xvr_poses(profile,3,gen).to(device).compose(make_offset(subject,device))
        perturbations=[([.0698,-.0524,.0349],[10.,-15.,8.]),
            ([.3,-.25,.17],[40.,-50.,20.]),([1.05,-.8,.5],[100.,-150.,80.])]
        journal=(out/'qualification.jsonl').open('x')
        configurations=[];selected=None
        for blocks in (2,4):
            q=ContrastDecomposedPoUFVR.from_diffdrr_subject(subject,grid_blocks=(blocks,)*3,
                block_res=64,use_triton=True).to(device)
            for precision in ('float32','bfloat16'):
                q.to_precision(getattr(torch,precision));rows=[]
                lattice=q.cache_diffdrr_geometry(qdrr,profile['height'])
                for i in range(3):
                    angles,translation=perturbations[i]
                    perturb=convert(torch.tensor([angles],device=device),torch.tensor([translation],device=device),
                        parameterization='euler_angles',convention='ZXY')
                    pose=RigidTransform(gt.matrix[i:i+1]);base=perturb.matrix@pose.matrix
                    for contrast in (1.,5.,10.):
                        density=transform_hu_to_density(hu,contrast)
                        with torch.no_grad():target,_,keep=render_xvr_spatial(qdrr,density,None,pose,n_samples=500)
                        if not bool(keep.all()):
                            rows.append(dict(rotation_cosine=0.,translation_cosine=0.,finite=False,reason='empty target'));continue
                        ff=lambda m:q.forward_from_lattice(m,lattice,contrast=contrast)
                        sf=lambda m:render_xvr_spatial(qdrr,density,None,RigidTransform(m),n_samples=500)[0]
                        cmp=compare_gradient_directions(ff,sf,base,target,training_image_loss)
                        fd=verify_pose_derivatives(ff,base,target,training_image_loss,eps_rot=.002,eps_trans=.2)
                        numeric_finite=all(math.isfinite(x) for x in cmp['grad_fourier']+cmp['grad_spatial'])
                        fd_pass=fd['cosine_similarity']>=.99 and fd['max_relative_error']<=.25
                        finite=numeric_finite and fd_pass
                        rows.append(dict(pose_index=i,contrast=contrast,rotation_cosine=cmp['cosine_rotation'],
                            translation_cosine=cmp['cosine_translation'],finite=finite,numerically_finite=numeric_finite,
                            self_fd_pass=fd_pass,alignment=cmp,finite_difference=fd))
                        journal.write(json.dumps(json_safe(dict(blocks=blocks,precision=precision,**rows[-1])))+'\n');journal.flush()
                passed=qualifies(rows)
                configurations.append(dict(blocks=blocks,precision=precision,qualified=passed,rows=rows))
                if passed and precision=='bfloat16' and selected is None:selected=dict(blocks=blocks,precision=precision)
            del q;torch.cuda.empty_cache()
            if selected:break
        result=dict(configurations=configurations,selected=selected,status='qualified' if selected else 'not_qualified')
        journal.close()
        write_new(out/'qualification.json',json_safe(result))
        del qdrr,hu;torch.cuda.empty_cache()
        return result

    qualification_started=time.perf_counter()
    try:q=qualify()
    except Exception as exc:  # aqg: top-level boundary - failed Fourier qualification never prevents native controls
        q=dict(selected=None,status='qualification_failed',error=f'{type(exc).__name__}: {exc}')
        if not (out/'qualification.json').exists():write_new(out/'qualification.json',q)
        import gc
        gc.collect();torch.cuda.empty_cache()
    write_new(out/'training-decision.json',dict(development_geometry_qualified=bool(q['selected']),
        qualification_wall_s=time.perf_counter()-qualification_started,
        replacement_requires_native_initial_pose_gate=True,reason='predeclared thresholds never relaxed'))
    target_streams={};trained={};training=[]

    def train(arm):
        torch.manual_seed(args.seed);np.random.seed(args.seed);random.seed(args.seed)
        armout=out/arm;armout.mkdir()
        full=arm=='native_full_mask'
        config=dict(volpath=str(folder/'volume.nii.gz'),maskpath=str(args.mask) if full and args.mask else None,
            outpath=str(armout),model_name='resnet34',pretrained=foundation is None,norm_layer='groupnorm',
            orientation='AP',reverse_x_axis=False,lr=.001,batch_size=16,n_total_itrs=args.steps,
            n_warmup_itrs=min(10,max(4,args.steps//10)) if foundation else min(1000,max(4,args.steps//10)),
            n_grad_accum_itrs=1 if foundation else 4,n_samples=500,num_workers=0,
            ckptpath=str(foundation) if foundation else None,warp=str(args.warp) if foundation else None,
            weight_ncc=1.,weight_geo=.01,weight_dice=1. if full else 0.,weight_haus=0.,p_augmentation=.333 if foundation else .5)
        for k in ('alphamin','alphamax','betamin','betamax','gammamin','gammamax','txmin','txmax','tymin','tymax','tzmin','tzmax','sdd','height','delx'):config[k]=profile[k]
        sync();job_start=time.perf_counter();trainer=Trainer(**config)
        expected_drr=make_training_drr(subject,profile).to(device)
        for key in ('sdd','height','width','delx','dely','x0','y0','reverse_x_axis'):
            if getattr(trainer.drr.detector,key)!=getattr(expected_drr.detector,key):
                raise ValueError(f'Native camera geometry differs from qualification: {key}')
        if not torch.equal(trainer.drr.volume,subject.volume.data.squeeze(0).to(device)):
            raise ValueError('Native Trainer HU volume differs from Fourier source')
        if not torch.allclose(trainer.drr.affine.matrix,expected_drr.affine.matrix):
            raise ValueError('Native/Fourier affine frames differ')
        del expected_drr
        initial_state={k:v.detach().cpu().clone() for k,v in trainer.model.state_dict().items()}
        initial_hasher=hashlib.sha256()
        for key,value in sorted(initial_state.items()):
            initial_hasher.update(key.encode());initial_hasher.update(value.numpy().tobytes())
        initial_sha=initial_hasher.hexdigest()
        if arm=='native_ncc_geo':
            target_streams['initial_sha']=initial_sha
            torch.save(dict(model_state_dict=initial_state,config=trainer.config,seed=args.seed),out/'shared-initial-model.pt')
        elif initial_sha!=target_streams['initial_sha']:
            raise RuntimeError('Initial network weights differ across arms')
        del initial_state
        # Eager execution in every arm avoids compiler setup contaminating a short pilot.
        trainer.lossfn=getattr(trainer.lossfn,'_orig_mod',trainer.lossfn)
        original=trainer.render_samples;distribution=trainer.contrast_distribution
        observed_contrast=[None];augmentation_stream=[];fourier=None
        class CaptureContrast:
            def sample(self):
                value=distribution.sample();observed_contrast[0]=value.item();return value
        trainer.contrast_distribution=CaptureContrast()
        if arm=='fourier_ncc_geo':
            if not q['selected']:raise ValueError('Fourier replacement did not qualify')
            fourier=ContrastDecomposedPoUFVR.from_diffdrr_subject(subject,
                grid_blocks=(q['selected']['blocks'],)*3,block_res=64,use_triton=True).to(device)
            fourier.to_precision(torch.bfloat16)
            lattice=fourier.cache_diffdrr_geometry(trainer.drr,profile['height'])
        replacement=(lambda matrix,contrast:fourier.forward_from_lattice(matrix,lattice,contrast=contrast)) if fourier is not None else None
        if arm=='fourier_ncc_geo' and len(target_streams.get('samples',[]))!=args.steps:
            raise ValueError('Completed native target reference is required before paired Fourier training')
        adapter=NativeRenderAdapter(original,replacement,lambda:observed_contrast[0],
            retain_samples=arm=='native_ncc_geo',reference=target_streams.get('samples') if arm=='fourier_ncc_geo' else None)
        trainer.render_samples=adapter
        def capture_input(module,inputs):
            if module.training:
                augmentation_stream.append(hashlib.sha256(inputs[0].detach().cpu().numpy().tobytes()).hexdigest())
        hook=trainer.model.register_forward_pre_hook(capture_input)
        val_gen=torch.Generator().manual_seed(args.seed+999)
        val_pose=sample_xvr_poses(profile,8,val_gen).to(device).compose(make_offset(subject,device))
        vol,_,world2grid,_=trainer.load(None,torch.float32,device)
        with torch.no_grad():
            val_image,_,val_keep=original(transform_hu_to_density(vol,2.5),None,world2grid,val_pose)
        if fourier is not None:
            trainer.model.eval()
            with torch.no_grad():
                initial_pred=trainer.model(trainer.transforms(val_image[:1]))
                if trainer.reframe is not None:initial_pred=initial_pred.compose(trainer.reframe)
            compare=compare_gradient_directions(lambda matrix:replacement(matrix,2.5),
                lambda matrix:original(transform_hu_to_density(vol,2.5),None,world2grid,RigidTransform(matrix))[0],
                initial_pred.matrix.detach(),val_image[:1],
                lambda pred,target:1-trainer.lossfn.imagesim(trainer.transforms(target),trainer.transforms(pred)).mean())
            native_gate=dict(rotation_cosine=compare['cosine_rotation'],translation_cosine=compare['cosine_translation'],
                finite=all(math.isfinite(x) for x in compare['grad_fourier']+compare['grad_spatial']))
            write_new(armout/'native-initial-pose-gate.json',json_safe(dict(gate=native_gate,detail=compare)))
            if not qualifies([native_gate]):
                hook.remove()
                return dict(arm=arm,status='not_qualified',reason='actual native initial-pose loss gradient gate failed')
            trainer.model.train()
        def validate():
            trainer.model.eval()
            with torch.no_grad():
                pred=trainer.model(trainer.transforms(val_image))
                if trainer.reframe is not None:pred=pred.compose(trainer.reframe)
                errors=compute_mtre_batch(pred,val_pose,fids)
                rotations,translations=compute_pose_errors(pred,val_pose)
            trainer.model.train()
            return dict(n=8,visible_count=int(val_keep.sum()),median_mtre_mm=float(errors.median()),
                median_rotation_deg=float(rotations.median()),median_translation_mm=float(translations.median()))
        sync();setup=time.perf_counter()-job_start
        # Model construction/cache preparation must not alter paired sampling streams.
        torch.manual_seed(args.seed+1);np.random.seed(args.seed+1);random.seed(args.seed+1)
        torch.cuda.reset_peak_memory_stats();times=[];history=[dict(step=0,validation=validate())]
        with (armout/'training.jsonl').open('x') as journal:
            for step in range(args.steps):
                sync();start=time.perf_counter();log,_,_=trainer.step(step,None);sync()
                times.append(time.perf_counter()-start)
                log={key:float(value) for key,value in log.items()}
                if any(not math.isfinite(float(v)) for v in log.values()):raise RuntimeError('Nonfinite native training step')
                if step%100==0 or step+1==args.steps:
                    row=dict(step=step+1,training_s=sum(times),metrics=log,validation=validate())
                    history.append(row);journal.write(json.dumps(row)+'\n');journal.flush()
                    print(args.dataset,arm,step+1,log,flush=True)
        stream=adapter.stream
        if len(stream)!=args.steps or len(augmentation_stream)!=args.steps:
            raise RuntimeError('Native training sample/input capture was empty or incomplete')
        target_streams[arm]=stream
        if arm=='native_ncc_geo':target_streams['samples']=adapter.samples
        pairing='native_reference'
        if arm=='fourier_ncc_geo':
            pairing='matched' if stream==target_streams.get('native_ncc_geo') else 'mismatched_or_native_missing'
        augmentation_sha=hashlib.sha256(''.join(augmentation_stream).encode()).hexdigest()
        if arm=='native_ncc_geo':target_streams['augmentation_sha']=augmentation_sha
        if arm=='fourier_ncc_geo' and augmentation_sha!=target_streams.get('augmentation_sha'):
            pairing='mismatched_or_native_missing'
        hook.remove()
        checkpoint=armout/'checkpoint.pt'
        torch.save(dict(model_state_dict=trainer.model.state_dict(),config=trainer.config,
            seed=args.seed),checkpoint)
        trainer.model.eval();predictions=[]
        for view in views:
            image,intr,_=read_xray(folder/'xrays'/f'{view}.dcm',crop=profile['crop'],
                subtract_background=args.dataset=='femur',linearize=True)
            # Native inference resampling consumes DICOM intrinsics before registration flips x0.
            initial=predict_pose(trainer.model,trainer.config,image.cpu(),**intr)
            if foundation:initial=_correct_pose(initial,str(args.warp),str(folder/'volume.nii.gz'),invert=False)
            gt=RigidTransform(torch.load(folder/'xrays'/f'{view}.pt',weights_only=True,map_location='cpu')['pose'].float().to(device))
            predictions.append(dict(view=view,initial_matrix=initial.matrix.detach().cpu().tolist(),
                ground_truth_matrix=gt.matrix.cpu().tolist(),initial_mtre_mm=float(compute_mtre_batch(initial,gt,fids).item())))
        write_new(armout/'initializations.json',predictions)
        result=dict(arm=arm,setup_s=setup,training_s=sum(times),whole_job_s=time.perf_counter()-job_start,
            median_step_s=float(np.median(times[1:])),peak_allocated_bytes=torch.cuda.max_memory_allocated(),
            checkpoint_sha256=sha(checkpoint),pose_contrast_stream_sha256=hashlib.sha256(''.join(stream).encode()).hexdigest(),
            augmentation_stream_sha256=augmentation_sha,initial_model_sha256=initial_sha,pairing=pairing,history=history,initializations=predictions,
            target_regeneration_max_abs_roundoff=adapter.max_target_roundoff,
            target_reference_bytes=sum(v.numel()*v.element_size() for sample in adapter.samples for v in sample),
            timing_scope='training step includes diagnostic stream hashing; whole job also includes setup/validation/inference')
        write_new(armout/'summary.json',result);trained[arm]=predictions
        del trainer,fourier;torch.cuda.empty_cache()
        if pairing=='mismatched_or_native_missing':raise RuntimeError('Unpaired arm retained but excluded from paired claims')
        return result

    arms=['native_ncc_geo']+(['fourier_ncc_geo'] if q['selected'] else [])
    if args.mask:arms.append('native_full_mask')
    for arm in arms:
        training.extend(run_stages([(arm,lambda arm=arm:train(arm))],out/(arm+'-stage')))
        import gc
        gc.collect();torch.cuda.empty_cache()
    write_new(out/'training-summary.json',training)

    def refine():
        predictions=[dict(initializer_arm=arm,**row) for arm,values in trained.items() for row in values]
        if not predictions:raise RuntimeError('Initializer training failed; cannot invent starts')
        results=[]
        with (out/'refinement.jsonl').open('x') as journal:
            for row in predictions:
                view=row['view'];image,intr,_=read_xray(folder/'xrays'/f'{view}.dcm',crop=profile['crop'],
                    subtract_background=args.dataset=='femur',linearize=True)
                h,w=image.shape[-2:];scale=min(h,w)/128
                H,W=int(round(h/scale)),int(round(w/scale))
                target=torch.nn.functional.interpolate(image,size=(H,W),mode='bilinear',align_corners=False).to(device)
                drr=DRR(subject,sdd=intr.sdd,height=H,width=W,delx=intr.delx*w/W,dely=intr.dely*h/H,
                    x0=-intr.x0,y0=intr.y0,reverse_x_axis=False,renderer='trilinear',voxel_shift=0.).to(device)
                initial=torch.tensor(row['initial_matrix'],device=device)
                gt=RigidTransform(torch.tensor(row['ground_truth_matrix'],device=device))
                seeds=_sample_multistart_theta(args.candidates,device,args.seed+int(view),10.,20.,keep_zero=True)
                from src.fvr.cone_beam_fvr import PerspectiveSlabFVR
                pou=lattice=None;screened_pool=None;screened_scores=None;screened_time=None;shared_setup=0.
                def image_scores(rendered):
                    low=rendered.flatten(1).min(1).values[:,None,None,None]
                    high=rendered.flatten(1).max(1).values[:,None,None,None]
                    return 1-metric(normalized(target).expand(len(rendered),-1,-1,-1),(rendered-low)/(high-low+1e-6))
                def optimize(pool,steps,spectral):
                    rot=pool[:,:3].clone().detach().requires_grad_(True)
                    trans=pool[:,3:].clone().detach().requires_grad_(True)
                    optimizer=torch.optim.Adam([{'params':[rot],'lr':.003},{'params':[trans],'lr':1.}])
                    for _ in range(steps):
                        optimizer.zero_grad()
                        # Bounded candidate microbatches avoid the vessel Siddon OOM path.
                        for start in range(0,len(rot),4):
                            chunk=torch.cat((rot[start:start+4],trans[start:start+4]),dim=1)
                            matrices=_se3_exp(chunk)@initial
                            rendered=pou._forward_from_lattice(matrices,lattice) if spectral else drr(RigidTransform(matrices),n_points=500)
                            loss=image_scores(rendered)
                            loss.sum().backward()
                        optimizer.step()
                    theta=torch.cat((rot,trans),dim=1)
                    with torch.no_grad():
                        scores=[]
                        for chunk in theta.split(4):
                            matrices=_se3_exp(chunk)@initial
                            rendered=pou._forward_from_lattice(matrices,lattice) if spectral else drr(RigidTransform(matrices),n_points=500)
                            scores.extend(image_scores(rendered).tolist())
                    return theta.detach(),torch.tensor(scores,device=device)
                for method in (f'spatial-C{args.candidates}','fourier-screen-K4','random-screened-K4','random-K4'):
                    record=dict(initializer_arm=row['initializer_arm'],view=view,method=method,
                        initial_matrix=row['initial_matrix'],initial_mtre_mm=row['initial_mtre_mm'],fourier_setup_s=0.)
                    attempt_started=time.perf_counter();torch.cuda.reset_peak_memory_stats()
                    try:
                        if method=='fourier-screen-K4':
                            sync();setup_start=time.perf_counter()
                            pou=PerspectiveSlabFVR.from_diffdrr_subject(subject,grid_blocks=(4,4,4),block_res=64,use_triton=True).to(device)
                            lattice=pou.cache_diffdrr_geometry(drr,(H,W));sync()
                            record['fourier_setup_s']=time.perf_counter()-setup_start
                            shared_setup=record['fourier_setup_s'];gate_started=time.perf_counter()
                            ff=lambda matrix:pou._forward_from_lattice(matrix,lattice)
                            sf=lambda matrix:drr(RigidTransform(matrix),n_points=500)
                            cmp=compare_gradient_directions(ff,sf,initial,target,loss_image)
                            fd=verify_pose_derivatives(ff,initial,target,loss_image,eps_rot=.002,eps_trans=.2)
                            gate=dict(rotation_cosine=cmp['cosine_rotation'],translation_cosine=cmp['cosine_translation'],
                                finite=all(math.isfinite(x) for x in cmp['grad_fourier']+cmp['grad_spatial'])
                                    and fd['cosine_similarity']>=.99 and fd['max_relative_error']<=.25)
                            record['spectral_gate']=json_safe(dict(gate=gate,alignment=cmp,finite_difference=fd))
                            record['spectral_gate_s']=time.perf_counter()-gate_started
                            if not qualifies([gate]):raise ValueError('Refinement renderer failed per-attempt derivative gate')
                        sync();start=time.perf_counter()
                        if method.startswith('spatial-C'):theta,scores=optimize(seeds,50,False)
                        elif method=='fourier-screen-K4':
                            screened_pool,screened_scores=optimize(seeds,15,True);sync()
                            if not torch.isfinite(screened_pool).all() or not torch.isfinite(screened_scores).all():
                                screened_pool=None
                                raise ValueError('Nonfinite common Fourier-screen pool')
                            screened_time=time.perf_counter()-start
                            pool_data=dict(theta=screened_pool.cpu().tolist(),scores=screened_scores.cpu().tolist())
                            write_new(out/f"screened-{row['initializer_arm']}-{view}.json",pool_data)
                            theta,scores=optimize(screened_pool[screened_scores.topk(4,largest=False).indices],35,False)
                        elif method=='random-screened-K4':
                            if screened_pool is None:raise ValueError('Common Fourier-screen pool unavailable')
                            indices=torch.randperm(args.candidates,generator=torch.Generator().manual_seed(args.seed+int(view)))[:4]
                            theta,scores=optimize(screened_pool[indices],35,False)
                            record.update(shared_screen_s=screened_time,
                                shared_fourier_setup_s=shared_setup,
                                shared_pool=f"screened-{row['initializer_arm']}-{view}.json")
                        else:
                            indices=torch.randperm(args.candidates,generator=torch.Generator().manual_seed(args.seed+int(view)))[:4]
                            theta,scores=optimize(seeds[indices],35,False)
                        sync();elapsed=time.perf_counter()-start
                        if not torch.isfinite(scores).all() or not torch.isfinite(theta).all():
                            raise ValueError('Nonfinite candidate state or selection score')
                        best=int(scores.argmin().item())
                        final=RigidTransform(_se3_exp(theta[best:best+1])@initial)
                        error=float(compute_mtre_batch(final,gt,fids).item())
                        record.update(status='ok' if math.isfinite(error) else 'nonfinite',final_mtre_mm=error if math.isfinite(error) else None,
                            search_s=elapsed,comparison_search_s=elapsed+(screened_time if method=='random-screened-K4' else 0.),
                            final_matrix=final.matrix.cpu().tolist() if math.isfinite(error) else None)
                    except (RuntimeError,ValueError) as exc:
                        record.update(status='failed',error=f'{type(exc).__name__}: {exc}')
                    record=json_safe(record)
                    record.update(attempt_wall_s=time.perf_counter()-attempt_started,
                        peak_allocated_bytes=torch.cuda.max_memory_allocated())
                    results.append(record);journal.write(json.dumps(record,allow_nan=False)+'\n');journal.flush()
                    pou=lattice=None
                    torch.cuda.empty_cache()
                del pou,drr;torch.cuda.empty_cache()
        write_new(out/'refinement-summary.json',results);return dict(attempts=len(results))
    stages=run_stages([('refinement',refine)],out/'refinement-stage')
    refinements=json.loads((out/'refinement-summary.json').read_text()) if (out/'refinement-summary.json').exists() else []
    expected=len(trained)*len(views)*4
    status=pipeline_status(training,refinements,expected)
    write_new(out/'terminal.json',dict(status=status,training=training,refinement=stages,
        execution_status='all_attempts_recorded' if expected>0 and len(refinements)==expected and all(t['status']=='complete' for t in training) else 'partial',
        local_geometry_qualification=q['status'],expected_refinement_attempts=expected,
        finite_refinement_attempts=sum(r['status']=='ok' for r in refinements),
        below_2mm=sum(r.get('final_mtre_mm',float('inf')) is not None and r.get('final_mtre_mm',float('inf'))<2 for r in refinements),
        complete_pipeline='refinement-summary.json' if status=='complete' else None))
    if status!='complete':raise SystemExit('Pipeline has incomplete or failed attempts; every retained artifact remains available')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',choices=('deepfluoro','femur'),required=True)
    p.add_argument('--data-root',type=Path,required=True);p.add_argument('--upstream',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--mask',type=Path)
    p.add_argument('--foundation',type=Path);p.add_argument('--warp',type=Path)
    p.add_argument('--steps',type=int,default=1000);p.add_argument('--seed',type=int,default=20261202)
    p.add_argument('--candidates',type=int,choices=(16,64),default=16)
    p.add_argument('--timeout-s',type=int,default=1200)
    p.add_argument('--worker',action='store_true');p.add_argument('--resource-gated',action='store_true')
    args=p.parse_args();require_release(args.worker,args.resource_gated,sys.stdin.buffer)
    if bool(args.foundation)!=bool(args.warp):raise ValueError('Foundation checkpoint and pinned CT warp must be supplied together')
    if not 8<=args.steps<=4000:raise ValueError('Bounded pilot requires 8..4000 steps')
    if not 1200<=args.timeout_s<=7200:raise ValueError('Bounded job timeout requires1200..7200 seconds')
    if args.worker:run_case(args);return
    from experiments.process_resources import run_profiled
    args.output.parent.mkdir(parents=True,exist_ok=True)
    cmd=[sys.executable,'-m','experiments.exp39_qualified_pipeline',*sys.argv[1:],'--worker','--resource-gated']
    with args.output.with_suffix('.log').open('x') as log:
        profile=run_profiled(cmd,args.output.with_suffix('.resources.json'),gpu_required=True,stdout=log,
            env=dict(os.environ),gpu_index=0,timeout_s=args.timeout_s)
    if profile['status']!='ok' or profile['returncode']!=0:raise SystemExit('Qualified pilot incomplete; artifacts retained')


if __name__=='__main__':main()
