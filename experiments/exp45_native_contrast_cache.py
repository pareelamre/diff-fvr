"""Measure exact two-basis preprocessing inside the pinned native XVR trainer."""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import random
import statistics
import subprocess
import time

from experiments.learning_protocol import (use_upstream,verify_upstream_modules,verify_development_inputs,
    verify_warp,safe_foundation_checkpoint,write_new,json_safe,DEVELOPMENT_VIEWS)
from experiments.native_density_cache import NativeDensityCache,density_patch,byte_equal
from experiments.native_cache_protocol import execution_identity
from experiments.native_reproducibility import study_mode,assert_runtime,capture_warnings,check_update,render_validation
from experiments.learning_input_augmentation import require_disjoint


def _run(args,warning_counts,state):
    study_mode(args.study)
    import numpy as np
    import torch
    from diffdrr.data import transform_hu_to_density as native_density
    from diffdrr.pose import RigidTransform
    from experiments.exp36_xvr_learning import PROFILES,sample_xvr_poses,compute_mtre_batch,compute_pose_errors
    from experiments.exp32_reviewer_rebuttal_gpu import _se3_exp
    upstream=use_upstream(args.upstream)
    import xvr.model.trainer as module
    from xvr.model.inference import predict_pose,_correct_pose
    from xvr.io import read_xray
    verify_upstream_modules(upstream)
    verify_development_inputs(args.data_root,args.dataset,'subject01',DEVELOPMENT_VIEWS[args.dataset])
    verify_warp(args.warp,args.dataset)
    root=Path(__file__).resolve().parents[1]
    identity=execution_identity(root,args.study);source_files=identity['files']
    if args.steps:
        if args.qualification is None:raise ValueError('Training requires fixed-source qualification')
        qualification=json.loads(args.qualification.read_text())
        if not qualification['passed'] or qualification['identity']!=identity or qualification['dataset']!=args.dataset:
            raise ValueError('Invalid or source-mismatched qualification')
    if args.steps==500:
        if args.continuation is None:raise ValueError('Main training requires the complete integration cost decision')
        decision=json.loads(args.continuation.read_text())
        if not decision['approved'] or decision['identity']!=identity or decision['estimated_total_s']>7200:
            raise ValueError('Main run was not approved by source-matched technical/cost checks')
    args.output.mkdir(parents=True,exist_ok=False);state["owns_output"]=True
    safe=args.output/'safe-foundation.pt';safe_foundation_checkpoint(args.foundation,safe)
    from experiments.learning_protocol import FOUNDATION_SHA256,WARP_SHA256,CATALOG_LF_SHA256
    input_identity=dict(dataset=args.dataset,subject='subject01',catalog_sha256=CATALOG_LF_SHA256,foundation_sha256=FOUNDATION_SHA256,warp_sha256=WARP_SHA256[args.dataset],upstream_commit=upstream['commit'],upstream_source_sha256=upstream['source_sha256'])
    folder=args.data_root/args.dataset/'subject01';profile=PROFILES[args.dataset]
    def sync():torch.cuda.synchronize()
    def seed():
        torch.manual_seed(args.seed);np.random.seed(args.seed);random.seed(args.seed)
    def tensor_sha(t):return hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
    def model_sha(model):
        h=hashlib.sha256()
        for key,value in sorted(model.state_dict().items()):h.update(key.encode());h.update(value.detach().cpu().numpy().tobytes())
        return h.hexdigest()
    def rng_sha():
        h=hashlib.sha256(repr(random.getstate()).encode()+repr(np.random.get_state()).encode()+torch.random.get_rng_state().numpy().tobytes())
        for t in torch.cuda.get_rng_state_all():h.update(t.cpu().numpy().tobytes())
        return h.hexdigest()
    seed();sync();begin=time.perf_counter();torch.cuda.reset_peak_memory_stats()
    config=dict(volpath=str(folder/'volume.nii.gz'),maskpath=None,outpath=str(args.output),
        model_name='resnet34',pretrained=False,norm_layer='groupnorm',orientation='AP',reverse_x_axis=False,
        lr=.001,batch_size=16,n_total_itrs=max(8,args.steps),n_warmup_itrs=10 if args.steps==500 else 4,
        n_grad_accum_itrs=1,n_samples=500,num_workers=0,ckptpath=str(safe),warp=str(args.warp),
        weight_ncc=1.,weight_geo=.01,weight_dice=0.,weight_haus=0.,p_augmentation=.333)
    for k in ('alphamin','alphamax','betamin','betamax','gammamin','gammamax','txmin','txmax','tymin','tymax','tzmin','tzmax','sdd','height','delx'):config[k]=profile[k]
    trainer=module.Trainer(**config);assert_runtime(identity['reproducibility']);trainer.lossfn=getattr(trainer.lossfn,'_orig_mod',trainer.lossfn)
    volume,_,world2grid,offset=trainer.load(None,torch.float32,torch.device('cuda'))
    fids=torch.load(folder/'fiducials.pt',weights_only=True,map_location='cpu').float().cuda()
    generator=torch.Generator().manual_seed(args.seed+999)
    poses=sample_xvr_poses(profile,32,generator).cuda().compose(offset)
    native_render=trainer.render_samples
    validation_batch=8 if args.study=='native-reproducibility' else 32
    def validation_render(density,selected):
        return render_validation(native_render,density,None,world2grid,selected,validation_batch)
    with torch.no_grad():val_image,val_mask,keep=validation_render(native_density(volume,2.5),poses)
    if not keep.any():raise ValueError('No visible synthetic validation poses')
    cache=None;cache_setup=0.
    if args.arm=='cached' or args.steps==0:
        sync();start=time.perf_counter();cache=NativeDensityCache(volume);sync();cache_setup=time.perf_counter()-start
    protocol=dict(schema='DFVR-NATIVE-CONTRAST-CACHE-1',dataset=args.dataset,subject='subject01',seed=args.seed,
        steps=args.steps,arm=args.arm,validation_render_batch=validation_batch,study=args.study,input_identity=input_identity,config=config,upstream=upstream,source_files=source_files,identity=identity,
        snapshot_commit=subprocess.check_output(['git','-C',str(root),'rev-parse','HEAD'],text=True).strip(),
        packages={n:importlib.metadata.version(n) for n in ('torch','diffdrr','numpy','timm')},cuda=torch.version.cuda,
        initial_model_sha256=model_sha(trainer.model),validation_pose_sha256=tensor_sha(poses.matrix),
        validation_image_sha256=tensor_sha(val_image),validation_poses=poses.matrix.cpu().tolist(),visible=keep.cpu().tolist(),
        cache_setup_s=cache_setup,cache_bytes=cache.b0.nbytes+cache.b1.nbytes if cache else 0,
        limits=['exposed development subject01','not a Fourier projector replacement','resource-adapted native training, not published-XVR reproduction','Eager native loss in both arms to exclude loss-compiler setup from this bounded run'])
    write_new(args.output/'protocol.json',protocol)
    if args.steps==0:
        contrasts=[1.,2.5,5.,7.125,10.,*torch.rand(32,generator=torch.Generator().manual_seed(191)).mul(9).add(1).tolist()]
        equality=[]
        for c in contrasts:equality.append(bool(byte_equal(native_density(volume,c),cache(volume,c))))
        with torch.no_grad():
            cached_image,cached_mask,cached_keep=validation_render(cache(volume,2.5),poses)
            repeated_image,repeated_mask,repeated_keep=validation_render(native_density(volume,2.5),poses)
            chunk_control=render_validation(native_render,native_density(volume,2.5),None,world2grid,RigidTransform(poses.matrix[:8]),4)
            chunk_equal=all(byte_equal(a[:8],b) for a,b in zip((val_image,val_mask,keep),chunk_control))
        image_equal=bool(byte_equal(cached_image,val_image))
        def image_error(image):
            return dict(relative_l2=float((image-val_image).norm()/val_image.norm().clamp_min(1e-12)),max_abs=float((image-val_image).abs().max()))
        cached_error=image_error(cached_image);repeat_error=image_error(repeated_image)
        gradients=[];losses=[];predicted=[]
        index=int(torch.nonzero(keep)[0]);base=poses.matrix[index:index+1].detach().clone();base[:,0,3]+=5.
        for density in (native_density(volume,2.5),cache(volume,2.5)):
            theta=torch.zeros(1,6,device='cuda',requires_grad=True)
            pred=RigidTransform(_se3_exp(theta)@base);image,mask,retained=native_render(density,None,world2grid,pred)
            metrics=trainer.lossfn(trainer.transforms(val_image[index:index+1]),val_mask[index:index+1],
                RigidTransform(poses.matrix[index:index+1]),trainer.transforms(image),mask,pred)
            loss=(metrics.loss*keep[index:index+1]).sum()/keep[index:index+1].sum().clamp_min(1)
            gradients.append(torch.autograd.grad(loss,theta)[0].detach())
            losses.append(float(loss));predicted.append((image.detach(),mask.detach(),retained.detach()))
        prediction_equal=all(byte_equal(a,b) for a,b in zip(*predicted))
        prediction_error=float((predicted[0][0]-predicted[1][0]).norm()/predicted[0][0].norm().clamp_min(1e-12))
        masks_equal=byte_equal(cached_mask,val_mask) and byte_equal(cached_keep,keep) and byte_equal(repeated_mask,val_mask) and byte_equal(repeated_keep,keep) and all(byte_equal(a,b) for a,b in zip(predicted[0][1:],predicted[1][1:]))
        relative=float((gradients[0]-gradients[1]).norm()/gradients[0].norm().clamp_min(1e-12))
        cosine=float(torch.nn.functional.cosine_similarity(gradients[0],gradients[1]).item())
        timings={'native':[],'cached':[]}
        for name,fn in [('native',native_density),('cached',cache)]:
            for c in contrasts[:5]:fn(volume,c)
        for round_id in range(3):
            for c in contrasts:
                for name in (('native','cached') if round_id%2==0 else ('cached','native')):
                    sync();start=time.perf_counter();value=(native_density if name=='native' else cache)(volume,c);sync()
                    timings[name].append(time.perf_counter()-start);del value
        native_median=statistics.median(timings['native']);cached_median=statistics.median(timings['cached'])
        assert_runtime(identity['reproducibility'])
        result=dict(phase='qualification',arm=args.arm,seed=args.seed,steps=0,validation_chunk_bitwise_equal=chunk_equal,validation_render_batch=validation_batch,input_identity=input_identity,runtime_end=assert_runtime(identity['reproducibility']),warnings=dict(warning_counts),passed=all(equality) and masks_equal and cached_error['relative_l2']<=1e-6 and repeat_error['relative_l2']<=1e-6 and prediction_error<=1e-6 and abs(losses[0]-losses[1])<=1e-6 and relative<=1e-4 and cosine>=.99999,
            dataset=args.dataset,source_files=source_files,identity=identity,contrasts=contrasts,density_bitwise_equal=equality,
            image_bitwise_equal=image_equal,native_repeat_image_bitwise_equal=bool(byte_equal(repeated_image,val_image)),
            gradient_bitwise_equal=bool(byte_equal(gradients[0],gradients[1])),gradient_relative_error=relative,gradient_cosine=cosine,
            full_losses=losses,prediction_mask_visibility_bitwise_equal=prediction_equal,
            cached_image_error=cached_error,native_repeat_image_error=repeat_error,prediction_image_relative_l2=prediction_error,masks_visibility_equal=masks_equal,
            native_gradient=gradients[0].cpu().tolist(),cached_gradient=gradients[1].cpu().tolist(),timings=timings,
            preprocessing_speedup=native_median/cached_median,cache_setup_s=cache_setup,
            break_even_updates=cache_setup/(native_median-cached_median) if native_median>cached_median else None)
        write_new(args.output/'qualification.json',json_safe(result));return
    observed={};counts=dict(target=0,prediction=0,model=0);stream=[];pose_stream=[]
    def capture(tmp,seg,w2g,pose):
        result=native_render(tmp,seg,w2g,pose)
        if not torch.is_grad_enabled():
            observed.update(target=result[0].detach(),keep=result[2].detach(),pose=pose.matrix.detach());counts['target']+=1
        else:
            if not result[0].requires_grad:raise ValueError('Native predicted image gradient path lost')
            counts['prediction']+=1
        return result
    trainer.render_samples=capture
    def input_hook(model,inputs):
        if model.training:observed['input']=inputs[0].detach();counts['model']+=1
    hook=trainer.model.register_forward_pre_hook(input_hook)
    density_calls=[]
    def density(volume_arg,c):
        density_calls.append(float(c));return (native_density if args.arm=='native' else cache)(volume_arg,c)
    validation_times=[]
    def validate():
        sync();start=time.perf_counter()
        trainer.model.eval()
        with torch.no_grad():
            pred=trainer.model(trainer.transforms(val_image))
            if trainer.reframe is not None:pred=pred.compose(trainer.reframe)
            errors=compute_mtre_batch(pred,poses,fids);rot,trans=compute_pose_errors(pred,poses)
        trainer.model.train()
        sync();validation_times.append(time.perf_counter()-start)
        return dict(mtre_mm=errors.cpu().tolist(),median_mtre_mm=float(errors[keep].median()),rotation_deg=rot.cpu().tolist(),translation_mm=trans.cpu().tolist())
    sync();setup=time.perf_counter()-begin;history=[dict(step=0,validation=validate())];seed();times=[]
    volume_sha=tensor_sha(volume)
    sync();loop_start=time.perf_counter()
    try:
      with density_patch(module,density),(args.output/'training.jsonl').open('x') as journal:
        for step in range(args.steps):
            write_new(args.output/f'update-{step+1:04d}-started.json',dict(step=step+1))
            observed.clear();before=counts.copy();density_before=len(density_calls);assert_runtime(identity['reproducibility'])
            sync();start=time.perf_counter();log,_,_=trainer.step(step,None);sync();times.append(time.perf_counter()-start)
            assert_runtime(identity['reproducibility']);check_update(before,counts,observed,density_before,len(density_calls))
            row=dict(step=step+1,seconds=times[-1],metrics={k:float(v) for k,v in log.items()})
            journal.write(json.dumps(json_safe(row),allow_nan=False)+'\n');journal.flush()
            if not all(np.isfinite(v) for v in row['metrics'].values()):raise ValueError('Nonfinite update retained in journal')
            require_disjoint(observed['pose'],poses.matrix)
            h=hashlib.sha256()
            for name in ('pose','target','keep','input'):h.update(bytes.fromhex(tensor_sha(observed[name])))
            h.update(repr(density_calls[-1]).encode());stream.append(h.hexdigest())
            pose_stream.append(hashlib.sha256(bytes.fromhex(tensor_sha(observed['pose']))+repr(density_calls[-1]).encode()).hexdigest())
            if step+1 in (args.steps,100,250):
                entry=dict(step=step+1,validation=validate());history.append(entry)
                with (args.output/'validation.jsonl').open('a') as f:f.write(json.dumps(entry)+'\n')
            if step==0 or (step+1)%100==0 or step+1==args.steps:print(args.dataset,args.arm,args.seed,step+1,log,flush=True)
    finally:
        hook.remove();trainer.render_samples=native_render
    sync();training_loop=time.perf_counter()-loop_start
    if any(v!=args.steps for v in counts.values()) or len(density_calls)!=args.steps:raise ValueError('Incomplete native/cache dispatch counts')
    final_rng=rng_sha();final_model=model_sha(trainer.model)
    checkpoint=args.output/'checkpoint.pt';torch.save(dict(model_state_dict=trainer.model.state_dict(),config=trainer.config,seed=args.seed),checkpoint)
    trainer.model.eval();acquired=[]
    for view in DEVELOPMENT_VIEWS[args.dataset]:
        write_new(args.output/('acquired-'+view+'-started.json'),dict(view=view))
        image,intr,_=read_xray(folder/'xrays'/f'{view}.dcm',crop=profile['crop'],subtract_background=args.dataset=='femur',linearize=True)
        pred=predict_pose(trainer.model,trainer.config,image.cpu(),**intr)
        pred=_correct_pose(pred,str(args.warp),str(folder/'volume.nii.gz'),invert=False)
        gt=RigidTransform(torch.load(folder/'xrays'/f'{view}.pt',weights_only=True,map_location='cpu')['pose'].float().cuda())
        rotation,translation=compute_pose_errors(pred,gt)
        row=dict(view=view,matrix=pred.matrix.detach().cpu().tolist(),mtre_mm=float(compute_mtre_batch(pred,gt,fids).item()),rotation_deg=float(rotation.item()),translation_mm=float(translation.item()));acquired.append(row)
        with (args.output/'acquired.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
    write_new(args.output/'summary.json',dict(phase='integration' if args.steps==8 else 'main',dataset=args.dataset,arm=args.arm,seed=args.seed,steps=args.steps,input_identity=input_identity,
        validation_render_batch=validation_batch,validation_visible=protocol['visible'],runtime_end=assert_runtime(identity['reproducibility']),warnings=dict(warning_counts),source_files=source_files,identity=identity,initial_model_sha256=protocol['initial_model_sha256'],final_model_sha256=final_model,
        target_input_stream_sha256=hashlib.sha256(''.join(stream).encode()).hexdigest(),final_rng_sha256=final_rng,
        pose_contrast_stream_sha256=hashlib.sha256(''.join(pose_stream).encode()).hexdigest(),volume_sha256=volume_sha,
        validation_image_sha256=protocol['validation_image_sha256'],checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        validation_pose_sha256=protocol['validation_pose_sha256'],training_loop_s=training_loop,max_validation_s=max(validation_times),
        setup_s=setup,cache_setup_s=cache_setup,training_s=sum(times),median_step_s=statistics.median(times),
        whole_job_s=time.perf_counter()-begin,peak_allocated_bytes=torch.cuda.max_memory_allocated(),counts=counts,
        density_calls=len(density_calls),cache_calls=cache.calls if cache else 0,history=history,acquired=acquired,
        acquired_median_mtre_mm=statistics.median(r['mtre_mm'] for r in acquired),
        timing_scope='No added barriers inside density conversion. Synchronized step sums include passive render/model observers; overlap checks, hashes and journals are outside steps. Training-loop wall includes all observers, checks, journals and in-loop validation; external profiler includes all startup/evaluation/exports.'))


def run(args):
    state={}
    with capture_warnings() as counts:
        try:return _run(args,counts,state)
        finally:
            if state.get('owns_output'):write_new(args.output/'runtime-warnings.json',dict(counts))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--study',choices=['contrast-cache','native-reproducibility'],required=True)
    p.add_argument('--dataset',choices=['deepfluoro','femur'],required=True)
    p.add_argument('--arm',choices=['native','cached'],required=True)
    p.add_argument('--steps',type=int,choices=[0,8,500],required=True)
    p.add_argument('--seed',type=int,choices=[20261203,20261204],default=20261203)
    for name in ('data-root','upstream','foundation','warp','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--qualification',type=Path);p.add_argument('--continuation',type=Path)
    run(p.parse_args())
