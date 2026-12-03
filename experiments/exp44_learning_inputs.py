"""Paired development training: Fourier input diversity, native spatial loss."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import time
import subprocess
import importlib.metadata

from experiments.learning_protocol import (use_upstream,verify_upstream_modules,
    verify_development_inputs,verify_warp,safe_foundation_checkpoint,write_new,
    NativeRenderAdapter,DEVELOPMENT_VIEWS,run_stages,make_training_drr,json_safe)
from experiments.learning_input_augmentation import FourierInputAugmentation,require_disjoint


def run(args):
    import numpy as np
    import torch
    from diffdrr.data import read
    from diffdrr.pose import RigidTransform
    from experiments.exp36_xvr_learning import PROFILES,sample_xvr_poses,make_offset,compute_mtre_batch,compute_pose_errors
    from src.fvr.xvr_learning import ContrastDecomposedPoUFVR
    upstream=use_upstream(args.upstream)
    from xvr.model.trainer import Trainer
    from xvr.model.inference import predict_pose,_correct_pose
    from xvr.io import read_xray
    verify_upstream_modules(upstream)
    verify_development_inputs(args.data_root,args.dataset,'subject01',DEVELOPMENT_VIEWS[args.dataset])
    verify_warp(args.warp,args.dataset)
    root=Path(__file__).resolve().parents[1]
    source_files={str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest()
        for p in [Path(__file__),root/'experiments/learning_input_augmentation.py',root/'experiments/learning_protocol.py',*sorted((root/'src/fvr').glob('*.py'))]}
    main_gate=None
    if args.steps==100:
        if args.integration_root is None:raise ValueError('Main run requires complete two-dataset integration evidence')
        estimates=[];identities=[]
        for dataset in ('deepfluoro','femur'):
            base=args.integration_root/dataset
            terminal=json.loads((base/'terminal.json').read_text())
            protocol=json.loads((base/'protocol.json').read_text())
            resources=json.loads((args.integration_root/(dataset+'-resources.json')).read_text())
            if terminal['status']!='complete' or protocol['steps']!=8 or protocol['seed']!=args.seed or protocol['source_files']!=source_files:
                raise ValueError('Integration did not pass with this source, seed and roster')
            if resources['status']!='ok' or resources['returncode']!=0:raise ValueError('Invalid integration telemetry')
            identities.append(resources['gpu_identity']['uuid'])
            for arm in ('native','mixed'):
                summary=json.loads((base/arm/'summary.json').read_text())
                estimates.append(1.5*(summary['setup_s']+12.5*summary['training_s']+4*summary['evaluation_s']))
        main_gate=dict(estimated_total_s=sum(estimates),budget_s=7200,rule='1.5x(setup + 100/8 training + 4x evaluation), both arms and both datasets',integration_root=str(args.integration_root))
        if len(set(identities))!=1 or main_gate['estimated_total_s']>7200:raise ValueError('Main schedule exceeds cost budget or mixed-GPU integration')
    args.output.mkdir(parents=True,exist_ok=False)
    if main_gate:write_new(args.output/'main-gate.json',main_gate)
    safe=args.output/'safe-foundation.pt';safe_foundation_checkpoint(args.foundation,safe)
    folder=args.data_root/args.dataset/'subject01';profile=PROFILES[args.dataset]
    fids=torch.load(folder/'fiducials.pt',weights_only=True,map_location='cpu').float().cuda()
    subject=read(str(folder/'volume.nii.gz'),orientation='AP')
    shared={};results=[]
    def sync():torch.cuda.synchronize()
    def seed():
        torch.manual_seed(args.seed);np.random.seed(args.seed);random.seed(args.seed)
    def state_sha(state):
        h=hashlib.sha256()
        for key,value in sorted(state.items()):h.update(key.encode());h.update(value.detach().cpu().numpy().tobytes())
        return h.hexdigest()
    def rng_sha():
        h=hashlib.sha256(repr(random.getstate()).encode()+repr(np.random.get_state()).encode())
        h.update(torch.random.get_rng_state().numpy().tobytes())
        for state in torch.cuda.get_rng_state_all():h.update(state.cpu().numpy().tobytes())
        return h.hexdigest()
    config=dict(volpath=str(folder/'volume.nii.gz'),maskpath=None,model_name='resnet34',
        pretrained=False,norm_layer='groupnorm',orientation='AP',reverse_x_axis=False,
        lr=.001,batch_size=16,n_total_itrs=args.steps,n_warmup_itrs=min(10,max(4,args.steps//10)),
        n_grad_accum_itrs=1,n_samples=500,num_workers=0,ckptpath=str(safe),warp=str(args.warp),
        weight_ncc=1.,weight_geo=.01,weight_dice=0.,weight_haus=0.,p_augmentation=.333)
    for k in ('alphamin','alphamax','betamin','betamax','gammamin','gammamax','txmin','txmax','tymin','tymax','tzmin','tzmax','sdd','height','delx'):config[k]=profile[k]
    write_new(args.output/'protocol.json',dict(schema='DFVR-LEARNING-INPUTS-1',dataset=args.dataset,
        seed=args.seed,steps=args.steps,config=config,upstream=upstream,development_only=True,
        source_files=source_files,snapshot_commit=subprocess.check_output(['git','-C',str(root),'rev-parse','HEAD'],text=True).strip(),
        packages={n:importlib.metadata.version(n) for n in ('torch','triton','diffdrr','numpy','timm')},
        cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(),
        arms=['native','mixed'],fourier=dict(grid=2,block_res=64,spectral_precision='bfloat16',fraction=.5),
        target_policy='Identical spatial targets and pose/contrast streams; only network inputs differ',
        qualification='No Fourier gradient replaces native loss; original failures unchanged'))
    def train(arm):
        if arm=='mixed' and 'targets' not in shared:raise ValueError('Completed native reference required')
        seed();out=args.output/arm;out.mkdir();sync();begin=time.perf_counter();torch.cuda.reset_peak_memory_stats()
        write_new(out/'scheduled-work.json',dict(updates=list(range(1,args.steps+1)),acquired_views=DEVELOPMENT_VIEWS[args.dataset]))
        def event(phase,**detail):
            with (out/'events.jsonl').open('a') as journal:journal.write(json.dumps(dict(phase=phase,**detail))+'\n');journal.flush()
        trainer=Trainer(**dict(config,outpath=str(out)))
        expected=make_training_drr(subject,profile).cuda()
        if not torch.equal(trainer.drr.volume,subject.volume.data.squeeze(0).to(trainer.drr.volume)) or not torch.allclose(trainer.drr.affine.matrix,expected.affine.matrix):
            raise ValueError('Native Trainer and declared profile volume or affine frames differ')
        for key in ('sdd','height','width','delx','dely','x0','y0','reverse_x_axis'):
            if getattr(trainer.drr.detector,key)!=getattr(expected.detector,key):raise ValueError('Native Trainer and declared profile camera differ: '+key)
        del expected
        trainer.lossfn=getattr(trainer.lossfn,'_orig_mod',trainer.lossfn)
        initial=state_sha(trainer.model.state_dict())
        if arm=='native':shared['initial']=initial
        elif initial!=shared['initial']:raise ValueError('Unpaired foundation weights')
        original=trainer.render_samples;distribution=trainer.contrast_distribution;contrast=[None]
        class CaptureContrast:
            def sample(self):
                value=distribution.sample();contrast[0]=value.item();return value
        trainer.contrast_distribution=CaptureContrast()
        fourier=None;fourier_setup=0.;timing=dict(fourier_render_s=0.,native_render_s=0.,paired_dispatch_s=0.,validation_s=0.,inference_s=0.)
        if arm=='mixed':
            sync();fft_start=time.perf_counter()
            fourier=ContrastDecomposedPoUFVR.from_diffdrr_subject(subject,
                grid_blocks=(2,2,2),block_res=64,use_triton=True).cuda()
            fourier.to_precision(torch.bfloat16)
            lattice=fourier.cache_diffdrr_geometry(trainer.drr,128)
            sync();fourier_setup=time.perf_counter()-fft_start
        def render_inputs(matrix):
            before=rng_sha();sync();start=time.perf_counter()
            value=fourier.forward_from_lattice(matrix,lattice,contrast=contrast[0])
            sync();timing['fourier_render_s']+=time.perf_counter()-start
            if rng_sha()!=before:raise ValueError('Fourier rendering consumed global RNG')
            return value
        augment=FourierInputAugmentation(trainer.augmentations,
            render_inputs,enabled=arm=='mixed')
        trainer.augmentations=augment
        native_calls=dict(target=0,prediction=0,model=0,loss=0);latest={};pose_rows=[]
        def capture(tmp,seg,world2grid,pose):
            if not torch.is_grad_enabled():
                require_disjoint(pose.matrix,poses.matrix)
                pose_rows.extend(pose.matrix.detach().cpu().tolist())
                with (out/'training-poses.jsonl').open('a') as journal:journal.write(json.dumps(dict(poses=pose.matrix.detach().cpu().tolist(),contrast=contrast[0]))+'\n');journal.flush()
            sync();start=time.perf_counter()
            result=original(tmp,seg,world2grid,pose)
            sync();timing['native_render_s']+=time.perf_counter()-start
            if not torch.is_grad_enabled():
                augment.record(pose.matrix,result[2]);latest['target']=result[0];native_calls['target']+=1
            else:
                if not result[0].requires_grad:raise ValueError('Native prediction render lost its gradient path')
                latest['prediction']=result[0];native_calls['prediction']+=1
            return result
        adapter=NativeRenderAdapter(capture,None,lambda:contrast[0],retain_samples=arm=='native',
            reference=shared.get('targets') if arm=='mixed' else None)
        def dispatch(*values):
            sync();start=time.perf_counter();native_before=timing['native_render_s']
            result=adapter(*values);sync()
            timing['paired_dispatch_s']+=time.perf_counter()-start-(timing['native_render_s']-native_before)
            return result
        trainer.render_samples=dispatch
        def model_hook(model,inputs):
            if model.training:
                if augment.last_output is None or not torch.allclose(inputs[0],trainer.transforms(augment.last_output),atol=1e-6,rtol=1e-5):
                    raise ValueError('Model did not receive the declared augmented input')
                native_calls['model']+=1
        def loss_hook(loss,inputs):
            with torch.no_grad():
                if not torch.allclose(inputs[0],trainer.transforms(latest['target']),atol=1e-6,rtol=1e-5):raise ValueError('Native target supervision changed')
                if not torch.allclose(inputs[3],trainer.transforms(latest['prediction']),atol=1e-6,rtol=1e-5):raise ValueError('Prediction loss did not use native rendering')
            native_calls['loss']+=1
        model_handle=trainer.model.register_forward_pre_hook(model_hook)
        loss_handle=trainer.lossfn.register_forward_pre_hook(loss_hook)
        generator=torch.Generator().manual_seed(args.seed+999)
        vol,_,world2grid,offset=trainer.load(None,torch.float32,torch.device('cuda'))
        if not torch.allclose(offset.matrix,make_offset(subject,torch.device('cuda')).matrix):raise ValueError('Validation/native isocenter offset mismatch')
        poses=sample_xvr_poses(profile,32,generator).cuda().compose(offset)
        from diffdrr.data import transform_hu_to_density
        with torch.no_grad():val_image,_,keep=original(transform_hu_to_density(vol,2.5),None,world2grid,poses)
        panel=dict(poses=poses.matrix.cpu().tolist(),contrast=2.5,keep=keep.cpu().tolist())
        write_new(out/'validation-panel.json',panel)
        if not keep.any():raise ValueError('Synthetic validation panel has no visible views')
        if arm=='native':shared.update(validation=val_image.cpu().clone(),panel=panel)
        else:
            if panel!=shared['panel'] or not torch.allclose(val_image,shared['validation'].to(val_image),atol=1e-6,rtol=1e-5):raise ValueError('Validation panels differ')
            val_image=shared['validation'].to(val_image)
            with torch.no_grad():fidelity_image=fourier.forward_from_lattice(poses.matrix,lattice,contrast=2.5)
            a=val_image.flatten(1);b=fidelity_image.flatten(1);a=a-a.mean(1,keepdim=True);b=b-b.mean(1,keepdim=True)
            ncc=(a*b).sum(1)/(a.norm(dim=1)*b.norm(dim=1)).clamp_min(1e-12)
            visible=ncc[keep]
            flipped={}
            for name,image in [('flip_x',fidelity_image.flip(-1)),('flip_y',fidelity_image.flip(-2)),('transpose',fidelity_image.transpose(-1,-2))]:
                candidate=image.flatten(1);candidate=candidate-candidate.mean(1,keepdim=True)
                value=(a*candidate).sum(1)/(a.norm(dim=1)*candidate.norm(dim=1)).clamp_min(1e-12)
                flipped[name]=float(value[keep].median())
            gate=dict(ncc=ncc.cpu().tolist(),native_mean=val_image.mean((1,2,3)).cpu().tolist(),fourier_mean=fidelity_image.mean((1,2,3)).cpu().tolist(),
                median_visible_ncc=float(visible.median()),minimum_visible_ncc=float(visible.min()),orientation_controls=flipped,thresholds=dict(median=.75,minimum=.25,orientation_tolerance=.001))
            gate['passed']=bool(torch.isfinite(ncc).all() and visible.median()>=.75 and visible.min()>=.25 and float(visible.median())+.001>=max(flipped.values()))
            write_new(out/'input-fidelity-gate.json',gate)
            if not gate['passed']:raise ValueError('Fourier input fidelity sanity gate failed; no training')
        def validate():
            event('validation-started')
            sync();start=time.perf_counter()
            trainer.model.eval()
            with torch.no_grad():
                pred=trainer.model(trainer.transforms(val_image))
                if trainer.reframe is not None:pred=pred.compose(trainer.reframe)
                errors=compute_mtre_batch(pred,poses,fids).cpu().tolist()
                rotation,translation=compute_pose_errors(pred,poses)
            trainer.model.train()
            sync();timing['validation_s']+=time.perf_counter()-start
            return dict(mtre_mm=errors,median_mtre_mm=float(np.median(np.asarray(errors)[keep.cpu().numpy()])),
                all_pose_median_mtre_mm=float(np.median(errors)),rotation_deg=rotation.cpu().tolist(),translation_mm=translation.cpu().tolist(),visible=keep.cpu().tolist())
        sync();setup=time.perf_counter()-begin;seed();times=[];history=[dict(step=0,validation=validate())]
        with (out/'training.jsonl').open('x') as journal:
            for step in range(args.steps):
                event('update-started',step=step+1)
                sync();start=time.perf_counter();log,_,_=trainer.step(step,None);sync()
                times.append(time.perf_counter()-start)
                row=dict(step=step+1,seconds=times[-1],metrics={k:float(v) for k,v in log.items()})
                journal.write(json.dumps(json_safe(row),allow_nan=False)+'\n');journal.flush()
                if not all(np.isfinite(float(x)) for x in log.values()):raise RuntimeError('Nonfinite native training metrics; update already journaled')
                if (step+1)%25==0 or step+1==args.steps:
                    row['validation']=validate();history.append(row)
                    with (out/'validation.jsonl').open('a') as validation:validation.write(json.dumps(row)+'\n');validation.flush()
                if step==0 or (step+1)%25==0 or step+1==args.steps:print(args.dataset,arm,step+1,log,flush=True)
        final_rng=rng_sha()
        if any(v!=args.steps for v in native_calls.values()):raise RuntimeError('Actual native integration call counts differ')
        write_new(out/'training-poses.json',pose_rows)
        if len(adapter.stream)!=args.steps:raise RuntimeError('Incomplete training sample stream')
        if arm=='native':shared.update(targets=adapter.samples,stream=adapter.stream,rng=final_rng)
        elif adapter.stream!=shared['stream'] or final_rng!=shared['rng']:
            raise RuntimeError('Unpaired sample/contrast/target or final RNG stream')
        checkpoint=out/'checkpoint.pt';torch.save(dict(model_state_dict=trainer.model.state_dict(),config=trainer.config,seed=args.seed),checkpoint)
        model_handle.remove();loss_handle.remove()
        trainer.model.eval();predictions=[];sync();inference_start=time.perf_counter()
        for view in DEVELOPMENT_VIEWS[args.dataset]:
            event('acquired-started',view=view)
            image,intr,_=read_xray(folder/'xrays'/f'{view}.dcm',crop=profile['crop'],subtract_background=args.dataset=='femur',linearize=True)
            pred=predict_pose(trainer.model,trainer.config,image.cpu(),**intr)
            pred=_correct_pose(pred,str(args.warp),str(folder/'volume.nii.gz'),invert=False)
            gt=RigidTransform(torch.load(folder/'xrays'/f'{view}.pt',weights_only=True,map_location='cpu')['pose'].float().cuda())
            predictions.append(dict(view=view,initial_matrix=pred.matrix.detach().cpu().tolist(),mtre_mm=float(compute_mtre_batch(pred,gt,fids).item())))
            with (out/'acquired.jsonl').open('a') as journal:journal.write(json.dumps(predictions[-1])+'\n');journal.flush()
        sync();timing['inference_s']=time.perf_counter()-inference_start
        result=dict(arm=arm,steps=args.steps,setup_s=setup,training_s=sum(times),median_step_s=float(np.median(times)),
            whole_arm_s=time.perf_counter()-begin,peak_allocated_bytes=torch.cuda.max_memory_allocated(),
            initial_model_sha256=initial,target_stream_sha256=hashlib.sha256(''.join(adapter.stream).encode()).hexdigest(),
            final_rng_sha256=final_rng,checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
            fourier_selected_inputs=augment.selected,fourier_selected_kept=augment.selected_kept,target_max_roundoff=adapter.max_target_roundoff,
            integration_call_counts=native_calls,source_files=source_files,fourier_setup_s=fourier_setup,timings=timing,
            evaluation_s=timing['validation_s']+timing['inference_s'],timing_scope='Overhead-inclusive: explicit synchronization, target replay, hashes and integration assertions; not pure renderer throughput',
            history=history,acquired=predictions,acquired_median_mtre_mm=float(np.median([p['mtre_mm'] for p in predictions])),
            limits=['one development specimen per anatomy','single seed','no Fourier loss replacement','no generalization claim'])
        write_new(out/'summary.json',result)
        del trainer,adapter,fourier
        import gc
        gc.collect();torch.cuda.empty_cache()
        return result
    for arm in ('native','mixed'):
        rows=run_stages([(arm,lambda arm=arm:train(arm))],args.output/(arm+'-stage'));results.extend(rows)
        accounting_folder=args.output/arm
        def journal_rows(name):
            path=accounting_folder/name;return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
        updates=journal_rows('training.jsonl');acquired=journal_rows('acquired.jsonl');events=journal_rows('events.jsonl')
        write_new(args.output/(arm+'-accounting.json'),dict(stage_status=rows[0]['status'],
            returned_updates=[r['step'] for r in updates],unreturned_updates=list(range(len(updates)+1,args.steps+1)),
            completed_views=[r['view'] for r in acquired],uncompleted_views=[v for v in DEVELOPMENT_VIEWS[args.dataset] if v not in {r['view'] for r in acquired}],
            last_event=events[-1] if events else None,limits='A failed Trainer.step call may have partially updated before raising; returned update rows are not inferred'))
        import gc
        gc.collect();torch.cuda.empty_cache()
    write_new(args.output/'terminal.json',dict(status='complete' if all(r['status']=='complete' for r in results) else 'incomplete',arms=results))
    if not all(r['status']=='complete' for r in results):raise SystemExit(1)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',choices=['deepfluoro','femur'],required=True)
    for name in ('data-root','upstream','foundation','warp','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--steps',type=int,choices=[8,100],required=True)
    p.add_argument('--seed',type=int,default=20261203)
    p.add_argument('--integration-root',type=Path)
    run(p.parse_args())
