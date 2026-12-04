"""Independent FD-convergence confirmation on new synthetic poses; no training."""
import argparse
from contextlib import ExitStack
import hashlib
import json
import math
from pathlib import Path
import time
from experiments.learning_protocol import write_new,json_safe
from experiments.fourier_frequency import blur_image,configure_threads
from experiments.derivative_resolution import roster,summarize_band,bind_row,sample_derivatives,calibration,SIGMAS
from experiments.derivative_resolution_execution import observe_backward
from experiments.native_reproducibility import capture_warnings,assert_runtime


def run(args):
    args.output.mkdir(parents=True,exist_ok=False)
    planned=roster();rows=[];metadata={};started=time.perf_counter()
    write_new(args.output/'planned.json',planned)
    with capture_warnings() as warnings,(args.output/'trials.jsonl').open('x') as journal:
        def record(identity,evaluate):
            begin=time.perf_counter()
            try:value=dict(identity,status='complete',**evaluate())
            except Exception as exc:  # aqg: top-level boundary - every probe failure retained
                value=dict(identity,status='failed',failure_code=type(exc).__name__,error=type(exc).__name__+': '+str(exc))
            value['probe_wall_s']=time.perf_counter()-begin
            value=json_safe(value)
            if value['status']=='complete':
                value=bind_row(value,rows)
            rows.append(value);journal.write(json.dumps(value,allow_nan=False)+'\n');journal.flush()
            print('PROBE',args.dataset,identity,value['status'],'FD',value.get('derivative_check',{}).get('state'),flush=True)
        try:
            import torch
            from diffdrr.data import read,transform_hu_to_density
            from diffdrr.pose import RigidTransform,convert
            from experiments.exp36_xvr_learning import PROFILES,sample_xvr_poses,make_offset
            from experiments.learning_protocol import (use_upstream,verify_upstream_modules,verify_development_inputs,
                DEVELOPMENT_VIEWS,make_training_drr,native_image_loss)
            from experiments.native_cache_protocol import execution_identity
            from experiments.fourier_frequency_inputs import input_receipt,upstream_receipt
            from experiments.exp42_derivative_controls import observe_backend
            from experiments.validation_protocol import PERTURBATIONS
            from src.fvr.xvr_learning import ContrastDecomposedPoUFVR,render_xvr_spatial,compare_gradient_directions,_se3_exp_single
            root=Path(__file__).resolve().parents[1];configure_threads();identity=execution_identity(root,'fourier-resolution')
            upstream=use_upstream(args.upstream)
            from xvr.register.losses import GradientMultiscaleNormalizedCrossCorrelation2d
            from xvr.utils import XrayTransforms
            verify_upstream_modules(upstream)
            metadata.update(identity=identity,upstream=upstream,upstream_identity=upstream_receipt(upstream),input_identity=input_receipt(args.data_root,args.dataset),dataset=args.dataset,
                protocol_sha256=hashlib.sha256((root/'docs/plans/2026-12-04-fourier-resolution.md').read_bytes()).hexdigest())
            device=torch.device('cuda');profile=PROFILES[args.dataset]
            from uuid import UUID
            metadata['cuda_uuid']='GPU-'+str(UUID(str(torch.cuda.get_device_properties(0).uuid).removeprefix('GPU-')))
            import sys
            for name,module in tuple(sys.modules.items()):
                file=getattr(module,'__file__',None)
                if file and (name.startswith('experiments.') or name.startswith('src.fvr')):
                    resolved=Path(file).resolve()
                    if not resolved.is_relative_to(root) or hashlib.sha256(resolved.read_bytes()).hexdigest()!=identity['files'].get(resolved.relative_to(root).as_posix()):raise ValueError('Imported project module differs from declared source')
            subject=read(str(args.data_root/args.dataset/'subject01/volume.nii.gz'),orientation='AP')
            drr=make_training_drr(subject,profile).to(device);metric=GradientMultiscaleNormalizedCrossCorrelation2d().to(device);transforms=XrayTransforms(profile['height'])
            gen=torch.Generator().manual_seed(20261204+90317)
            truth=RigidTransform(sample_xvr_poses(profile,3,gen).to(device).compose(make_offset(subject,device)).matrix[:2])
            metadata['truth_matrix']=truth.matrix.cpu().tolist();metadata['base_draw_indices']=[0,1];metadata['calibration']=calibration(device)
            hu=subject.volume.data.squeeze(0).to(device);densities={c:transform_hu_to_density(hu,c) for c in (1.,5.,10.)};probes={}
            for b in range(2):
                pose=RigidTransform(truth.matrix[b:b+1])
                for i,(angles,translation) in enumerate(PERTURBATIONS):
                    delta=convert(torch.tensor([angles],device=device),torch.tensor([translation],device=device),parameterization='euler_angles',convention='ZXY')
                    for c,density in densities.items():
                        with torch.no_grad():target,_,keep=render_xvr_spatial(drr,density,None,pose,n_samples=500)
                        probes[b,i,c]=dict(base=delta.matrix@pose.matrix,target=target,keep=bool(keep.all()),density=density)
            def evaluate(row,forward):
                assert_runtime(identity['reproducibility']);p=probes[row['base_index'],row['range_index'],row['contrast']]
                if not p['keep']:raise ValueError('Empty native target')
                sigma=row['sigma']
                loss=lambda pred,target:native_image_loss(metric,transforms,blur_image(pred,sigma),blur_image(target,sigma))
                spatial=lambda m:render_xvr_spatial(drr,p['density'],None,RigidTransform(m),n_samples=500)[0]
                receipts=[];phase=['alignment']
                def checked(matrix):
                    if row['renderer']!='fourier':return forward(matrix)
                    with ExitStack() as stack:
                        counts=observe_backend(stack);result=forward(matrix)
                    receipt=dict(phase=phase[0],**counts);receipts.append(receipt)
                    if not (counts.get('triton_slice',0)>0 and counts.get('triton_warp',0)>0 and counts.get('torch_slice',0)==0 and counts.get('torch_warp',0)==0):raise RuntimeError('Qualification render did not use both declared Triton kernels')
                    return result
                with ExitStack() as backward_stack:
                    backward=observe_backward(backward_stack) if row['renderer']=='fourier' else {}
                    alignment=compare_gradient_directions(checked,spatial,p['base'],p['target'],loss)
                    phase[0]='fd';derivatives=sample_derivatives(lambda theta:loss(checked(_se3_exp_single(theta)@p['base']),p['target']),device=device)
                phase[0]='image'
                with torch.no_grad():
                    a=checked(p['base']).flatten();b=spatial(p['base']).flatten();a=a-a.mean();b=b-b.mean()
                    ncc=float((a@b)/(a.norm()*b.norm()).clamp_min(1e-12))
                assert_runtime(identity['reproducibility'])
                return dict(alignment=alignment,derivatives=derivatives,image_ncc=ncc,dispatch_receipts=receipts,backward_receipt=backward,base_matrix=p['base'].cpu().tolist(),target_sha256=hashlib.sha256(p['target'].detach().cpu().contiguous().numpy().tobytes()).hexdigest())
            for row in (r for r in planned if r['renderer']!='fourier'):
                p=probes[row['base_index'],row['range_index'],row['contrast']]
                forward=lambda m,p=p,n=500 if row['renderer']=='spatial500' else 250:render_xvr_spatial(drr,p['density'],None,RigidTransform(m),n_samples=n)[0]
                record(row,lambda row=row,forward=forward:evaluate(row,forward))
            torch.cuda.synchronize();start=time.perf_counter()
            q=ContrastDecomposedPoUFVR.from_diffdrr_subject(subject,grid_blocks=(4,4,4),block_res=64,use_triton=True).to(device);q.to_precision(torch.float32)
            lattice=q.cache_diffdrr_geometry(drr,128);torch.cuda.synchronize();metadata['fourier_setup_s']=time.perf_counter()-start
            for row in (r for r in planned if r['renderer']=='fourier'):
                forward=lambda m,c=row['contrast']:q.forward_from_lattice(m,lattice,contrast=c)
                record(row,lambda row=row,forward=forward:evaluate(row,forward))
            metadata['runtime_end']=assert_runtime(identity['reproducibility'])
        except Exception as exc:  # aqg: top-level boundary - setup failure accounts for remaining roster
            metadata['setup_error']=type(exc).__name__+': '+str(exc)
        finally:
            keys=('renderer','sigma','base_index','range_index','contrast');done={tuple(r[k] for k in keys) for r in rows}
            for r in planned:
                if tuple(r[k] for k in keys) not in done:record(r,lambda:(_ for _ in ()).throw(RuntimeError(metadata.get('setup_error','Incomplete worker'))))
            summaries=[summarize_band(rows,s) for s in SIGMAS];complete=len(rows)==108 and all(r['status']=='complete' for r in rows)
            result=dict(schema='DFVR-FOURIER-RESOLUTION-1',status='complete' if complete else 'incomplete',**metadata,
                wall_s=time.perf_counter()-started,rows=rows,summaries=summaries,warnings=dict(warnings),trained_updates=0,new_independent_anatomies=0)
            write_new(args.output/'result.json',result)
    if not complete:raise RuntimeError('Diagnostic incomplete; every failure retained')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',choices=('deepfluoro','femur'),required=True)
    for key in ('data-root','upstream','output'):p.add_argument('--'+key,type=Path,required=True)
    run(p.parse_args())
