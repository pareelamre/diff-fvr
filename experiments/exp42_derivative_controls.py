"""Same-base-pose FD convergence and observed backend controls; old gate unchanged."""
import argparse
from contextlib import ExitStack
import json
import math
from pathlib import Path
import time
from unittest.mock import patch

from experiments.validation_protocol import (FD_STEPS, PERTURBATIONS, derivative_sweep,
                                              derivative_roster, capture_probe)


def observe_backend(stack):
    from src.fvr import triton_slice as dispatch
    observed = {}
    def counter(key, function):
        observed[key] = 0
        def call(*args, **kwargs):
            observed[key] += 1
            return function(*args, **kwargs)
        return call
    for key, name in (('torch_slice','fourier_slice_3d_torch'),
                      ('torch_warp','pou_pinhole_warp_sum_torch')):
        stack.enter_context(patch.object(dispatch,name,new=counter(key,getattr(dispatch,name))))
    for key,name in (('triton_slice','_TritonFourierSlice3DFn'),
                     ('triton_warp','_PouPinholeWarpSumFn')):
        cls=getattr(dispatch,name,None)
        if cls is not None:
            stack.enter_context(patch.object(cls,'apply',new=counter(key,cls.apply)))
    return observed


def run(args):
    from experiments.learning_protocol import json_safe, write_new
    args.output.parent.mkdir(parents=True,exist_ok=True)
    planned=derivative_roster();rows=[];metadata={}
    started=time.perf_counter()
    with args.output.with_suffix('.jsonl').open('x') as journal:
        def record(identity, fn):
            result=json_safe(capture_probe(identity,fn))
            rows.append(result)
            journal.write(json.dumps(result,allow_nan=False)+'\n');journal.flush()
            print('DERIVATIVE',args.dataset,identity,result['status'],flush=True)
        try:
            import numpy as np
            import torch
            from diffdrr.data import read, transform_hu_to_density
            from diffdrr.pose import RigidTransform, convert
            from experiments.exp36_xvr_learning import PROFILES, sample_xvr_poses, make_offset
            from experiments.learning_protocol import (make_training_drr,native_image_loss,use_upstream,
                verify_upstream_modules,verify_development_inputs,DEVELOPMENT_VIEWS)
            from src.fvr.xvr_learning import (ContrastDecomposedPoUFVR,render_xvr_spatial,
                                              compare_gradient_directions)
            identity=use_upstream(args.upstream)
            from xvr.register.losses import GradientMultiscaleNormalizedCrossCorrelation2d
            from xvr.utils import XrayTransforms
            verify_upstream_modules(identity)
            verify_development_inputs(args.data_root,args.dataset,'subject01',DEVELOPMENT_VIEWS[args.dataset])
            profile=PROFILES[args.dataset];device=torch.device('cuda')
            subject=read(str(args.data_root/args.dataset/'subject01/volume.nii.gz'),orientation='AP')
            drr=make_training_drr(subject,profile).to(device)
            metric=GradientMultiscaleNormalizedCrossCorrelation2d().to(device)
            transforms=XrayTransforms(profile['height'])
            loss=lambda pred,target:native_image_loss(metric,transforms,pred,target)
            gen=torch.Generator().manual_seed(20261202+77777)
            poses=sample_xvr_poses(profile,3,gen).to(device).compose(make_offset(subject,device))
            truth=RigidTransform(poses.matrix[:1])
            metadata.update(upstream_commit=identity['commit'],base_draw_index=0,
                            base_pose_matrix=truth.matrix.detach().cpu().tolist())
            hu=subject.volume.data.squeeze(0).to(device)
            densities={};density_errors={}
            for c in (1.,5.,10.):
                try:
                    densities[c]=transform_hu_to_density(hu,c)
                except Exception as exc:  # aqg: top-level boundary - contrast-local preparation
                    density_errors[c]=f'{type(exc).__name__}: {exc}'
            probes={}
            for i,(rot,trans) in enumerate(PERTURBATIONS):
                delta=convert(torch.tensor([rot],device=device),torch.tensor([trans],device=device),
                              parameterization='euler_angles',convention='ZXY')
                for c in (1.,5.,10.):
                    try:
                        if c in density_errors:
                            raise RuntimeError(density_errors[c])
                        density=densities[c]
                        with torch.no_grad():
                            target,_,keep=render_xvr_spatial(drr,density,None,truth,n_samples=500)
                        probes[i,c]=dict(base=delta.matrix@truth.matrix,target=target,
                                         keep=bool(keep.all()),density=density)
                    except Exception as exc:  # aqg: top-level boundary - target setup is probe-local
                        probes[i,c]=dict(error=f'{type(exc).__name__}: {exc}')
            def evaluate(key,forward,backend=None):
                probe=probes[key]
                if 'error' in probe:
                    return dict(status='setup_failed',error=probe['error'])
                if not probe['keep']:
                    return dict(status='empty_target')
                spatial=lambda m:render_xvr_spatial(drr,probe['density'],None,RigidTransform(m),n_samples=500)[0]
                with ExitStack() as stack:
                    observed=observe_backend(stack) if backend else {}
                    alignment=compare_gradient_directions(forward,spatial,probe['base'],probe['target'],loss)
                    sweep=derivative_sweep(forward,probe['base'],probe['target'],loss)
                    counts=dict(observed)
                if backend:
                    if not all(counts.get(backend+'_'+k,0)>0 for k in ('slice','warp')):
                        raise RuntimeError(f'Requested {backend} backend was not executed: {counts}')
                    other='torch' if backend=='triton' else 'triton'
                    if any(counts.get(other+'_'+k,0)>0 for k in ('slice','warp')):
                        raise RuntimeError(f'Unexpected fallback from {backend}: {counts}')
                alignment.update(rotation_cosine=alignment['cosine_rotation'],
                                 translation_cosine=alignment['cosine_translation'])
                vectors=[np.asarray(alignment[k]) for k in ('grad_fourier','grad_spatial')]
                degenerate=any(not np.isfinite(g).all() or np.linalg.norm(g[:3])<1e-12
                               or np.linalg.norm(g[3:])<1e-12 for g in vectors)
                finite=all(math.isfinite(r[k]) for r in sweep for k in ('cosine_similarity','max_relative_error'))
                return dict(status='degenerate_gradient' if degenerate or not finite else 'complete',
                            alignment=alignment,sweep=sweep,requested_backend=backend or 'spatial',
                            effective_backend=backend or 'spatial',dispatch_counts=counts)
            for identity in (r for r in planned if r['renderer']=='spatial500'):
                key=(identity['range_index'],identity['contrast'])
                record(identity,lambda key=key:evaluate(key,
                    lambda m:render_xvr_spatial(drr,probes[key]['density'],None,RigidTransform(m),n_samples=500)[0]))
            for blocks in (2,4):
                pending=[r for r in planned if r['renderer'].startswith(f'pou-{blocks}-')]
                try:
                    q=ContrastDecomposedPoUFVR.from_diffdrr_subject(subject,grid_blocks=(blocks,)*3,
                                                                  block_res=64,use_triton=True).to(device)
                    q.to_precision(torch.float32)
                    lattice=q.cache_diffdrr_geometry(drr,profile['height'])
                except Exception as exc:  # aqg: top-level boundary - continue independent slab grids
                    error=f'{type(exc).__name__}: {exc}'
                    for identity in pending:
                        record(identity,lambda error=error:dict(status='setup_failed',error=error))
                    continue
                for identity in pending:
                    backend=identity['renderer'].rsplit('-',1)[1];q.use_triton=backend=='triton'
                    key=(identity['range_index'],identity['contrast'])
                    record(identity,lambda key=key,backend=backend:evaluate(key,
                        lambda m:q.forward_from_lattice(m,lattice,contrast=key[1]),backend))
                del q,lattice
                torch.cuda.empty_cache()
        except Exception as exc:  # aqg: top-level boundary - account for every declared probe
            metadata['setup_error']=f'{type(exc).__name__}: {exc}'
        finally:
            done={(r['renderer'],r['range_index'],r['contrast']) for r in rows}
            for identity in planned:
                if (identity['renderer'],identity['range_index'],identity['contrast']) not in done:
                    record(identity,lambda:dict(status='setup_failed',error=metadata.get('setup_error','Interrupted setup')))
            status='complete' if all(r['status']=='complete' for r in rows) else 'incomplete'
            write_new(args.output,dict(schema='DFVR-DERIVATIVE-CONTROL-1',status=status,
                dataset=args.dataset,role='subject01 development; controlled same base pose',
                study_seed=20261202,effective_generator_seed=20261202+77777,
                steps=FD_STEPS,original_qualification_unchanged=True,**metadata,
                wall_s=time.perf_counter()-started,rows=rows))
    if status!='complete':
        raise RuntimeError('Some probes failed; all terminal records retained')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',choices=('deepfluoro','femur'),required=True)
    p.add_argument('--data-root',type=Path,required=True)
    p.add_argument('--upstream',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    if args.output.exists() or args.output.with_suffix('.jsonl').exists():
        raise FileExistsError('Refusing to overwrite derivative evidence')
    run(args)
