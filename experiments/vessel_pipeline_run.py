"""Direct cold-process measurement of the two frozen vessel registration paths."""
import time
STARTED=time.perf_counter()
import argparse
from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys

from experiments import exp67_capture_studies as exp67
from experiments.vessel_pipeline import ARMS, CONTROL

ROOT=Path(__file__).resolve().parents[1]
SCHEMA='DFVR-VESSEL-PIPELINE-1'
PLAN='docs/plans/2026-12-07-vessel-pipeline.md'


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()


def write(path,value):
    with Path(path).open('x',encoding='utf-8') as f:json.dump(value,f,indent=2,allow_nan=False)


def protocol_identity(parameters):
    return hashlib.sha256((exp67.text_digest(PLAN)+parameters['sha256']).encode()).hexdigest()


def registration_protocol():
    from experiments.exp54_success_levers import protocol
    P = protocol(False)
    if exp67.active_study():
        return exp67.configure(P, exp67.active_study())
    if os.environ.get('DFVR_VESSEL_CAPTURE') == '1':
        bounded, wide = P['tiers']
        P['tiers'] = [('near', 0.02, 3.0, *bounded[3:]), bounded, wide, ('far', 0.30, 30.0, *wide[3:])]
        P['capture_seed_offset'] = 10000
        P['sha256'] = hashlib.sha256(json.dumps(P, sort_keys=True).encode()).hexdigest()
    return P


def roster_starts(case_id):
    """The given starts of the `views` study by name; every other study draws its own."""
    return exp67.view_case(case_id)[1] if exp67.active_study()=='views' else {}


def given_start(start,reference,fids):
    """A start from a roster (exp73) in place of a random one; its recorded error must hold for this pair's first view."""
    import torch
    from diffdrr.pose import RigidTransform
    from experiments.exp32_reviewer_rebuttal_gpu import _compute_mtre
    pose=torch.tensor(start['initial_pose'],device=fids.device,dtype=torch.float32).reshape(1,4,4)
    if start['view']!='frontal' or not math.isclose(_compute_mtre(RigidTransform(pose),reference,fids),start['init_mtre_mm'],rel_tol=0,abs_tol=.02):
        raise ValueError('The given start does not belong to the first view of this pair')
    return pose


def worker(a):
    stages={};sync=lambda:None
    @contextmanager
    def stage(name):
        sync();t=time.perf_counter()
        try:yield
        finally:
            sync();stages[name]=stages.get(name,0.)+time.perf_counter()-t
    with stage('imports_and_cuda_context'):
        import numpy as np
        import torch
        from diffdrr.data import read
        from diffdrr.pose import RigidTransform,convert
        from experiments.exp54_success_levers import load_case
        from experiments.exp32_reviewer_rebuttal_gpu import (_biplanar_edge_loss,_compute_mtre,
            _sample_multistart_theta,_optimize_multistart_microbatched,_se3_exp)
        from experiments.exp33_softspot_fixes_gpu import _optimize_multistart_topk
        from experiments.exp37_ljubljana_vessels import load_ljubljana_view
        from experiments.coverage import case_seed
        from experiments.learning_protocol import verify_development_inputs
        from experiments.refinement_policies import budgeted_polish
        from experiments.spectral_search import rotation_grid,spectral_pool
        from experiments.success_search import screen_chunked
        from src.fvr.cone_beam_fvr import PerspectiveSlabFVR
        if not torch.cuda.is_available() or 'T4' not in torch.cuda.get_device_name(0):raise RuntimeError('Frozen measurement requires a T4')
        sync=torch.cuda.synchronize;torch.manual_seed(20261205)
        device=torch.device('cuda:0');P=registration_protocol();p=P['parameters'];L=P['ljubljana'];S=P['sds']
    a.output.mkdir(parents=True,exist_ok=False)
    protocol_sha=protocol_identity(P)
    with stage('input_validation_loading_preprocessing_spatial_setup'):
        case=load_case('ljubljana',a.subject);folder=a.data_root/'ljubljana'/a.subject
        verify_development_inputs(a.data_root,'ljubljana',a.subject,case['views'])
        names=['volume.nii.gz','fiducials.pt']+[f'xrays/{v}.{ext}' for v in case['views'] for ext in ('pt','dcm')]
        inputs={n:sha(folder/n) for n in names}
        subject=read(str(folder/'volume.nii.gz'),orientation='AP')
        fids=torch.load(folder/'fiducials.pt',weights_only=True,map_location='cpu').to(device=device,dtype=torch.float32)
        poseA,xA,dA,metaA=load_ljubljana_view(subject,folder,'frontal',L['scale'],device)
        poseB,xB,dB,metaB=load_ljubljana_view(subject,folder,'lateral',L['scale'],device)
        relative=poseA.matrix.inverse()@poseB.matrix
    with stage('fourier_spectral_setup'):
        if a.arm=='hybrid-SDS-SH80':
            pou=PerspectiveSlabFVR.from_diffdrr_subject(subject,grid_blocks=tuple(L['grid_blocks']),block_res=L['block_res'],
                pad_mult=p['padding'],use_triton=True,energy_thresh=1e-4).to(device)
            pou.to_precision(torch.bfloat16)
            latA=pou.cache_diffdrr_geometry(dA,(metaA['height'],metaA['width']))
            latB=pou.cache_diffdrr_geometry(dB,(metaB['height'],metaB['width']))
        if a.arm not in exp67.SPATIAL_ARMS:
            grid=rotation_grid(S['rotation_deg'],S['step_deg'],device=device)
    def spatial(dT,centre,centreB):
        return dA(RigidTransform(dT@centre)),dB(RigidTransform(dT@centreB))
    lr=dict(lr_rot=p['lr_rotation'],lr_trans=p['lr_translation'])
    pol_lr=dict(lr_rot=p['polish_lr_rotation'],lr_trans=p['polish_lr_translation'])
    def solve(centre,seeds):
        details={}
        centreB=centre@relative
        def timed(name,fn):
            sync();t=time.perf_counter();v=fn();sync();details[name]=time.perf_counter()-t;return v
        spat=lambda dT:spatial(dT,centre,centreB)
        if a.arm in exp67.SPATIAL_ARMS:
            theta,loss=timed('spatial_search_s',lambda:_optimize_multistart_microbatched(spat,seeds,xA,xB,
                P['steps']['spatial'],micro_batch=L['micro_batch'],**lr))
            return _se3_exp(theta[:1])@centre,float(loss[0]),details
        if a.arm == CONTROL:
            def render(theta):
                # Bound DiffDRR's transient ray buffers and preserve proposal order.
                rendered = [spat(_se3_exp(part)) for part in theta.split(L['micro_batch'])]
                return tuple(torch.cat(views) for views in zip(*rendered))

            screen_render = spat
            screen_chunk = L['micro_batch']
        else:
            def screen_render(dT):
                return pou._forward_from_lattice(dT@centre,latA),pou._forward_from_lattice(dT@centreB,latB)

            def render(theta):
                return screen_render(_se3_exp(theta))

            screen_chunk = P['screen_chunk']
        pool=timed('spectral_candidate_search_s',lambda:spectral_pool(render,(xA,xB),
            lambda ims:_biplanar_edge_loss(*ims,xA,xB),grid,(0.0,),peaks=S['peaks'],keep=S['keep'],chunk=S['chunk'],
            delta_mm=S['delta_mm'],rot_tol=math.radians(S['rot_tol_deg']),trans_tol_mm=S['trans_tol_mm'],translation_iters=S['translation_iters']))
        if len(pool.theta)<P['polish']['survivors']:raise ValueError('Too few spectral candidates for the frozen polish')
        screen_stage = 'spatial_screen_s' if a.arm == CONTROL else 'fourier_screen_s'
        screened,_=timed(screen_stage,lambda:screen_chunked(lambda chunk,k:_optimize_multistart_topk(screen_render,chunk,xA,xB,
            P['steps']['screen'],top_k=k,**lr),pool.theta[:P['candidates']],top_k=P['screen_pool'],chunk=screen_chunk))
        polished=timed('spatial_refinement_s',lambda:budgeted_polish(spat,screened[:P['polish']['survivors']],xA,xB,
            P['polish']['schedule'],micro_batch=L['micro_batch'],**pol_lr))
        details['candidate_counts']=dict(spectral=len(pool.theta),screened=min(len(pool.theta),P['candidates']),polish=min(len(screened),P['polish']['survivors']))
        return _se3_exp(polished.theta[:1])@centre,float(polished.losses[0]),details
    given=roster_starts(case['id'])
    rows=[];starts=exp67.arm_starts(P,a.arm,a.smoke);index=int(a.subject.removeprefix('subject'));base_seed=case_seed('ljubljana',a.subject,case['views'])
    with (a.output/'trials.jsonl').open('x') as journal:
        for tier_index,(tier,rlim,tlim,_,_) in enumerate(P['tiers']):
            sr,st,keep_start=exp67.candidate_box(P,a.arm,tier)
            for init_index in range(P['inits_per_tier']):
                if (tier,init_index+1) not in starts:continue
                with stage('start_generation'):
                    offset=(exp67.seed_offset(a.subject,tier_index,init_index,P['exp67']) if 'exp67' in P
                            else index*100+tier_index*20+init_index+P.get('capture_seed_offset',0))
                    rng=np.random.default_rng(base_seed+offset)
                    delta=np.concatenate([rng.uniform(-rlim,rlim,(1,3)),rng.uniform(-tlim,tlim,(1,3))],axis=1)
                    perturb=torch.tensor(delta,device=device,dtype=torch.float32)
                    initial=convert(perturb[:,:3],perturb[:,3:],parameterization='euler_angles',convention='ZYX').matrix@poseA.matrix
                    if given:
                        initial=given_start(given[tier],poseA,fids);delta=initial.detach().cpu().numpy()
                    seed_recipe=dict(candidates=P['candidates'],seed=base_seed+3000+offset,rotation_deg=sr,translation_mm=st,keep_zero=keep_start)
                    seeds=(_sample_multistart_theta(P['candidates'],device,seed_recipe['seed'],sr,st,keep_zero=keep_start)
                           if a.arm in exp67.SPATIAL_ARMS else None)
                    row=dict(subject=a.subject,tier=tier,init_idx=init_index+1,
                        initial_sha256=hashlib.sha256(initial.detach().cpu().numpy().tobytes()).hexdigest(),
                        candidate_recipe_sha256=hashlib.sha256(json.dumps(seed_recipe,sort_keys=True).encode()).hexdigest(),
                        candidate_box=[sr,st,keep_start] if a.arm in exp67.SPATIAL_ARMS else None,
                        initial_delta=delta.tolist(),initial_mtre_mm=_compute_mtre(RigidTransform(initial),poseA,fids))
                try:
                    with stage('registration_search_and_refinement'):
                        pose,loss,details=solve(initial,seeds)
                    with stage('final_evaluation'):
                        error=float(_compute_mtre(RigidTransform(pose),poseA,fids))
                        if not math.isfinite(error) or error<0 or not math.isfinite(loss):raise ValueError('Nonfinite numerical result')
                        row.update(final_pose=pose[0].detach().cpu().tolist(),final_mtre_mm=error,final_loss=loss,status='complete',
                            candidate_counts=details.pop('candidate_counts',{'spatial':P['candidates']}),stage_times=details)
                        if seeds is not None:row['native_candidate_sha256']=hashlib.sha256(seeds.detach().cpu().numpy().tobytes()).hexdigest()
                except Exception as exc:  # aqg: top-level boundary - keep the failed trial in the denominator
                    row.update(status='failed',final_mtre_mm=None,error=f'{type(exc).__name__}: {exc}')
                rows.append(row);journal.write(json.dumps(row,allow_nan=False)+'\n');journal.flush()
                print('VESSEL_TRIAL',a.subject,a.arm,tier,init_index+1,row['status'],row['final_mtre_mm'],flush=True)
    sync();elapsed=time.perf_counter()-STARTED
    import importlib.metadata
    software={n:importlib.metadata.version(n) for n in ('torch','triton','diffdrr','nanodrr','numpy')}
    software.update(python=sys.version,cuda=torch.version.cuda)
    write(a.output/'result.json',dict(schema=SCHEMA,subject=a.subject,arm=a.arm,smoke=a.smoke,rows=rows,stages=stages,pipeline_s=elapsed,
        protocol_sha256=protocol_sha,source_archive_sha256=os.environ.get('DFVR_SOURCE_SHA256'),input_sha256=inputs,
        gpu_uuid=str(torch.cuda.get_device_properties(0).uuid),gpu_name=torch.cuda.get_device_name(0),protocol=P,
        geometry=[metaA,metaB],software=software,status='complete' if all(r['status']=='complete' for r in rows) else 'completed_with_failures',
        warmup='No discarded warmup; first trial includes compilation',
        limits=['Starts of a roster and known relative biplanar geometry','Exposed development cohort'] if given else
               ['Reference-centred synthetic starts and known relative biplanar geometry','Exposed development cohort; no autonomous XVR initializer']))


def run(a):
    from experiments.process_resources import run_profiled
    from experiments.allocator_training_protocol import CACHES
    from experiments.vessel_pipeline import validate_control,validate_pair
    a.output.mkdir(parents=True,exist_ok=False)
    matched = getattr(a, 'matched_control', False)
    expected_arms = (*ARMS, CONTROL) if matched else ARMS
    arms=list(expected_arms)
    offset = int(a.subject[-2:]) % len(arms)
    arms = arms[offset:] + arms[:offset]
    P=registration_protocol()
    expected_protocol=protocol_identity(P)
    trials={(t[0], i+1) for t in P['tiers'] for i in range(P['inits_per_tier'])}
    results={};attempts=[]
    for arm in arms:
        folder=a.output/arm;env=dict(os.environ,PYTHONPATH=str(ROOT))
        attempt=dict(arm=arm,status='failed')
        try:
            for key in CACHES:
                cache=a.output/'caches'/arm/key;cache.mkdir(parents=True,exist_ok=False);env[key]=str(cache)
            cmd=[sys.executable,'-u','-m','experiments.vessel_pipeline_run','worker','--subject',a.subject,
                 '--arm',arm,'--data-root',str(a.data_root),'--output',str(folder)]
            with (a.output/(arm+'.log')).open('x') as log:
                telemetry=run_profiled(cmd,a.output/(arm+'-resources.json'),gpu_required=True,gpu_index=a.gpu_index,
                    stdout=log,env=env,result_path=folder/'result.json',timeout_s=5400,protocol_sha256=expected_protocol)
            attempt['telemetry']=telemetry
            if telemetry['status']!='ok' or telemetry['returncode']!=0:raise ValueError('Invalid worker/resource record')
            value=json.loads((folder/'result.json').read_text());value['worker_wall_s']=telemetry['worker_wall_s']
            if telemetry['result_sha256']!=sha(folder/'result.json'):raise ValueError('Worker result digest mismatch')
            if (value.get('source_archive_sha256')!=env.get('DFVR_SOURCE_SHA256') or not env.get('DFVR_SOURCE_SHA256')
                    or value['protocol_sha256']!=expected_protocol
                    or value['gpu_uuid'].removeprefix('GPU-')!=telemetry['gpu_identity']['uuid'].removeprefix('GPU-')):
                raise ValueError('Worker source/protocol/physical GPU differs from the profiled pair')
            results[arm]=value;attempt['status']='complete'
        except Exception as exc:  # aqg: top-level boundary - preserve invalid arm while still attempting its pair
            attempt['error']=f'{type(exc).__name__}: {exc}'
        attempts.append(attempt);write(a.output/(arm+'-attempt.json'),attempt)
    result=dict(schema=SCHEMA,subject=a.subject,attempts=attempts,status='incomplete')
    if len(results)==len(expected_arms):
        try:
            if matched:
                pair=validate_control(*(results[arm] for arm in expected_arms))
            else:
                pair=validate_pair(*(results[arm] for arm in expected_arms), trials=trials)
            result.update(status='complete' if pair['timing_eligible'] else 'execution_failed',pair=pair)
        except ValueError as exc:
            result.update(status='invalid',error=str(exc))
    write(a.output/'complete.json',result)
    if result['status']!='complete':raise SystemExit('Incomplete vessel pair retained')



def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=('run','worker'))
    p.add_argument('--subject',choices=tuple(f'subject{i:02}' for i in range(1,11)),required=True)
    p.add_argument('--data-root',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--arm',choices=(*ARMS, CONTROL, exp67.MATCHED));p.add_argument('--gpu-index',type=int,default=0)
    p.add_argument('--matched-control',action='store_true')
    p.add_argument('--smoke',action='store_true',help='worker: the first start only')
    a=p.parse_args(argv)
    if a.mode=='worker' and a.arm is None:p.error('Worker requires an arm')
    (worker if a.mode=='worker' else run)(a)


if __name__=='__main__':main()
