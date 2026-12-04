"""Bounded execution and independent source/pose receipts for the new diagnostic."""
import hashlib
import json
import math
from pathlib import Path
import tarfile
from unittest.mock import patch
import torch
from experiments.derivative_resolution import finite_vector


def archive_matches_identity(archive,identity):
    with tarfile.open(archive) as source:
        files={m.name:hashlib.sha256(source.extractfile(m).read()).hexdigest() for m in source if m.isfile()}
    if files!=identity['files']:raise ValueError('Retained archive differs from working execution bytes')


def journal_rows(folder,strict=False):
    path=folder/'trials.jsonl';rows=[];issues=[]
    if not path.exists():
        if strict:raise ValueError('Missing successful journal')
        return rows
    for index,line in enumerate(path.read_bytes().splitlines()):
        try:
            row=json.loads(line)
            if not isinstance(row,dict):raise ValueError('Expected object')
            rows.append(row)
        except (ValueError,TypeError) as exc:
            if strict:raise ValueError('Malformed successful journal at line '+str(index+1)) from exc
            issues.append(dict(line=index+1,error=type(exc).__name__))
    if issues:(folder/'journal-recovery-issues.json').write_text(json.dumps(issues,indent=2))
    return rows


def feasibility(pilot,remaining,capacity):
    budget=min(1800.,remaining-60.)
    try:
        r=pilot['resources'];estimate=1.5*r['worker_wall_s'];peak=r['peak_process_gpu_bytes']
        valid=pilot['status']=='complete' and all(isinstance(v,(int,float)) and not isinstance(v,bool) and math.isfinite(v) and v>0 for v in (estimate,peak,capacity))
        eligible=valid and estimate<=budget and peak<=.7*capacity
    except (KeyError,TypeError):estimate=None;peak=None;eligible=False
    return dict(eligible=bool(eligible),estimate_s=estimate,effective_worker_timeout_s=budget,first_case_gpu_peak_bytes=peak,device_capacity_bytes=capacity,required_headroom_fraction=.3,reason='measured_heuristic_not_guarantee' if eligible else 'pilot_missing_or_time_memory_reserve_failed')


def observe_backward(stack):
    from src.fvr import triton_slice as dispatch
    counts={}
    def counter(key,fn):
        counts[key]=0
        def call(*args,**kwargs):counts[key]+=1;return fn(*args,**kwargs)
        return call
    for key,name in (('triton_slice_backward','_TritonFourierSlice3DFn'),('triton_warp_backward','_PouPinholeWarpSumFn')):
        cls=getattr(dispatch,name,None)
        if cls is None:raise RuntimeError('Required Triton autograd class unavailable')
        stack.enter_context(patch.object(cls,'backward',new=staticmethod(counter(key,cls.backward))))
    return counts


def expected_truths(data_root,dataset):
    from diffdrr.data import read
    from experiments.exp36_xvr_learning import PROFILES,sample_xvr_poses,make_offset
    subject=read(str(Path(data_root)/dataset/'subject01/volume.nii.gz'),orientation='AP')
    generator=torch.Generator().manual_seed(20261204+90317)
    return sample_xvr_poses(PROFILES[dataset],3,generator).compose(make_offset(subject,torch.device('cpu'))).matrix[:2].tolist()


def expected_base(truths,base_index,range_index):
    from diffdrr.pose import convert
    from experiments.validation_protocol import PERTURBATIONS
    angles,translation=PERTURBATIONS[range_index]
    delta=convert(torch.tensor([angles]),torch.tensor([translation]),parameterization='euler_angles',convention='ZXY')
    return (delta.matrix@torch.tensor(truths)[base_index:base_index+1]).tolist()


def validate_poses(value,truths):
    def equal(a,b):
        x=torch.tensor(a);y=torch.tensor(b)
        return x.shape==y.shape and torch.isfinite(x).all().item() and torch.allclose(x,y,atol=.0002,rtol=1e-6)
    if value.get('base_draw_indices')!=[0,1] or not equal(value.get('truth_matrix',[]),truths):raise ValueError('Frozen base draws differ')
    targets={}
    for r in value['rows']:
        if not equal(r.get('base_matrix',[]),expected_base(truths,r['base_index'],r['range_index'])):raise ValueError('Actual perturbation matrix differs')
        key=(r['base_index'],r['contrast']);digest=r.get('target_sha256')
        if not isinstance(digest,str) or len(digest)!=64 or any(c not in '0123456789abcdef' for c in digest):raise ValueError('Missing target binding')
        if key in targets and digest!=targets[key]:raise ValueError('Paired target bytes differ')
        targets[key]=digest
