"""Explicit runtime controls and fail-closed observed-repeat evidence checks."""
import os
import math
import hashlib
import warnings
from contextlib import contextmanager
from collections import Counter
from experiments.learning_protocol import DEVELOPMENT_VIEWS


def study_mode(study):
    value=os.environ.get('DFVR_REPRO_MODE')
    if study=='fourier-resolution' and value=='off':return 'native'  # exp77 times the training worker without the mode
    if study in ('native-reproducibility','fourier-frequency','fourier-resolution'):
        if value!='warn':raise ValueError('Native reproducibility study requires explicit DFVR_REPRO_MODE=warn')
        return 'warn'
    if study!='contrast-cache' or value not in (None,'native'):
        raise ValueError('Contrast-cache study requires native mode; choose the study explicitly')
    return 'native'


def read_runtime(mode):
    import torch
    return dict(mode=mode,algorithms=torch.are_deterministic_algorithms_enabled(),
        warn_only=torch.is_deterministic_algorithms_warn_only_enabled(),
        cudnn_benchmark=torch.backends.cudnn.benchmark,cudnn_deterministic=torch.backends.cudnn.deterministic,
        matmul_tf32=torch.backends.cuda.matmul.allow_tf32,cudnn_tf32=torch.backends.cudnn.allow_tf32,
        cublas_workspace=os.environ.get('CUBLAS_WORKSPACE_CONFIG'),threads=torch.get_num_threads(),
        strict_enforcement=mode=='strict',strict_guarantee=False,
        caveat='Warn-only permits unsupported algorithms; observed repeatability is not a universal determinism or convergence guarantee')


def configure_runtime(mode='native'):
    if mode not in ('native','strict','warn'):raise ValueError('Unknown native reproducibility mode')
    import torch
    if mode!='native':
        if torch.cuda.is_initialized():raise RuntimeError('Configure reproducibility before initializing CUDA')
        os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
        torch.use_deterministic_algorithms(True,warn_only=mode=='warn')
        torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    result=read_runtime(mode)
    if mode!='native' and not (result['algorithms'] and result['warn_only']==(mode=='warn') and not result['cudnn_benchmark'] and result['cudnn_deterministic'] and not result['matmul_tf32'] and not result['cudnn_tf32'] and result['cublas_workspace']==':4096:8'):
        raise RuntimeError('Requested runtime settings did not apply')
    return result


def assert_runtime(expected):
    actual=read_runtime(expected['mode'])
    if actual!=expected:raise RuntimeError('Native runtime configuration drifted')
    return actual


@contextmanager
def capture_warnings():
    counts=Counter()
    with warnings.catch_warnings():
        warnings.simplefilter('always');original=warnings.showwarning
        def observe(message,category,filename,lineno,file=None,line=None):
            key=category.__name__+': '+str(message);counts[key]+=1
            if counts[key]==1:original(message,category,filename,lineno,file=file,line=line)
        warnings.showwarning=observe
        yield counts


def check_update(before,after,observed,density_before,density_after):
    if set(after)!=set(('target','prediction','model')) or any(after[k]-before.get(k,0)!=1 for k in after):
        raise ValueError('Every update requires exactly one target, prediction and model call')
    if density_after-density_before!=1 or set(observed)!=set(('pose','target','keep','input')):
        raise ValueError('Missing fresh update observations or density dispatch')


def evaluation_issues(value):
    issues=[];steps=value.get('steps');dataset=value.get('dataset')
    if steps not in (8,500):issues.append('invalid_steps')
    if value.get('density_calls')!=steps:issues.append('incomplete_density')
    counts=value.get('counts',{})
    if not isinstance(counts,dict) or set(counts)!=set(('target','prediction','model')) or any(v!=steps for v in counts.values()):issues.append('incomplete_dispatch')
    expected=[0,8] if steps==8 else [0,100,250,500]
    try:
        history=value['history'];visible=value['validation_visible']
        if len(visible)!=32 or not all(isinstance(v,bool) for v in visible) or not any(visible):raise ValueError()
        if [r['step'] for r in history]!=expected:raise ValueError()
        for entry in history:
            val=entry['validation']
            for k in ('mtre_mm','rotation_deg','translation_mm'):
                if len(val[k])!=32 or not all(isinstance(v,(int,float)) and math.isfinite(v) for v in val[k]):raise ValueError()
            med=sorted(v for v,keep in zip(val['mtre_mm'],visible) if keep)
            if val['median_mtre_mm']!=med[(len(med)-1)//2]:raise ValueError()
    except (KeyError,TypeError,ValueError):issues.append('incomplete_validation')
    try:
        acquired=value['acquired']
        if [r['view'] for r in acquired]!=DEVELOPMENT_VIEWS[dataset]:raise ValueError()
        for row in acquired:
            if not all(math.isfinite(row[k]) for k in ('mtre_mm','rotation_deg','translation_mm')):raise ValueError()
            matrix=row['matrix']
            if len(matrix)!=1 or len(matrix[0])!=4 or any(len(r)!=4 for r in matrix[0]) or not all(math.isfinite(v) for r in matrix[0] for v in r):raise ValueError()
    except (KeyError,TypeError,ValueError):issues.append('incomplete_acquired')
    return issues


def compare_reproducibility(a,b):
    fields=('dataset','seed','initial_model_sha256','final_model_sha256','target_input_stream_sha256',
        'pose_contrast_stream_sha256','validation_image_sha256','validation_pose_sha256','validation_visible',
        'volume_sha256','final_rng_sha256','identity','input_identity','history','acquired','steps','counts','density_calls')
    differences=[k for k in fields if k not in a or k not in b or a[k]!=b[k]]
    for name,value in (('left',a),('right',b)):
        differences.extend(name+':'+x for x in evaluation_issues(value))
        if any(not value.get(k) for k in fields if k.endswith('sha256')):differences.append(name+':missing_digest')
    return dict(matched=not differences,differences=differences,
        scope='Exact observed model/input/RNG/evaluation agreement; not cross-hardware determinism or clinical equivalence')


def validate_record(value,resources,expected,raw_bytes,protocol_hash,gpu):
    if any(k not in value or value[k]!=v for k,v in expected.items()):raise ValueError('Prior record roster/source/input identity mismatch')
    if resources.get('status')!='ok' or resources.get('returncode')!=0 or resources.get('gpu_identity')!=gpu:raise ValueError('Prior telemetry rejected')
    if resources.get('protocol_sha256')!=protocol_hash or resources.get('result_sha256')!=hashlib.sha256(raw_bytes).hexdigest():raise ValueError('Prior result/protocol binding mismatch')


def controlled_qualification(q):
    keys=('image_bitwise_equal','native_repeat_image_bitwise_equal','prediction_mask_visibility_bitwise_equal','gradient_bitwise_equal','validation_chunk_bitwise_equal')
    return all(q.get(k) is True for k in keys) and len(q.get('full_losses',[]))==2 and q['full_losses'][0]==q['full_losses'][1]


def render_validation(render,volume,seg,world2grid,poses,max_batch=8):
    """Split validation-only projection calls; preserve every pose and output order."""
    import torch
    from diffdrr.pose import RigidTransform
    if torch.is_grad_enabled() or max_batch<1 or len(poses.matrix)==0:
        raise ValueError('Validation batching requires no-grad and nonempty poses')
    chunks=[render(volume,seg,world2grid,RigidTransform(poses.matrix[i:i+max_batch]))
        for i in range(0,len(poses.matrix),max_batch)]
    return tuple(torch.cat(values,dim=0) for values in zip(*chunks))
