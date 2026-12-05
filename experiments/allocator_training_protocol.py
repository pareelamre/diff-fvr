"""Frozen rosters and resource-only admission for the allocator follow-up."""
import math
import hashlib
import json
from pathlib import Path

ALLOCATOR='expandable_segments:True'
PLAN='docs/plans/2026-12-05-fourier-500-comparison.md'
RECIPE='docs/plans/2026-12-04-fourier-training-speed.md'
CACHES=('TRITON_CACHE_DIR','CUDA_CACHE_PATH','TORCHINDUCTOR_CACHE_DIR')


def cache_inventory(env,require_empty=False):
    result={}
    for key in CACHES:
        if not env.get(key) or not Path(env[key]).is_dir():raise ValueError('Missing dedicated compilation cache')
        path=Path(env[key]).resolve();files={p.relative_to(path).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(path.rglob('*')) if p.is_file()}
        if require_empty and files:raise ValueError('Compilation cache was not initially empty')
        result[key]=dict(path=str(path),files=files,sha256=hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest())
    return result


def effective_allocator(torch):
    backend=torch.cuda.memory.get_allocator_backend();observed=any(r.get('is_expandable') is True for r in torch.cuda.memory_snapshot())
    if backend!='native' or not observed:raise ValueError('Effective expandable allocator could not be established')
    return dict(backend=backend,expandable_segments_observed=observed)


def checkpoint_inventory(root,names,summaries):
    root=Path(root);expected={name+'/checkpoint.pt' for name in names}
    if len(names)!=len(set(names)) or any(p.relative_to(root).as_posix() not in expected for p in root.rglob('checkpoint.pt')):raise ValueError('Duplicate identities or unexpected private checkpoints')
    result=[]
    for name in names:
        summary=summaries.get(name,{});path=root/name/'checkpoint.pt'
        if not path.exists():
            if summary.get('status')=='complete' or summary.get('checkpoint_sha256'):raise ValueError('Expected checkpoint is missing: '+name)
            result.append(dict(job=name,state='not_produced',reason=summary.get('error') or summary.get('validation_error') or summary.get('status') or 'no_worker_summary'));continue
        raw=path.read_bytes();digest=hashlib.sha256(raw).hexdigest();declared=summary.get('checkpoint_sha256')
        if declared is not None and digest!=declared:raise ValueError('Checkpoint digest differs: '+name)
        if summary.get('status')=='complete' and declared is None:raise ValueError('Complete checkpoint is unbound: '+name)
        result.append(dict(job=name,state='saved',path=name+'/checkpoint.pt',bytes=len(raw),sha256=digest,binding='summary_digest' if declared else 'retained_partial_failed_attempt'))
    return result


def integration_roster():
    return [dict(dataset=ds,arm=arm,repeat=0) for ds,order in (('deepfluoro',('fourier2','cached')),('femur',('cached','fourier2'))) for arm in order]


def main_roster():
    return [dict(dataset=ds,arm=arm,repeat=repeat) for repeat in (0,1) for ds,order in (('deepfluoro',('fourier2','cached')),('femur',('cached','fourier2'))) for arm in (order if repeat==0 else tuple(reversed(order)))]


def allocator_environment(env):
    if env.get('PYTORCH_CUDA_ALLOC_CONF')!=ALLOCATOR or env.get('PYTORCH_ALLOC_CONF') not in (None,'',ALLOCATOR):raise ValueError('Allocator missing or conflicting')
    return ALLOCATOR


def paired_work(rows):
    from experiments.fourier_training_speed import pair_valid
    try:
        if not rows:return False
        for r in rows:
            if r['environment']['allocator']!=ALLOCATOR or any(not isinstance(r[k],(int,float)) or isinstance(r[k],bool) or not math.isfinite(r[k]) or r[k]<=0 for k in ('whole_job_s','training_loop_s','setup_s')):return False
            if any(r[k] is not True for k in ('finite','kept_positive','parameters_changed')):return False
        if any(any(r[k]!=rows[0][k] for r in rows) for k in ('identity','upstream_identity','diffdrr_source','gpu_uuid')):return False
        for phase,ds in {(r['phase'],r['dataset']) for r in rows}:
            group=[r for r in rows if (r['phase'],r['dataset'])==(phase,ds)]
            for key in ('initial_model_sha256','initial_optimizer_sha256','initial_scheduler_sha256','input_sha256','pose_contrast_sha256','validation_sha256'):
                if any(r[key]!=group[0][key] for r in group):return False
            for repeat in {r['repeat'] for r in group}:
                pair=[r for r in group if r['repeat']==repeat]
                if len(pair)!=2 or {r['arm'] for r in pair}!={'cached','fourier2'} or not pair_valid(*pair):return False
        return True
    except (KeyError,TypeError,ValueError):return False


def admit(rows,*,remaining_s):
    result=dict(run_main=False,reason='incomplete_or_unpaired_integration',remaining_s=remaining_s,estimated_main_s=None,estimated_workers_s=[])
    try:
        keys=lambda values:[(r['dataset'],r['arm'],r['repeat']) for r in values]
        if keys(rows)!=keys(integration_roster()) or any(r['phase']!='pilot' or r['steps']!=32 for r in rows) or not paired_work(rows):return result
        estimates=[1.5*(r['whole_job_s']+468*r['training_loop_s']/32) for r in rows]
        total=2*sum(estimates)+120.
        result.update(estimated_main_s=total,estimated_workers_s=estimates)
        if max(estimates)>1800:result['reason']='projected_worker_timeout'
        elif not math.isfinite(remaining_s) or total>remaining_s:result['reason']='insufficient_remaining_budget'
        else:result.update(run_main=True,reason='complete_paired_integration_and_cost_fit')
    except (KeyError,TypeError,ValueError):pass
    return result


def complete(rows,admitted):
    try:
        expected=[dict(r,phase='pilot',steps=32) for r in integration_roster()]+[dict(r,phase='main',steps=500) for r in main_roster()]
        keys=lambda values:[(r['phase'],r['dataset'],r['repeat'],r['arm'],r['steps']) for r in values]
        return admitted and keys(rows)==keys(expected) and all(r['status']=='complete' for r in rows) and paired_work(rows)
    except (KeyError,TypeError,ValueError):return False


def reports_complete(reports):
    expected={('pilot',ds,0) for ds in ('deepfluoro','femur')}|{('main',ds,repeat) for ds in ('deepfluoro','femur') for repeat in (0,1)}
    try:
        return len(reports)==6 and {(r['phase'],r['dataset'],r['repeat']) for r in reports}==expected and all(r['baseline']=='cached' and r['arm']=='fourier2' and r['paired'] is True and r['quality_status'] in ('observed','unavailable') and any(r['quality_within_limits'] is v for v in (True,False,None)) and all(math.isfinite(r[k]) and r[k]>0 for k in ('setup_loop_speedup','whole_job_speedup')) for r in reports)
    except (KeyError,TypeError,ValueError):return False
