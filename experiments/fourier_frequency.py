"""Frozen image-frequency intervention and complete gradient-gate accounting."""
import math
import os
import statistics
import torch
import torch.nn.functional as F
from experiments.learning_protocol import qualifies

SIGMAS=(0,2,4,8)
RENDERERS=('spatial500','spatial250','fourier')
FD_STEPS=((.00025,.025),(.0005,.05))


def configure_threads():
    if os.environ.get('OMP_NUM_THREADS')!='2' or os.environ.get('MKL_NUM_THREADS')!='2':raise ValueError('Explicit OMP/MKL threads2 required')
    torch.set_num_threads(2)
    if torch.get_num_threads()!=2:raise RuntimeError('Requested Torch threads2 did not apply')


def blur_image(image,sigma):
    if image.ndim!=4 or not image.is_floating_point() or not math.isfinite(sigma) or sigma<0:
        raise ValueError('Expected BCHW floating image and finite nonnegative sigma')
    if sigma==0:return image
    radius=math.ceil(3*sigma)
    if min(image.shape[-2:])<=radius:raise ValueError('Reflection support exceeds image extent')
    x=torch.arange(-radius,radius+1,device=image.device,dtype=image.dtype)
    kernel=torch.exp(-.5*(x/sigma).square());kernel=kernel/kernel.sum();channels=image.shape[1]
    h=kernel.reshape(1,1,1,-1).expand(channels,1,1,-1)
    v=kernel.reshape(1,1,-1,1).expand(channels,1,-1,1)
    return F.conv2d(F.pad(F.conv2d(F.pad(image,(radius,radius,0,0),mode='reflect'),h,groups=channels),(0,0,radius,radius),mode='reflect'),v,groups=channels)


def roster():
    return [dict(renderer=r,sigma=s,range_index=i,contrast=c) for r in RENDERERS for s in SIGMAS for i in range(3) for c in (1.,5.,10.)]


def _vector(value):
    if not isinstance(value,list) or len(value)!=6 or any(isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) for v in value):raise ValueError('Expected six finite derivative components')
    return value


def _norm(v):return math.sqrt(sum(x*x for x in v))
def _cos(a,b):
    n=_norm(a)*_norm(b)
    return sum(x*y for x,y in zip(a,b))/n if n>0 else 0.
def _close(a,b):return all(_norm([x-y for x,y in zip(a[k:k+3],b[k:k+3])])<=max(1e-8,1e-4*_norm(b[k:k+3])) for k in (0,3))


def evidence(row,reference=None):
    """Recompute every scientific gate from raw vectors, never derived booleans."""
    failed=dict(numerically_finite=False,finite=False,fd_pass=False,signal_resolved=False,reference_link=False,backend_valid=False,rotation_cosine=None,translation_cosine=None,evidence_error='missing_or_malformed_raw_evidence')
    if row.get('status')!='complete':return failed
    try:
        a=row['alignment'];gf=_vector(a['grad_fourier']);gs=_vector(a['grad_spatial'])
        ref=gs if reference is None else _vector(reference)
        sweep=row['sweep']
        if not isinstance(sweep,list) or len(sweep)!=2 or [(r['eps_rotation_rad'],r['eps_translation_mm']) for r in sweep]!=list(FD_STEPS):raise ValueError('Exact two-step FD roster required')
        if not isinstance(row['image_ncc'],(int,float)) or not math.isfinite(row['image_ncc']):raise ValueError('Nonfinite image control')
        numeric=all(_norm(g[k:k+3])>=1e-8 for g in (gf,gs,ref) for k in (0,3));ratios=[_norm(gf[k:k+3])/max(_norm(gs[k:k+3]),1e-30) for k in (0,3)]
        signal=numeric and all(.1<=r<=10 for r in ratios)
        fd=[]
        for entry in sweep:
            auto=_vector(entry['grad_autograd']);v=_vector(entry['grad_finite_diff']);groups=[]
            for k in (0,3):
                g=gf[k:k+3];d=v[k:k+3];norm=_norm(d);error=_norm([x-y for x,y in zip(g,d)])/max(norm,1e-30)
                groups.append(dict(fd_norm=norm,cosine=_cos(g,d),relative_l2=error,resolved=norm>=1e-8))
            component=max(abs(g-vv)/max(abs(vv),1e-6) for g,vv in zip(gf,v))
            passed=_close(auto,gf) and component<=.25 and all(g['resolved'] and g['cosine']>=.99 and g['relative_l2']<=.25 for g in groups)
            fd.append(dict(passed=passed,component_relative_error=component,groups=groups,alignment_autograd_consistent=_close(auto,gf)))
        receipts=row.get('dispatch_receipts',[])
        backend=row['renderer']!='fourier' or (len(receipts)==28 and [r.get('phase') for r in receipts]==['alignment']+['fd']*26+['image'] and all(r.get('triton_slice',0)>0 and r.get('triton_warp',0)>0 and r.get('torch_slice',0)==0 and r.get('torch_warp',0)==0 for r in receipts))
        linked=_close(gs,ref) and (row['renderer']!='spatial500' or _close(gf,gs));fd_pass=all(d['passed'] for d in fd)
        conv=_norm([x-y for x,y in zip(sweep[0]['grad_finite_diff'],sweep[1]['grad_finite_diff'])])/max(_norm(sweep[0]['grad_finite_diff']),1e-30)
        return dict(numerically_finite=bool(numeric),finite=bool(numeric and signal and backend and linked and fd_pass),fd_pass=fd_pass,signal_resolved=signal,reference_link=linked,backend_valid=backend,
            rotation_cosine=_cos(gf[:3],gs[:3]),translation_cosine=_cos(gf[3:],gs[3:]),magnitude_ratios=ratios,fd_diagnostics=fd,fd_step_relative_change=conv,evidence_error=None)
    except (KeyError,TypeError,ValueError,OverflowError):return failed


def reconcile(rows,reason):
    """Exactly one terminal record per frozen identity, including killed workers."""
    keys=('renderer','sigma','range_index','contrast');groups={}
    for r in rows:
        try:key=tuple(r[k] for k in keys);groups.setdefault(key,[]).append(r)
        except (KeyError,TypeError):continue
    out=[]
    for identity in roster():
        values=groups.get(tuple(identity[k] for k in keys),[])
        if len(values)==1 and values[0].get('status') in ('complete','failed','not_returned','invalid_evidence'):out.append(values[0])
        else:out.append(dict(identity,status='invalid_evidence' if values else 'not_returned',failure_code='duplicate_or_invalid_record' if values else 'no_terminal_worker_record',error=reason))
    return out


def summarize_band(rows,sigma):
    if sigma not in SIGMAS:raise ValueError('Undeclared sigma')
    def key(r):return tuple(r[k] for k in ('renderer','sigma','range_index','contrast'))
    try:complete=len(rows)==108 and sorted(map(key,rows))==sorted(map(key,roster()))
    except (KeyError,TypeError):complete=False
    refs={(r.get('sigma'),r.get('range_index'),r.get('contrast')):r.get('alignment',{}).get('grad_spatial') for r in rows if isinstance(r,dict) and r.get('renderer')=='spatial500' and r.get('status')=='complete'}
    def score(renderer,band=sigma):
        selected=sorted([r for r in rows if isinstance(r,dict) and r.get('renderer')==renderer and r.get('sigma')==band],key=lambda r:(r.get('range_index'),r.get('contrast')))
        derived=[evidence(r,refs.get((band,r.get('range_index'),r.get('contrast')))) if (band,r.get('range_index'),r.get('contrast')) in refs else evidence({}) for r in selected]
        numeric=complete and len(derived)==9 and all(r['numerically_finite'] for r in derived)
        qualified=complete and len(derived)==9 and qualifies(derived)
        return dict(qualified=bool(qualified),records=len(selected),fd_pass=sum(r['fd_pass'] for r in derived),
            median_rotation_cosine=statistics.median(r['rotation_cosine'] for r in derived) if numeric else None,
            median_translation_cosine=statistics.median(r['translation_cosine'] for r in derived) if numeric else None),derived
    reference,_=score('spatial500');candidate,values=score('fourier');spatial,_=score('spatial250');baseline,basevalues=score('fourier',0)
    comparable=complete and len(values)==len(basevalues)==9 and all(v['numerically_finite'] for v in values+basevalues)
    rot_delta=statistics.median(a['rotation_cosine']-b['rotation_cosine'] for a,b in zip(values,basevalues)) if comparable else None
    trans_delta=statistics.median(a['translation_cosine']-b['translation_cosine'] for a,b in zip(values,basevalues)) if comparable else None
    improves=bool(sigma>0 and comparable and rot_delta>=.05 and trans_delta>=0)
    shifts=[]
    for i in range(3):
        for c in (1.,5.,10.):
            try:
                current=_vector(refs[sigma,i,c]);original=_vector(refs[0,i,c]);shifts.append([_cos(current[:3],original[:3]),_cos(current[3:],original[3:])])
            except (KeyError,ValueError,TypeError):pass
    objective_shift=dict(rotation_cosine_to_sigma0=statistics.median(v[0] for v in shifts),translation_cosine_to_sigma0=statistics.median(v[1] for v in shifts)) if len(shifts)==9 else None
    absolute=reference['qualified'] and candidate['qualified']
    return dict(sigma=sigma,complete_roster=complete,reference_reliable=reference['qualified'],candidate=candidate,spatial250=spatial,
        absolute_qualified=absolute,improves_over_sigma0=improves,native_objective_shift=objective_shift,paired_rotation_cosine_delta=rot_delta,paired_translation_cosine_delta=trans_delta,qualified=absolute and improves,
        reason='incomplete' if not complete else 'unreliable_reference' if not reference['qualified'] else 'candidate_failed' if not candidate['qualified'] else 'no_frequency_improvement' if not improves else 'qualified')
