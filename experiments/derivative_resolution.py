"""Independent, FD-selected convergence checks; old strict gates are untouched."""
import math
import statistics
import torch
from experiments.learning_protocol import qualifies

STEPS=tuple((.000025*2**k,.0025*2**k) for k in range(8))
SIGMAS=(0,2,8)
EPS32=2**-23
EPS64=2**-52


def valid_steps(steps):
    try:
        return isinstance(steps,(tuple,list)) and len(steps)==8 and all(isinstance(s,(tuple,list)) and len(s)==2 and all(isinstance(v,(int,float)) and not isinstance(v,bool) and math.isfinite(v) and v>0 for v in s) for s in steps) and all(steps[i+1][j]==2*steps[i][j] for i in range(7) for j in (0,1))
    except (TypeError,OverflowError):return False


def roster():
    return [dict(renderer=r,sigma=s,base_index=b,range_index=i,contrast=c)
            for r in ('spatial500','fourier') for s in SIGMAS for b in range(2)
            for i in range(3) for c in (1.,5.,10.)]


def sample_derivatives(function,*,device,dtype=torch.float32,steps=STEPS):
    """Store actual function values, not just a precomputed derivative verdict."""
    if not valid_steps(steps):raise ValueError('Eight positive finite FD step pairs required')
    x=torch.zeros(6,device=device,dtype=dtype,requires_grad=True)
    value=function(x)
    gradient=torch.autograd.grad(value,x)[0].detach().cpu().double().tolist()
    with torch.no_grad():
        repeats=[float(function(torch.zeros_like(x))) for _ in range(2)]
        rows=[]
        for er,et in steps:
            plus=[];minus=[]
            for axis in range(6):
                delta=torch.zeros_like(x);delta[axis]=er if axis<3 else et
                plus.append(float(function(delta)));minus.append(float(function(-delta)))
            rows.append(dict(eps_rotation_rad=er,eps_translation_mm=et,plus=plus,minus=minus))
    return dict(loss=float(value.detach()),gradient=gradient,repeats=repeats,sweep=rows)


def calibration(device):
    rows=[]
    for mode in ('correct32','correct64','nonlinear','wrong_sign','wrong_scale','near_scale','weak_component','erased_translation','kink','constant','cancelled','offset_cancelled'):
        dtype=torch.float64 if mode=='correct64' else torch.float32
        g=torch.tensor([1.,1e-4,-.7,.03,-.000002,.02],device=device,dtype=dtype)
        def loss(x):
            if mode in ('constant','cancelled','offset_cancelled'):return (1e6 if mode=='offset_cancelled' else 1.)+(0. if mode=='constant' else 1. if mode=='offset_cancelled' else 1e-12)*x.sum()
            value=.25+(g*x).sum()+.01*x.square().sum()
            if mode=='nonlinear':value=value+(torch.sin(x)-x).sum()
            if mode=='kink':value=value+.25*x[0].abs()
            if mode.startswith('wrong') or mode in ('erased_translation','near_scale','weak_component'):
                wrong=-g if mode=='wrong_sign' else 1.5*g if mode=='wrong_scale' else 1.15*g if mode=='near_scale' else g+torch.tensor([0.,.05,0.,0.,0.,0.],device=device,dtype=dtype) if mode=='weak_component' else torch.cat((g[:3],g[3:]*0))
                correct=(g*x).sum();alternative=(wrong*x).sum()
                value=value-correct+correct.detach()+alternative-alternative.detach()
            return value
        raw=sample_derivatives(loss,device=device,dtype=dtype)
        rows.append(dict(mode=mode,expected_pass=mode.startswith('correct') or mode=='nonlinear',raw=raw,assessment=assess(raw)))
    if not validate_calibration(rows):raise RuntimeError('Analytic gradient calibration failed')
    return rows


def validate_calibration(rows):
    modes=('correct32','correct64','nonlinear','wrong_sign','wrong_scale','near_scale','weak_component','erased_translation','kink','constant','cancelled','offset_cancelled')
    try:
        g=[1.,1e-4,-.7,.03,-.000002,.02]
        if [r['mode'] for r in rows]!=list(modes):return False
        for r in rows:
            mode=r['mode'];positive=mode.startswith('correct') or mode=='nonlinear';a=assess(r['raw'])
            state='passed' if positive else 'unresolved_kink_or_curvature' if mode=='kink' else 'unresolved_fd' if mode in ('constant','cancelled','offset_cancelled') else 'autograd_mismatch'
            if r['expected_pass']!=positive or r['assessment']!=a or a['state']!=state:return False
            if positive and any(abs(x-y)>1e-6 for x,y in zip(finite_vector(r['raw']['gradient']),g)):return False
            if state=='autograd_mismatch' and len(a['selected_indices'])!=3:return False
        return True
    except (KeyError,TypeError):return False


def norm(v):return math.sqrt(sum(x*x for x in v))
def cosine(a,b):return sum(x*y for x,y in zip(a,b))/max(norm(a)*norm(b),1e-30)
def close(a,b):return all(norm([x-y for x,y in zip(a[k:k+3],b[k:k+3])])<=max(1e-8,1e-4*norm(b[k:k+3])) for k in (0,3))


def finite_vector(v,n=6):
    if not isinstance(v,list) or len(v)!=n or any(isinstance(x,bool) or not isinstance(x,(int,float)) or not math.isfinite(x) for x in v):raise ValueError('Malformed finite vector')
    return v


def assess(record,*,steps=STEPS,epsilon=EPS32):
    """Select FD plateau first, then compare autograd. No epsilon rescue by AD."""
    out=dict(passed=False,state='invalid_evidence',selected_indices=[],fd_vectors=[])
    try:
        if not valid_steps(steps) or epsilon not in (EPS32,EPS64):return out
        gradient=finite_vector(record['gradient']);baseline=finite_vector([record['loss']]+finite_vector(record['repeats'],2),3)
        rows=record['sweep']
        if not isinstance(rows,list) or len(rows)!=len(steps) or [(s['eps_rotation_rad'],s['eps_translation_mm']) for s in rows]!=list(steps):return out
        raw=baseline[:];differences=[];vectors=[]
        for row,(er,et) in zip(rows,steps):
            a=finite_vector(row['plus']);b=finite_vector(row['minus']);raw+=a+b
            delta=[x-y for x,y in zip(a,b)];differences.append(delta)
            vectors.append([v/(2*(er if i<3 else et)) for i,v in enumerate(delta)])
        scale=max(1.,max(abs(x) for x in raw));noise=max(abs(v-baseline[0]) for v in baseline)
        resolution=max(64*epsilon*scale,4*noise)
        out.update(fd_vectors=vectors,repeat_drift=noise,loss_difference_resolution=resolution)
        if noise>8*epsilon*max(1.,abs(baseline[0])):return dict(out,state='unstable_repeat')
        selected=[]
        for start in range(len(steps)-2):
            indices=list(range(start,start+3))
            signal=all(norm(vectors[j][k:k+3])>=1e-8 and norm(differences[j][k:k+3])>resolution for j in indices for k in (0,3))
            stable=all(norm([a-b for a,b in zip(vectors[j][k:k+3],vectors[j+1][k:k+3])])/max(norm(vectors[j][k:k+3]),norm(vectors[j+1][k:k+3]),1e-30)<=.05 for j in indices[:-1] for k in (0,3))
            if signal and stable:selected=indices;break
        if not selected:return dict(out,state='unresolved_fd')
        one_sided=[]
        for j in selected:
            for k in (0,3):
                second=[rows[j]['plus'][i]+rows[j]['minus'][i]-2*baseline[0] for i in range(k,k+3)]
                asym=2*norm(second);bound=.1*norm(differences[j][k:k+3])+8*math.sqrt(3)*(epsilon*scale+noise)
                one_sided.append(dict(step_index=j,group='rotation' if k==0 else 'translation',asymmetry_numerator=asym,noise_and_curvature_bound=bound,passed=asym<=bound))
        out.update(selected_indices=selected,one_sided=one_sided)
        if not all(d['passed'] for d in one_sided):return dict(out,state='unresolved_kink_or_curvature')
        diagnostics=[]
        for j in selected:
            for k in (0,3):
                a=gradient[k:k+3];d=vectors[j][k:k+3];n=norm(d)
                error=norm([x-y for x,y in zip(a,d)])/max(n,1e-30)
                component=all(abs(x-y)<=.01*n+.1*abs(y) for x,y in zip(a,d))
                diagnostics.append(dict(step_index=j,group='rotation' if k==0 else 'translation',relative_l2=error,cosine=cosine(a,d),component_bound_pass=component,passed=norm(a)>=1e-8 and error<=.1 and cosine(a,d)>=.995 and component))
        passed=all(d['passed'] for d in diagnostics)
        return dict(out,group_diagnostics=diagnostics,passed=passed,state='passed' if passed else 'autograd_mismatch')
    except (KeyError,TypeError,ValueError,OverflowError,ZeroDivisionError):return out


def reconcile(rows,reason):
    keys=('renderer','sigma','base_index','range_index','contrast');groups={}
    for r in rows:
        try:groups.setdefault(tuple(r[k] for k in keys),[]).append(r)
        except (KeyError,TypeError):continue
    result=[]
    for identity in roster():
        values=groups.get(tuple(identity[k] for k in keys),[])
        result.append(values[0] if len(values)==1 and values[0].get('status') in ('complete','failed','not_returned','invalid_evidence') else dict(identity,status='invalid_evidence' if values else 'not_returned',error=reason))
    return result


def evidence(row,reference=None):
    failed=dict(finite=False,evidence_error='missing_or_malformed_raw_evidence')
    try:
        if row.get('status')!='complete':return failed
        a=row['alignment'];gf=finite_vector(a['grad_fourier']);gs=finite_vector(a['grad_spatial']);ref=finite_vector(reference)
        check=assess(row['derivatives']);g=finite_vector(row['derivatives']['gradient'])
        if not math.isfinite(row['image_ncc']) or check['state']=='invalid_evidence':return failed
        receipts=row['dispatch_receipts']
        backend=row['renderer']!='fourier' or (len(receipts)==101 and [r.get('phase') for r in receipts]==['alignment']+['fd']*99+['image'] and all(r.get('triton_slice',0)>0 and r.get('triton_warp',0)>0 and r.get('torch_slice',0)==0 and r.get('torch_warp',0)==0 for r in receipts) and row.get('backward_receipt')==dict(triton_slice_backward=2,triton_warp_backward=2))
        ratios=[norm(gf[k:k+3])/max(norm(gs[k:k+3]),1e-30) for k in (0,3)]
        signal=all(norm(v[k:k+3])>=1e-8 for v in (gf,gs,ref) for k in (0,3)) and all(.1<=r<=10 for r in ratios)
        linked=close(gf,g) and close(gs,ref) and (row['renderer']!='spatial500' or close(gf,gs))
        return dict(finite=bool(check['passed'] and signal and backend and linked),evidence_error=None,derivative_check=check,signal_resolved=signal,backend_valid=backend,reference_link=linked,magnitude_ratios=ratios,rotation_cosine=cosine(gf[:3],gs[:3]),translation_cosine=cosine(gf[3:],gs[3:]))
    except (KeyError,TypeError,ValueError,OverflowError):return failed


def bind_row(row,previous):
    keys=('sigma','base_index','range_index','contrast')
    ref=row['alignment']['grad_spatial'] if row['renderer']=='spatial500' else next((r['alignment']['grad_spatial'] for r in previous if r['renderer']=='spatial500' and all(r[k]==row[k] for k in keys) and r['status']=='complete'),None)
    return dict(row,**evidence(row,ref))


def summarize_band(rows,sigma):
    keys=('renderer','sigma','base_index','range_index','contrast')
    try:complete=len(rows)==108 and sorted(tuple(r[k] for k in keys) for r in rows)==sorted(tuple(r[k] for k in keys) for r in roster())
    except (KeyError,TypeError):complete=False
    refs={(r.get('sigma'),r.get('base_index'),r.get('range_index'),r.get('contrast')):r.get('alignment',{}).get('grad_spatial') for r in rows if r.get('renderer')=='spatial500' and r.get('status')=='complete'}
    def score(renderer,band):
        selected=sorted([r for r in rows if r.get('renderer')==renderer and r.get('sigma')==band],key=lambda r:(r.get('base_index'),r.get('range_index'),r.get('contrast')))
        derived=[evidence(r,refs.get((band,r.get('base_index'),r.get('range_index'),r.get('contrast')))) for r in selected]
        numeric=len(derived)==18 and all(r.get('evidence_error') is None for r in derived)
        return dict(qualified=bool(complete and numeric and qualifies(derived)),records=len(selected),passed=sum(r.get('finite',False) for r in derived),median_rotation_cosine=statistics.median(r['rotation_cosine'] for r in derived) if numeric else None,median_translation_cosine=statistics.median(r['translation_cosine'] for r in derived) if numeric else None,states={s:sum(r.get('derivative_check',{}).get('state')==s for r in derived) for s in ('passed','unresolved_fd','unresolved_kink_or_curvature','unstable_repeat','autograd_mismatch','invalid_evidence')}),derived
    ref,_=score('spatial500',sigma);candidate,values=score('fourier',sigma);_,base=score('fourier',0);_,base_ref=score('spatial500',0)
    comparable=len(values)==len(base)==18 and all(v.get('evidence_error') is None for v in values+base)
    rot=statistics.median(a['rotation_cosine']-b['rotation_cosine'] for a,b in zip(values,base)) if comparable else None
    trans=statistics.median(a['translation_cosine']-b['translation_cosine'] for a,b in zip(values,base)) if comparable else None
    baseline_reliable=comparable and len(base_ref)==18 and all(v.get('finite') for v in base+base_ref)
    improves=bool(sigma>0 and baseline_reliable and rot>=.05 and trans>=0)
    return dict(sigma=sigma,complete_roster=complete,reference=ref,candidate=candidate,baseline_reliable=baseline_reliable,paired_rotation_delta=rot,paired_translation_delta=trans,improves=improves,qualified=ref['qualified'] and candidate['qualified'] and improves,reason='incomplete' if not complete else 'unreliable_reference' if not ref['qualified'] else 'candidate_failed' if not candidate['qualified'] else 'unreliable_baseline' if not baseline_reliable else 'no_frequency_improvement' if not improves else 'qualified')
