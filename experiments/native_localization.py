"""Separate local FP64/renderer/image diagnostics; no old verdict is replaced."""
import math
import torch
from experiments.derivative_resolution import STEPS,EPS32,EPS64,sample_derivatives,assess,close

ARMS=('reference64','local64','renderer_mse64','image_loss64')
LOCAL_STEPS=tuple((a/100,b/100) for a,b in STEPS)
IMAGE_STEPS=tuple((2.5e-7*2**k,2.5e-7*2**k) for k in range(8))


def recipe(arm):
    if arm not in ARMS:raise ValueError('Unknown localization arm')
    return (STEPS,EPS32) if arm=='reference64' else (IMAGE_STEPS,EPS64) if arm=='image_loss64' else (LOCAL_STEPS,EPS64)


def axes_report(raw,arm,check=None):
    steps,epsilon=recipe(arm);check=check or assess(raw,steps=steps,epsilon=epsilon)
    indices=check.get('selected_indices',[]);rows=[];scale=max(1.,abs(raw['loss']),*(abs(x) for r in raw['sweep'] for x in r['plus']+r['minus']))
    noise=check.get('repeat_drift',0);floor=max(64*epsilon*scale,4*noise)
    for axis in range(6):
        evidence=[]
        for j in indices:
            s=raw['sweep'][j];h=steps[j][axis>=3];a=s['plus'][axis];b=s['minus'][axis];delta=a-b;fd=delta/(2*h);g=raw['gradient'][axis]
            signal=abs(delta)>floor and abs(fd)>=1e-8
            side=2*abs(a+b-2*raw['loss'])<=.1*abs(delta)+8*(epsilon*scale+noise)
            agree=abs(g-fd)<=.1*abs(fd)+floor/(2*h) and g*fd>0
            evidence.append(dict(step_index=j,signal_resolved=signal,one_sided_consistent=side,autograd_agrees=agree))
        rows.append(dict(axis=axis,unit='dimensionless' if arm=='image_loss64' else 'rad' if axis<3 else 'mm',resolved_consistent=len(evidence)==3 and all(e['signal_resolved'] and e['one_sided_consistent'] and e['autograd_agrees'] for e in evidence),checks=evidence))
    return dict(all_six_resolved_consistent=all(r['resolved_consistent'] for r in rows),axes=rows)


def crossed(raw,arm):
    steps,_=recipe(arm)
    return {name:assess(raw,steps=steps,epsilon=eps) for name,eps in (('eps32',EPS32),('eps64',EPS64))}


def interpretation(pair,historical_matched):
    if not historical_matched:return 'uninterpretable_reference_mismatch'
    cross={a:crossed(pair[a]['derivatives'],a) for a in ('reference64','local64')}
    if any(v['state'] in ('invalid_evidence','unstable_repeat') for c in cross.values() for v in c.values()):return 'uninterpretable_invalid_or_unstable'
    r32=cross['reference64']['eps32']['passed'];r64=cross['reference64']['eps64']['passed'];l32=cross['local64']['eps32']['passed'];l64=cross['local64']['eps64']['passed']
    if r32 and l64:return 'reference_and_local_group_consistent'
    if not r32 and r64 and l64:return 'floor_policy_sensitive_at_reference_steps'
    if not r64 and l64:return 'step_range_sensitive_at_eps64'
    if not r32 and l32:return 'step_range_sensitive_at_eps32'
    return 'joint_or_unresolved_sensitivity'


def measure(function,arm,*,device):
    steps,epsilon=recipe(arm)
    raw=sample_derivatives(function,device=device,dtype=torch.float64,steps=steps)
    return raw,assess(raw,steps=steps,epsilon=epsilon)


def image_basis(image):
    if image.ndim!=4 or image.shape[:2]!=(1,1) or image.dtype!=torch.float64 or not torch.isfinite(image).all():raise ValueError('Expected finite single-channel double image')
    y,x=torch.meshgrid(torch.linspace(-1,1,image.shape[-2],device=image.device,dtype=image.dtype),torch.linspace(-1,1,image.shape[-1],device=image.device,dtype=image.dtype),indexing='ij')
    vectors=torch.stack((torch.ones_like(x),torch.sin(math.pi*x),torch.cos(math.pi*y),torch.sin(math.pi*(x+y)),torch.cos(math.pi*(x-y)),torch.sin(2*math.pi*x)*torch.cos(math.pi*y)))[:,None,None]
    vectors=vectors*(image>0)[None];rms=vectors.square().mean(dim=(1,2,3,4),keepdim=True).sqrt();scale=image.square().mean().sqrt()
    if not bool((rms>1e-12).all()) or not bool(scale>1e-12):raise ValueError('Image tangent basis unresolved')
    return vectors/rms*scale


def calibration64(device):
    rows=[]
    for arm in ('local64','image_loss64'):
        for mode in MODES:
            g=torch.tensor([1.,.1,-.7,.03,.01,.02],device=device,dtype=torch.float64)
            def fn(x):
                if mode=='constant':return 1.+x.sum()*0
                if mode=='cancelled':return 1.+1e-12*x.sum()
                if mode in ('offset_cancelled','offset_resolved'):return (1e12 if mode=='offset_cancelled' else 1e6)+x.sum()
                if mode=='weak_kink':return .25+x[0]-.7*x[2]+(g[3:]*x[3:]).sum()+.005*x[1].abs()
                value=.25+(g*x).sum()+.01*x.square().sum()
                if mode=='nonlinear':value=value+(torch.sin(x)-x).sum()
                if mode=='kink':value=value+.25*x[0].abs()
                if mode=='multikink':
                    knots=torch.tensor([-.08,-.02,-.008,-.003,-.0015,-.0005,.0005,.0015,.003,.008,.02,.08],device=device,dtype=x.dtype)
                    value=value+.05*((x[4]-knots).abs()-knots.abs()).sum()
                if mode in ('wrong_scale','erased_group','weak_component'):
                    wrong=1.15*g if mode=='wrong_scale' else g+torch.tensor([0.,.05,0.,0.,0.,0.],device=device,dtype=x.dtype) if mode=='weak_component' else torch.cat((g[:3],g[3:]*0))
                    right=(g*x).sum();alternative=(wrong*x).sum();value=value-right+right.detach()+alternative-alternative.detach()
                return value
            raw,check=measure(fn,arm,device=device)
            expected=calibration_state(mode)
            row=dict(arm=arm,mode=mode,raw=raw,assessment=check,axis_report=axes_report(raw,arm,check),expected_state=expected)
            if mode=='multikink':
                cr,cc=measure(fn,'reference64',device=device);row['coarse_control']=dict(raw=cr,assessment=cc)
            rows.append(row)
    if not validate_calibration(rows):raise RuntimeError('Local FP64 calibration failed')
    return rows


def validate_calibration(rows):
    expected=[(a,m) for a in ('local64','image_loss64') for m in MODES]
    try:
        if [(r['arm'],r['mode']) for r in rows]!=expected:return False
        for r in rows:
            steps,epsilon=recipe(r['arm']);computed=assess(r['raw'],steps=steps,epsilon=epsilon)
            wanted=calibration_state(r['mode'])
            if computed!=r['assessment'] or computed['state']!=wanted or r['expected_state']!=wanted:return False
            if any(abs(a-b)>1e-10 for a,b in zip(r['raw']['gradient'],calibration_gradient(r['mode']))):return False
            if r.get('axis_report')!=axes_report(r['raw'],r['arm'],computed):return False
            if r['mode']=='weak_kink' and r['axis_report']['all_six_resolved_consistent']:return False
            if r['mode']=='multikink':
                coarse=r['coarse_control'];cc=assess(coarse['raw'])
                if coarse['assessment']!=cc or cc['state']!='unresolved_kink_or_curvature':return False
            if r['mode'] in ('wrong_scale','erased_group','weak_component'):
                clean=next(v for v in rows if v['arm']==r['arm'] and v['mode']=='smooth')['raw']
                pairs=[(clean['loss'],r['raw']['loss'])]+[(x,y) for a,b in zip(clean['sweep'],r['raw']['sweep']) for key in ('plus','minus') for x,y in zip(a[key],b[key])]
                if any(abs(a-b)>8*EPS64*max(1.,abs(a),abs(b)) for a,b in pairs):return False
        return True
    except (KeyError,TypeError,ValueError):return False


MODES=('smooth','nonlinear','wrong_scale','erased_group','kink','weak_kink','constant','cancelled','offset_cancelled','offset_resolved','weak_component','multikink')


def calibration_state(mode):
    return 'passed' if mode in ('smooth','nonlinear','weak_kink','offset_resolved','multikink') else 'unresolved_kink_or_curvature' if mode=='kink' else 'unresolved_fd' if mode in ('constant','cancelled','offset_cancelled') else 'autograd_mismatch'


def calibration_gradient(mode):
    g=[1.,.1,-.7,.03,.01,.02]
    if mode=='constant':return [0.]*6
    if mode=='cancelled':return [1e-12]*6
    if mode in ('offset_cancelled','offset_resolved'):return [1.]*6
    if mode=='weak_kink':return [1.,0.,-.7,.03,.01,.02]
    if mode=='wrong_scale':return [1.15*v for v in g]
    if mode=='weak_component':return [1.,.15,-.7,.03,.01,.02]
    if mode=='erased_group':return g[:3]+[0.]*3
    return g


def validate_rows(rows,cases):
    expected={r['id']:r for r in cases}
    if len(rows)!=4*len(cases) or sorted((r['case_id'],r['arm']) for r in rows)!=sorted((r['id'],a) for r in cases for a in ARMS):raise ValueError('Localization roster differs')
    for row in rows:
        steps,epsilon=recipe(row['arm'])
        if row.get('status')!='complete' or row.get('input_kind')!=('image_basis' if row['arm']=='image_loss64' else 'pose') or row.get('dtype_calls')!=99 or row.get('dtype_receipt')!=dict(theta='torch.float64',input='torch.float64',prediction='torch.float64',objective='torch.float64') or row.get('target_sha256')!=expected[row['case_id']]['target_sha256'] or row.get('assessment')!=assess(row['derivatives'],steps=steps,epsilon=epsilon) or row['assessment']['state']=='invalid_evidence':raise ValueError('Localization raw/dtype/target evidence differs')
        if row.get('axis_report')!=axes_report(row['derivatives'],row['arm'],row['assessment']) or row.get('crossed')!=crossed(row['derivatives'],row['arm']):raise ValueError('Axis or crossed readout differs')
        if row.get('target_dtype')!='torch.float32' or row.get('target_shape')!=[1,1,128,128] or row.get('units')!=('dimensionless_basis_groups' if row['arm']=='image_loss64' else 'rad_mm_pose_groups'):raise ValueError('Target or units differ')
        trace=row.get('precision_trace',{})
        if not isinstance(trace,dict) or trace.get('valid') is not True or trace.get('scope')!='dependent_forward_arithmetic' or trace.get('violations')!=[] or trace.get('dependent_operators',0)<=0 or trace.get('parameter_dependent_operators',0)<=0 or len(trace.get('operator_sha256',''))!=64:raise ValueError('Operation precision audit missing/invalid')
        if row.get('boundary_calls')!=99 or row.get('boundary_receipt')!={k:'torch.float64' for k in ('renderer','blur_pred','blur_target','transform_pred','transform_target','ncc_or_mse')}:raise ValueError('Layer boundary precision differs')
    for case in cases:
        pair={r['arm']:r['derivatives'] for r in rows if r['case_id']==case['id']}
        if abs(pair['reference64']['loss']-pair['local64']['loss'])>1e-12 or not close(pair['reference64']['gradient'],pair['local64']['gradient']):raise ValueError('Reference/local nominal objective differs')
    return True
