"""Fixed workload, paired timing and prediction-only speed experiment contracts."""
import math
import statistics
import hashlib
import json
import torch

ARMS=('native','cached','fourier2','fourier4')
POSE_ARM='pose'  # exp68: XVR's geodesic_only loss. It renders no predicted pose, so it is in none of the speed rosters.
INPUT_ARMS=('pose-fourier','pose-nanodrr')  # exp70: the same loss on training images from another renderer (training_inputs.py)
POSE_ARMS=(POSE_ARM,*INPUT_ARMS)


def render_counts(arm,updates):
    """Target and predicted-pose renders after ``updates`` updates."""
    return dict(target=updates,prediction=0 if arm in POSE_ARMS else updates)


def prepared_speed_commands(rows):
    from experiments.validation_protocol import prepared_commands
    native_flags={'--foundation','--warp'};extra={};normalized=[]
    for row in rows:
        command=row['result']['command'];flags=command[3::2];values=command[4::2]
        if len(flags)!=len(values) or len(flags)!=len(set(flags)):raise ValueError('Duplicate or malformed prepared training flags')
        options=dict(zip(flags,values))
        if not native_flags<=options.keys() or any(not isinstance(options[k],str) or not options[k] or options[k].startswith('--') for k in native_flags):raise ValueError('Missing prepared checkpoint/warp')
        extra[row['stage']]={k:options[k] for k in native_flags}
        normalized.append(dict(stage=row['stage'],result=dict(command=command[:3]+[v for k in flags if k not in native_flags for v in (k,options[k])])) )
    parsed=prepared_commands(normalized)
    return {ds:(python,dict(options,**extra[ds])) for ds,(python,options) in parsed.items()}


def pilot_roster():
    return [dict(dataset=ds,repeat=repeat,arm=arm) for ds in ('deepfluoro','femur') for repeat in (0,1) for arm in (ARMS if repeat==0 else tuple(reversed(ARMS)))]


def main_roster(selected):
    if selected not in ('fourier2','fourier4'):raise ValueError('Unknown admitted Fourier arm')
    return [dict(dataset=ds,repeat=0,arm=arm) for ds,order in (('deepfluoro',(selected,'cached')),('femur',('cached',selected))) for arm in order]


class SpeedRenderAdapter:
    def __init__(self,native,replacement,contrast,predicts=True,inputs=None):
        self.native=native;self.replacement=replacement;self.contrast=contrast;self.predicts=predicts;self.inputs=inputs
        self.counts=dict(target=0,prediction=0);self.target=None;self.pose=None;self.prediction=None
        self.target_contrast=None;self.prediction_contrast=None;self.world2grid=None;self.prediction_world2grid=None;self.prediction_pose=None

    def __call__(self,tmp,seg,world2grid,pose):
        if not torch.is_grad_enabled():
            if self.counts['prediction']!=(self.counts['target'] if self.predicts else 0):raise ValueError('Target/prediction call order differs')
            if self.inputs is not None and seg is not None:raise ValueError('Another training-image renderer cannot discard segmentation')
            result=self.native(tmp,seg,world2grid,pose) if self.inputs is None else self.inputs(tmp,pose.matrix);self.counts['target']+=1
            self.target_contrast=self.contrast();self.world2grid=world2grid.matrix.detach() if world2grid is not None else None
            self.target=tuple(v.detach() for v in result);self.pose=pose.matrix.detach();return result
        if not self.predicts:raise ValueError('Pose-only training rendered a prediction')
        if self.counts['target']!=self.counts['prediction']+1:raise ValueError('Target must precede prediction')
        self.prediction_contrast=self.contrast();self.prediction_pose=pose.matrix.detach();self.prediction_world2grid=world2grid.matrix.detach() if world2grid is not None else None
        if self.prediction_contrast!=self.target_contrast:raise ValueError('Prediction used stale contrast')
        self.counts['prediction']+=1
        if self.replacement is None:result=self.native(tmp,seg,world2grid,pose)
        else:
            if seg is not None:raise ValueError('Speed replacement cannot discard segmentation')
            contrast=self.contrast()
            if contrast is None or not math.isfinite(contrast):raise ValueError('Missing actual contrast')
            image=self.replacement(pose.matrix,contrast);mask=image>0
            result=(image,mask,mask.float().flatten(1).mean(1)>.1)
        if not result[0].requires_grad:raise ValueError('Predicted-image gradient path lost')
        self.prediction=result[0].detach();return result


def admit(rows,*,remaining_s):
    result=dict(run_main=False,selected=None,reason='incomplete_or_unpaired_pilot',valid_pilot=False,remaining_s=remaining_s,estimated_main_s=None,projections={})
    expected=pilot_roster()
    try:
        if len(rows)!=16 or {(r['dataset'],r['repeat'],r['arm']) for r in rows}!={(r['dataset'],r['repeat'],r['arm']) for r in expected}:return result
        if any(r['status']!='complete' or r['steps']!=32 or r['counts']!=dict(target=32,prediction=32,model=32) or not all(r[k] is True for k in ('finite','kept_positive','parameters_changed')) for r in rows):return result
        numeric=('setup_s','training_loop_s','whole_job_s','steady_step_s')
        if any(not isinstance(r[k],(int,float)) or not math.isfinite(r[k]) or r[k]<=0 for r in rows for k in numeric):return result
        for ds in ('deepfluoro','femur'):
            group=[r for r in rows if r['dataset']==ds]
            if any(any(r[k]!=group[0][k] for r in group) for k in ('initial_model_sha256','initial_optimizer_sha256','initial_scheduler_sha256','pose_contrast_sha256','input_sha256','validation_sha256','gpu_uuid','identity','upstream_identity','diffdrr_source')):return result
        if any(any(r[k]!=rows[0][k] for r in rows) for k in ('gpu_uuid','identity','upstream_identity','diffdrr_source')):return result
        result['valid_pilot']=True
        eligible=[]
        for arm in ('fourier2','fourier4'):
            ratios=[];estimates=[];fast=True;spread={}
            for ds in ('deepfluoro','femur'):
                native=[r for r in rows if r['dataset']==ds and r['arm']=='cached'];candidate=[r for r in rows if r['dataset']==ds and r['arm']==arm]
                fast=fast and statistics.median(r['steady_step_s'] for r in candidate)<=.95*statistics.median(r['steady_step_s'] for r in native)
                cost=lambda group:statistics.median(r['setup_s']+500*r['training_loop_s']/32 for r in group)
                ratios.append(cost(candidate)/cost(native))
                spread[ds]={a:dict(min_s=min(r['steady_step_s'] for r in group),max_s=max(r['steady_step_s'] for r in group)) for a,group in (('cached',native),(arm,candidate))}
                estimates.extend(max(r['whole_job_s']+468*r['training_loop_s']/32 for r in group) for group in (native,candidate))
            result['projections'][arm]=dict(ratio_geomean=math.sqrt(math.prod(ratios)),steady_faster_both=fast,estimated_main_s=1.5*sum(estimates)+120.,estimated_workers_s=[1.5*v for v in estimates],repeat_spread=spread)
            if fast:eligible.append(arm)
        if not eligible:result['reason']='no_fourier_step_speedup';return result
        selected=min(eligible,key=lambda a:result['projections'][a]['ratio_geomean']);estimate=result['projections'][selected]['estimated_main_s']
        fits_worker=max(result['projections'][selected]['estimated_workers_s'])<=1800
        result.update(selected=selected,estimated_main_s=estimate,run_main=estimate<=remaining_s and fits_worker,reason='worker_timeout_projection' if not fits_worker else 'measured_cost_admitted' if estimate<=remaining_s else 'insufficient_remaining_budget')
        return result
    except (KeyError,TypeError,ValueError,ZeroDivisionError):return result


def paired_metrics(native,candidate):
    for r in (native,candidate):
        if any(not math.isfinite(r[k]) or r[k]<=0 for k in ('setup_s','training_loop_s','whole_job_s')):raise ValueError('Invalid timing')
    timing=dict(setup_loop_speedup=(native['setup_s']+native['training_loop_s'])/(candidate['setup_s']+candidate['training_loop_s']),whole_job_speedup=native['whole_job_s']/candidate['whole_job_s'])
    try:
        a={r['view']:r['mtre_mm'] for r in native['acquired']};b={r['view']:r['mtre_mm'] for r in candidate['acquired']}
        if len(native['acquired'])!=4 or len(candidate['acquired'])!=4 or len(a)!=4 or a.keys()!=b.keys():raise ValueError('Acquired roster mismatch')
        if any(not isinstance(v,(int,float)) or not math.isfinite(v) or v<0 for v in list(a.values())+list(b.values())+[native['synthetic_median_mm'],candidate['synthetic_median_mm']]):raise ValueError('Invalid quality evidence')
    except (KeyError,TypeError,ValueError):return dict(timing,quality_status='unavailable',quality_within_limits=None)
    delta={v:b[v]-a[v] for v in a};synthetic=candidate['synthetic_median_mm']-native['synthetic_median_mm']
    quality=statistics.median(delta.values())<=.5 and max(delta.values())<=1. and synthetic<=.5
    return dict(timing,quality_status='observed',quality_within_limits=quality,acquired_deltas_mm=delta,acquired_paired_median_delta_mm=statistics.median(delta.values()),acquired_difference_of_medians_mm=statistics.median(b.values())-statistics.median(a.values()),synthetic_delta_mm=synthetic)


def state_digest(value):
    def encode(v):
        if isinstance(v,torch.Tensor):return dict(dtype=str(v.dtype),shape=list(v.shape),sha256=hashlib.sha256(v.detach().cpu().contiguous().numpy().tobytes()).hexdigest())
        if isinstance(v,dict):return [[repr(k),encode(x)] for k,x in sorted(v.items(),key=lambda p:repr(p[0]))]
        if isinstance(v,(list,tuple)):return [encode(x) for x in v]
        return v
    return hashlib.sha256(json.dumps(encode(value),sort_keys=True,allow_nan=False).encode()).hexdigest()


def pair_valid(a,b):
    try:
        return all(r['status']=='complete' and r['counts']==dict(target=r['steps'],prediction=r['steps'],model=r['steps']) and all(math.isfinite(r[k]) and r[k]>0 for k in ('setup_s','training_loop_s','whole_job_s')) for r in (a,b)) and all(a[k]==b[k] for k in ('dataset','phase','steps','repeat','initial_model_sha256','initial_optimizer_sha256','initial_scheduler_sha256','pose_contrast_sha256','input_sha256','validation_sha256','gpu_uuid','identity','upstream_identity','diffdrr_source'))
    except (KeyError,TypeError,ValueError):return False


def comparisons(rows):
    reports=[]
    for phase,ds,repeat in sorted({(r['phase'],r['dataset'],r['repeat']) for r in rows}):
        group={r['arm']:r for r in rows if (r['phase'],r['dataset'],r['repeat'])==(phase,ds,repeat)}
        for baseline in ('native','cached'):
            if baseline not in group:continue
            for arm,candidate in group.items():
                if arm==baseline or (baseline=='cached' and not arm.startswith('fourier')):continue
                native=group[baseline];paired=pair_valid(native,candidate);report=dict(phase=phase,dataset=ds,repeat=repeat,baseline=baseline,arm=arm,paired=paired)
                reports.append(dict(report,**paired_metrics(native,candidate)) if paired else dict(report,quality_status='unavailable'))
    return reports
