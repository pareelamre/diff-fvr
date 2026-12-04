"""Local FP64 pose and image-space diagnostics; old gates remain unchanged."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import sys
import time
from experiments.learning_protocol import write_new,json_safe
from experiments.native_precision import load_cases
from experiments.native_localization import ARMS,measure,calibration64,validate_calibration,validate_rows,image_basis,axes_report,crossed,interpretation
from experiments.localization_evidence import PrecisionTrace,imported_sources,replay
from experiments.native_cache_protocol import execution_identity
from experiments.native_reproducibility import capture_warnings,assert_runtime
from experiments.fourier_frequency import configure_threads,blur_image
from experiments.exp48_native_precision import guarded_controller,PANEL

PLAN='docs/plans/2026-12-04-native-localization.md'
SCHEMA='DFVR-NATIVE-LOCALIZATION-1'
REFERENCE='docs/plans/2026-12-04-native-localization-reference.json'


def validate_extra(value):
    if not validate_calibration(value.get('calibration',[])):raise ValueError('Local calibration missing or invalid')
    root=Path(__file__).resolve().parents[1];reference=json.loads((root/REFERENCE).read_bytes())['references'];cases={c['id']:c for c in load_cases(root/PANEL)}
    if value.get('reference_sha256')!=hashlib.sha256((root/REFERENCE).read_bytes()).hexdigest():raise ValueError('Historical reference receipt differs')
    for phase in ('imports_start','imports_end'):
        imports=value[phase]
        if imports['project'].get('__main__',{}).get('path')!='experiments/exp49_native_localization.py' or not imports['diffdrr_files']:raise ValueError('Entry or package import receipt missing')
        for r in imports['project'].values():
            if value['identity']['files'].get(r['path'])!=r['sha256']:raise ValueError('Imported source receipt differs')
    if value['imports_start']['diffdrr_files']!=value['imports_end']['diffdrr_files']:raise ValueError('DiffDRR source drift')
    for row in value['rows']:
        if row.get('case_receipt')!={k:cases[row['case_id']][k] for k in ('base_matrix','truth_matrix','sigma','contrast','target_sha256')}:raise ValueError('Actual case parameters differ')
    for key in {r['case_id'] for r in value['rows']}:
        pair={r['arm']:r for r in value['rows'] if r['case_id']==key};receipt=replay(pair['reference64'],cases[key],reference)
        if value['historical_replay'][key]!=receipt or value['interpretation'][key]!=interpretation(pair,receipt['matched']):raise ValueError('Replay or interpretation differs')


def worker(args):
    import torch
    from diffdrr.data import read,transform_hu_to_density
    from diffdrr.pose import RigidTransform
    from experiments.learning_protocol import use_upstream,verify_upstream_modules,make_training_drr,native_image_loss
    from experiments.fourier_frequency_inputs import input_receipt,upstream_receipt
    from experiments.exp36_xvr_learning import PROFILES
    from src.fvr.xvr_learning import render_xvr_spatial,_se3_exp_single
    from uuid import UUID
    root=Path(__file__).resolve().parents[1];args.output.mkdir(parents=True,exist_ok=False)
    cases=[r for r in load_cases(root/PANEL) if r['dataset']==args.dataset];planned=[dict(case_id=r['id'],arm=a) for r in cases for a in ARMS];rows=[];metadata={};started=time.monotonic()
    write_new(args.output/'planned.json',planned)
    with capture_warnings() as warnings,(args.output/'trials.jsonl').open('x') as journal:
        def record(identity,evaluate):
            try:row=dict(identity,status='complete',**evaluate())
            except Exception as exc:  # aqg: top-level boundary - every arm is retained
                row=dict(identity,status='failed',error=type(exc).__name__+': '+str(exc))
            if row.get('assessment',{}).get('state')=='invalid_evidence':row['status']='invalid_evidence'
            row=json_safe(row);rows.append(row);journal.write(json.dumps(row,allow_nan=False)+'\n');journal.flush()
        try:
            configure_threads();identity=execution_identity(root,'fourier-resolution');upstream=use_upstream(args.upstream)
            from xvr.register.losses import GradientMultiscaleNormalizedCrossCorrelation2d
            from xvr.utils import XrayTransforms
            verify_upstream_modules(upstream);device=torch.device('cuda')
            metadata.update(identity=identity,source_archive_sha256=args.archive_sha,input_identity=input_receipt(args.data_root,args.dataset),upstream_identity=upstream_receipt(upstream),cuda_uuid='GPU-'+str(UUID(str(torch.cuda.get_device_properties(0).uuid).removeprefix('GPU-'))),protocol_sha256=hashlib.sha256((root/PLAN).read_bytes()).hexdigest(),panel_sha256=hashlib.sha256((root/PANEL).read_bytes()).hexdigest(),reference_sha256=hashlib.sha256((root/REFERENCE).read_bytes()).hexdigest(),calibration=calibration64(device))
            metadata['imports_start']=imported_sources(root,identity,upstream,'experiments/exp49_native_localization.py')
            for name,module in tuple(sys.modules.items()):
                path=getattr(module,'__file__',None)
                if path and (name.startswith('experiments.') or name.startswith('src.fvr')):
                    p=Path(path).resolve()
                    if not p.is_relative_to(root) or hashlib.sha256(p.read_bytes()).hexdigest()!=identity['files'].get(p.relative_to(root).as_posix()):raise ValueError('Imported source differs')
            subject=read(str(args.data_root/args.dataset/'subject01/volume.nii.gz'),orientation='AP');profile=PROFILES[args.dataset]
            drr32=make_training_drr(subject,profile).to(device);drr64=copy.deepcopy(drr32).double()
            metric=GradientMultiscaleNormalizedCrossCorrelation2d().to(device).double();transforms=XrayTransforms(profile['height'])
            hu=subject.volume.data.squeeze(0).to(device);densities={c:transform_hu_to_density(hu,c) for c in {r['contrast'] for r in cases}}
            for case in cases:
                try:
                    with torch.no_grad():target,_,keep=render_xvr_spatial(drr32,densities[case['contrast']],None,RigidTransform(torch.tensor(case['truth_matrix'],device=device)),n_samples=500)
                    if target.dtype!=torch.float32 or list(target.shape)!=[1,1,128,128]:raise ValueError('Original target dtype/shape differs')
                    digest=hashlib.sha256(target.cpu().contiguous().numpy().tobytes()).hexdigest()
                    base=torch.tensor(case['base_matrix'],device=device,dtype=torch.float64);density=densities[case['contrast']].double();target64=target.double();scale=target64.square().mean().clamp_min(1e-12)
                    with torch.no_grad():nominal=render_xvr_spatial(drr64,density,None,RigidTransform(base),n_samples=500)[0]
                except Exception as exc:  # aqg: top-level boundary - per-case setup never suppresses independent cases
                    for arm in ARMS:record(dict(case_id=case['id'],arm=arm),lambda exc=exc:(_ for _ in ()).throw(exc))
                    continue
                for arm in ARMS:
                    def evaluate(arm=arm):
                        assert_runtime(identity['reproducibility'])
                        if digest!=case['target_sha256'] or not bool(keep.all()):raise ValueError('Original target differs')
                        basis=image_basis(nominal) if arm=='image_loss64' else None
                        receipts=[];traces=[];boundaries=[]
                        def compute(theta):
                            if arm=='image_loss64':
                                input_value=nominal+(theta[:,None,None,None,None]*basis).sum(0);pred=input_value
                            else:
                                input_value=_se3_exp_single(theta)@base
                                pred=render_xvr_spatial(drr64,density,None,RigidTransform(input_value),n_samples=500)[0]
                            blurred_pred=blur_image(pred,case['sigma']);blurred_target=blur_image(target64,case['sigma'])
                            if arm=='renderer_mse64':loss=(blurred_pred-blurred_target).square().mean()/scale;transformed_target=blurred_target;transformed_pred=blurred_pred
                            else:
                                transformed_target=transforms(blurred_target);transformed_pred=transforms(blurred_pred);loss=1-metric(transformed_target,transformed_pred).mean()
                            boundary={k:str(v.dtype) for k,v in dict(renderer=pred,blur_pred=blurred_pred,blur_target=blurred_target,transform_pred=transformed_pred,transform_target=transformed_target,ncc_or_mse=loss).items()}
                            if any(v!='torch.float64' for v in boundary.values()):raise ValueError('Intermediate boundary cast')
                            boundaries.append(boundary)
                            receipt=dict(theta=str(theta.dtype),input=str(input_value.dtype),prediction=str(pred.dtype),objective=str(loss.dtype))
                            if any(v!='torch.float64' for v in receipt.values()):raise ValueError('Local pipeline silently cast')
                            receipts.append(receipt);return loss
                        def function(theta):
                            if not receipts:
                                with PrecisionTrace([theta,target64,nominal,basis]) as trace:value=compute(theta)
                                proof=trace.report();traces.append(proof)
                                if not proof['valid']:raise ValueError('FP64 operation trace failed: '+json.dumps(proof))
                                return value
                            return compute(theta)
                        start=time.perf_counter();raw,check=measure(function,arm,device=device);torch.cuda.synchronize();assert_runtime(identity['reproducibility'])
                        return dict(derivatives=raw,assessment=check,axis_report=axes_report(raw,arm,check),crossed=crossed(raw,arm),input_kind='image_basis' if arm=='image_loss64' else 'pose',units='dimensionless_basis_groups' if arm=='image_loss64' else 'rad_mm_pose_groups',dtype_receipt=receipts[0],dtype_calls=len(receipts),boundary_receipt=boundaries[0],boundary_calls=len(boundaries),precision_trace=traces[0],target_dtype=str(target.dtype),target_shape=list(target.shape),target_sha256=digest,case_receipt={k:case[k] for k in ('base_matrix','truth_matrix','sigma','contrast','target_sha256')},arm_wall_s=time.perf_counter()-start)
                    record(dict(case_id=case['id'],arm=arm),evaluate)
            metadata['runtime_end']=assert_runtime(identity['reproducibility'])
            metadata['imports_end']=imported_sources(root,identity,upstream,'experiments/exp49_native_localization.py')
            if metadata['imports_start']['diffdrr_files']!=metadata['imports_end']['diffdrr_files']:raise ValueError('Installed DiffDRR source drift')
        except Exception as exc:  # aqg: top-level boundary - setup failure accounts for every identity
            metadata['setup_error']=type(exc).__name__+': '+str(exc)
        finally:
            done={(r['case_id'],r['arm']) for r in rows}
            for r in planned:
                if (r['case_id'],r['arm']) not in done:record(r,lambda:(_ for _ in ()).throw(RuntimeError(metadata.get('setup_error','Incomplete worker'))))
            complete=len(rows)==16 and all(r['status']=='complete' for r in rows) and not metadata.get('setup_error') and 'runtime_end' in metadata
            try:
                if complete:
                    validate_rows(rows,cases)
                    reference=json.loads((root/REFERENCE).read_bytes())['references'];metadata['historical_replay']={};metadata['interpretation']={}
                    for case in cases:
                        pair={r['arm']:r for r in rows if r['case_id']==case['id']};receipt=replay(pair['reference64'],case,reference);metadata['historical_replay'][case['id']]=receipt;metadata['interpretation'][case['id']]=interpretation(pair,receipt['matched'])
            except (ValueError,TypeError,KeyError) as exc:complete=False;metadata['validation_error']=type(exc).__name__+': '+str(exc)
            write_new(args.output/'result.json',dict(schema=SCHEMA,status='complete' if complete else 'incomplete',dataset=args.dataset,**metadata,rows=rows,warnings=dict(warnings),wall_s=time.monotonic()-started,trained_updates=0))
    if not complete:raise SystemExit('Localization worker incomplete')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--worker',action='store_true');p.add_argument('--dataset',choices=('deepfluoro','femur'))
    for key in ('data-root','upstream','archive','prepared'):p.add_argument('--'+key,type=Path)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--archive-sha');p.add_argument('--snapshot')
    args=p.parse_args()
    if args.worker:worker(args)
    else:guarded_controller(args,worker_module='experiments.exp49_native_localization',plan_path=PLAN,schema=SCHEMA,arms=ARMS,row_validator=validate_rows,extra_validator=validate_extra,budget_path=REFERENCE)
