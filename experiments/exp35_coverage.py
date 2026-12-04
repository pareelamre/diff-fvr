"""Frozen acquired-view expansion, isolated methods, original J34 numeric records untouched."""
import argparse
import copy
import json
import math
import os
from pathlib import Path
import random
import re
import subprocess
import sys
import tempfile

from experiments.coverage import digest, load_camera, safe_path, EXPECTED_ACQUISITION
from experiments.exp34_journal_replication import code_identity, worker
from experiments.journal_protocol import PROTOCOL, protocol_hash
from experiments.process_resources import run_profiled
from experiments.coverage_validation import require_release, check_external_freeze, snapshot_case, read_partial_rows

METHODS = ['nanodrr-C64-FP32', 'PoU-FVR+nanodrr-K4-FP32', 'Random-nanodrr-K4-FP32']
INTENSITY_ADAPTERS = ('legacy_negated_raw', 'prospective_linearized')
ALREADY_LINEARIZED_SUBJECTS = {('femur', 'subject04')}


def validate_case(c, intensity_adapter='legacy_negated_raw'):
    if intensity_adapter not in INTENSITY_ADAPTERS:
        raise ValueError(f'Unsupported intensity adapter: {intensity_adapter}')
    if c.get('dataset') not in ('deepfluoro','femur') or not re.fullmatch(r'subject\d{2}',c.get('subject','')):
        raise ValueError('Unsupported coverage dataset or subject')
    views=c.get('views',[])
    if (len(views)!=2 or len(set(views))!=2
            or any(not isinstance(v,str) or not re.fullmatch(r'\d{2,3}',v) for v in views)):
        raise ValueError('Expected two distinct numeric view identifiers')
    expected=f'{c["dataset"]}_{c["subject"]}_{"-".join(views)}'
    if c.get('id')!=expected or not 1 <= c.get('angle_deg',0) <= 180:
        raise ValueError('Invalid case identity or angular separation')
    if not isinstance(c.get('seed'),int) or c['seed'] < 0:
        raise ValueError('Invalid case seed')
    expected_split='development_view_expansion' if c['dataset']=='deepfluoro' else ('adapter_development' if c['subject']=='subject01' else 'untouched_external_specimen')
    maximum=6 if c['dataset']=='deepfluoro' else 5
    if not 1<=int(c['subject'][7:])<=maximum or c.get('split')!=expected_split:
        raise ValueError('Invalid case split')
    # Upstream femur/register/de_novo.sh documents this exception before outcomes.
    # Do not infer a polarity/log correction from a held-out target or score.
    is_linearized = (c['dataset'], c['subject']) in ALREADY_LINEARIZED_SUBJECTS
    if is_linearized and intensity_adapter != 'prospective_linearized':
        raise ValueError('Femur subject04 is already linearized; a separately qualified intensity adapter is required')
    if not is_linearized and intensity_adapter == 'prospective_linearized':
        raise ValueError('Prospective linearized adapter is restricted to upstream-documented already-linearized subjects')


def coverage_protocol(case, diagnostic, intensity_adapter='legacy_negated_raw'):
    protocol=copy.deepcopy(PROTOCOL)
    base_id = 'DFVR-J35-CPU-DIAGNOSTIC' if diagnostic else 'DFVR-J35-ACQUIRED-1'
    if intensity_adapter == 'prospective_linearized':
        base_id = f'{base_id}-LINEARIZED-AMENDMENT'
    protocol.update(id=base_id,
                    seed=case['seed'],methods=METHODS,
                    pair_rule='explicit hash-bound metadata-only coverage roster',
                    split='explicit dataset/specimen/pair split in coverage roster')
    if intensity_adapter == 'prospective_linearized':
        protocol['intensity_adapter'] = 'prospective_linearized'
        protocol['intensity_adapter_source'] = (
            'eigenvivek/xvr@e5d135ca1aa3deb8eb4989dbbbd12d8277128b6c '
            'experiments/scripts/femur/register/de_novo.sh (--no-linearize for subject04; positive attenuation polarity)'
        )
    protocol['resources']['worker_timeout_s']=3600
    protocol['analysis']=dict(primary='per-specimen descriptive error, success and same-device cost',
        reference='nanodrr-C64-FP32',failures='all planned attempts retained; infrastructure failures separate',
        random_control='uniform four candidates without replacement; identical hybrid refinement budget',
        statistical_claim='no clinical equivalence or confirmatory superiority claim')
    protocol['analysis']['initialization']='synthetic bounded perturbations of the reference pose; conditional capture-range evaluation, not automatic initialization'
    protocol['analysis']['random_control']='random initial four, polish only; identical spatial polish but no matched screening or total-compute budget'
    if diagnostic:
        protocol.update(height=32,candidates=8,survivors=4,inits_per_tier=1)
        protocol['tiers']=protocol['tiers'][:1]
        protocol['steps']=dict(single=5,spatial=8,pou=5,screen=5,polish=5)
        protocol['parameters'].update(block_res=32,screen_precision='float32')
        protocol['nano_samples']=100
    return protocol


def verify_inputs(case, root, hashes, intensity_adapter='legacy_negated_raw'):
    validate_case(case, intensity_adapter=intensity_adapter)
    prefix=f'{case["dataset"]}/{case["subject"]}'
    required=[f'{prefix}/volume.nii.gz', f'{prefix}/fiducials.pt']
    required += [f'{prefix}/xrays/{v}.dcm' for v in case['views']]
    for relative in required:
        path=safe_path(root,relative)
        if relative not in hashes or digest(path)!=hashes[relative]:
            raise ValueError(f'Input differs from frozen acquisition: {relative}')
    for view in case['views']:
        path=safe_path(root,f'{prefix}/xrays/{view}.pt')
        camera=load_camera(path)
        if camera['sha256']!=case['cameras'][view]['sha256']:
            raise ValueError('Camera differs from roster')


def write_new(path, obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x',encoding='utf-8') as stream:
        json.dump(obj,stream,indent=2,allow_nan=False)


def summarize(output, cases, diagnostic, intensity_adapter='legacy_negated_raw'):
    import statistics
    import numpy as np
    def finite(value):
        return type(value) in (int,float) and math.isfinite(value)
    summary=dict(schema='DFVR-COVERAGE-SUMMARY-1',diagnostic=diagnostic,cases=[],limitations=[
        'Per-specimen descriptive evidence; repeated starts and views are not independent patients',
        'Known relative camera geometry; no clinical deployment claim',
        'Starts are synthetic bounded perturbations of the reference pose, not automatic initialization',
        'Random-four uses raw initial candidates and polish only; the full screening stage also optimizes candidates',
        'No cross-device pooled runtime ratio'])
    total_failures=0
    for case in cases:
        folder=output/case['id']
        block=dict(id=case['id'],dataset=case['dataset'],subject=case['subject'],split=case['split'],
                   views=case['views'],angle_deg=case['angle_deg'],methods={})
        signatures={}
        device_ids=set()
        for method in METHODS:
            path=folder/f'{case["id"]}_{method}.json'
            resources=folder/f'{method}.resources.json'
            protocol=coverage_protocol(case,diagnostic,intensity_adapter=intensity_adapter)
            expected={(t[0],i+1) for t in protocol['tiers'] for i in range(protocol['inits_per_tier'])}
            rows=read_partial_rows(folder/f'{case["id"]}_{method}.trials.jsonl')
            data={};profile={};errors=[]
            try:
                data=json.loads(path.read_text())
                rows=data['rows']
                profile=json.loads(resources.read_text())
                manifest=json.loads((folder/'protocol.json').read_text())
                if not all(isinstance(item,dict) for item in (data,profile,manifest)):
                    raise ValueError('Result, resource profile and manifest must be objects')
                keys=[(r['tier'],r['init_idx']) for r in rows]
                if len(set(keys))!=len(keys) or set(keys)!=expected:
                    errors.append('incomplete or duplicate trial roster')
                ph=protocol_hash(protocol)
                original_sources=data.get('source_sha256',{})
                if not isinstance(original_sources,dict) or any(not isinstance(k,str) for k in original_sources):
                    raise ValueError('Source hashes must use string keys')
                observed_sources={k.replace('\\','/'):v for k,v in original_sources.items()}
                if (data.get('protocol_sha256')!=ph or profile.get('protocol_sha256')!=ph
                        or manifest.get('sha256')!=ph or data.get('code_identity')!=manifest.get('code_identity')
                        or observed_sources!=manifest.get('source_sha256') or len(observed_sources)!=len(original_sources)
                        or not manifest.get('source_sha256')):
                    errors.append('code, input or protocol provenance mismatch')
                if (profile.get('result_sha256')!=digest(path) or profile.get('status')!='ok'
                        or profile.get('returncode')!=0 or profile.get('samples',0)<2
                        or profile.get('gpu_required')!= (not diagnostic)
                        or not finite(profile.get('worker_wall_s')) or profile['worker_wall_s']<=0
                        or not finite(profile.get('peak_tree_rss_bytes')) or profile['peak_tree_rss_bytes']<=0
                        or profile.get('requested_interval_s')!=protocol['resources']['interval_s']
                        or profile.get('max_allowed_gap_s')!=protocol['resources']['max_gap_s']
                        or not finite(profile.get('max_sample_gap_s'))
                        or profile['max_sample_gap_s']>protocol['resources']['max_gap_s']):
                    errors.append('invalid resource accounting')
                if not diagnostic:
                    gpu=profile.get('gpu_identity') or {}
                    if not gpu.get('uuid') or not finite(profile.get('peak_process_gpu_bytes')) or profile['peak_process_gpu_bytes']<=0:
                        errors.append('missing physical GPU or process memory accounting')
                    else:
                        device_ids.add(gpu['uuid'])
                for row in rows:
                    if (row.get('method')!=method or row.get('case_id')!=case['id']
                            or row.get('dataset')!=case['dataset'] or row.get('subject')!=case['subject']
                            or row.get('pair')!='+'.join(case['views']) or row.get('split')!=case['split']
                            or row.get('protocol_sha256')!=ph or row.get('status') not in ('ok','nonfinite')):
                        errors.append('trial identity mismatch')
                    if row.get('status')=='ok' and (not finite(row.get('final_mtre_mm')) or row['final_mtre_mm']<0):
                        errors.append('nonfinite or negative successful error')
                    for field in ('reg_time_s','setup_s','warmup_s'):
                        if not finite(row.get(field)) or row[field]<0:
                            errors.append('invalid timing field')
                    key=(row['tier'],row['init_idx'])
                    signature=(row.get('initial_delta'),row.get('candidate_sha256'))
                    if not isinstance(signature[1],str) or not re.fullmatch('[a-f0-9]{64}',signature[1]) or not signature[0]:
                        errors.append('missing initial pose or candidate pool hash')
                    if key in signatures and signatures[key]!=signature:
                        errors.append('unmatched initialization or candidate pool')
                    signatures.setdefault(key,signature)
                    if method=='Random-nanodrr-K4-FP32':
                        tier_index=next(i for i,t in enumerate(protocol['tiers']) if t[0]==row['tier'])
                        seed=case['seed']+9000+int(case['subject'][7:])*100+tier_index*20+row['init_idx']-1
                        indices=np.random.default_rng(seed).choice(protocol['candidates'],size=protocol['survivors'],replace=False).tolist()
                        if row.get('random_candidate_indices')!=indices:
                            errors.append('random survivor indices mismatch')
            except (OSError,ValueError,TypeError,KeyError,AttributeError,StopIteration) as exc:
                errors.append(f'{type(exc).__name__}: {exc}')
            if not isinstance(profile,dict):
                profile={}
            if not isinstance(rows,list) or any(not isinstance(r,dict) for r in rows):
                errors.append('malformed row container')
                rows=[]
            failed=sum(r.get('status')=='nonfinite' for r in rows)
            failure=folder/f'{case["id"]}_{method}.failure.json'
            algorithm_failure=None
            if failure.is_file():
                try:
                    record=json.loads(failure.read_text())
                    if record.get('case_id')==case['id'] and record.get('method')==method and record.get('status')=='calibration_failed':
                        algorithm_failure='calibration_failed'
                    else:
                        errors.append('invalid algorithmic failure identity')
                except (OSError,ValueError,AttributeError) as exc:
                    errors.append(f'invalid failure artifact: {exc}')
            valid=not errors and not failed and algorithm_failure is None
            total_failures+=int(not valid)
            good=[r for r in rows if r.get('status')=='ok' and finite(r.get('final_mtre_mm'))]
            block['methods'][method]=dict(status='ok' if valid else ('algorithmic_failure' if failed or algorithm_failure else 'incomplete'),
                planned_trials=len(expected),completed_trials=len(rows),algorithmic_failed_trials=failed,
                unattempted_trials=max(0,len(expected)-len(rows)),
                algorithmic_worker_failure=algorithm_failure,infrastructure_or_integrity_errors=errors,
                below_2mm=sum(r['final_mtre_mm']<2 for r in good) if valid else None,
                median_mtre_mm=statistics.median(r['final_mtre_mm'] for r in good) if valid else None,
                median_registration_s=statistics.median(r['reg_time_s'] for r in good) if valid else None,
                setup_s=rows[0].get('setup_s') if rows else None,warmup_s=rows[0].get('warmup_s') if rows else None,
                worker_wall_s=profile.get('worker_wall_s'),peak_tree_rss_bytes=profile.get('peak_tree_rss_bytes'),
                peak_process_gpu_bytes=profile.get('peak_process_gpu_bytes'),gpu_identity=profile.get('gpu_identity'),rows=rows)
        if len(device_ids)>1:
            for entry in block['methods'].values():
                if entry['status']=='ok':
                    entry.update(status='invalid',below_2mm=None,median_mtre_mm=None,median_registration_s=None)
                    entry['infrastructure_or_integrity_errors'].append('methods used different physical GPUs')
                    total_failures+=1
        summary['cases'].append(block)
    summary.update(status='complete' if not total_failures else 'incomplete',invalid_or_missing_workers=total_failures)
    write_new(output/'summary.json',summary)
    return summary


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--roster',type=Path,required=True)
    p.add_argument('--hashes',type=Path,required=True)
    p.add_argument('--catalog',type=Path,required=True)
    p.add_argument('--data-root',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--case-id',action='append',required=True)
    p.add_argument('--diagnostic',action='store_true')
    p.add_argument('--gpu-index',type=int,default=0)
    p.add_argument('--freeze',type=Path)
    p.add_argument('--intensity-adapter',choices=INTENSITY_ADAPTERS,default='legacy_negated_raw')
    p.add_argument('--worker',choices=METHODS)
    p.add_argument('--resource-gated',action='store_true',help=argparse.SUPPRESS)
    args=p.parse_args()
    require_release(bool(args.worker),args.resource_gated,sys.stdin.buffer)
    if not args.diagnostic and args.worker:
        # UUID binding is checked before any numerical worker begins. CUDA ordinal
        # zero must correspond to this exact monitored physical device.
        if os.environ.get('CUDA_VISIBLE_DEVICES')!=str(args.gpu_index):
            raise ValueError('Set CUDA_VISIBLE_DEVICES to the monitored physical GPU index')
        import torch
        import pynvml
        pynvml.nvmlInit()
        try:
            handle=pynvml.nvmlDeviceGetHandleByIndex(args.gpu_index)
            uuid=pynvml.nvmlDeviceGetUUID(handle)
            if isinstance(uuid,bytes):
                uuid=uuid.decode()
            cuda_uuid=str(torch.cuda.get_device_properties(0).uuid)
            if cuda_uuid.removeprefix('GPU-')!=uuid.removeprefix('GPU-'):
                raise ValueError('CUDA and resource-monitor physical GPU UUIDs differ')
        finally:
            pynvml.nvmlShutdown()
    if any(p.stat().st_size>2_000_000 for p in (args.roster,args.hashes,args.catalog)):
        raise ValueError('Roster or hashes exceed size budget')
    input_hashes={k:digest(v) for k,v in dict(roster=args.roster,hashes=args.hashes,catalog=args.catalog).items()}
    if input_hashes!=EXPECTED_ACQUISITION:
        raise ValueError('Acquisition differs from reviewed pinned source manifest')
    roster=json.loads(args.roster.read_text())
    allcases=roster['cases']
    if len({c['id'] for c in allcases})!=len(allcases) or len(set(args.case_id))!=len(args.case_id):
        raise ValueError('Duplicate coverage case identifiers')
    cases=[c for c in allcases if c['id'] in args.case_id]
    if len(cases)!=len(args.case_id):
        raise ValueError('Requested case absent from roster')
    hashes=json.loads(args.hashes.read_text())
    for case in cases:
        validate_case(case,intensity_adapter=args.intensity_adapter)
    identity=code_identity()
    check_external_freeze(cases,args.diagnostic,json.loads(args.freeze.read_text()) if args.freeze else None,
        identity,input_hashes,{c['id']:protocol_hash(coverage_protocol(c,args.diagnostic,intensity_adapter=args.intensity_adapter)) for c in cases})
    for case in cases:
        verify_inputs(case,args.data_root,hashes,intensity_adapter=args.intensity_adapter)
    if args.worker:
        if len(cases)!=1:
            raise ValueError('One case per isolated worker')
        args.subject=cases[0]['subject']
        args.coverage_case=cases[0]
        args.device='cpu' if args.diagnostic else 'cuda'
        args.smoke=args.diagnostic
        worker(args,coverage_protocol(cases[0],args.diagnostic,intensity_adapter=args.intensity_adapter))
        return
    write_new(args.output/'run.json',dict(schema='DFVR-COVERAGE-RUN-1',cases=cases,code_identity=identity,
        roster_sha256=digest(args.roster),hashes_sha256=digest(args.hashes),diagnostic=args.diagnostic,
        intensity_adapter=args.intensity_adapter,
        note='source snapshot is hash-bound; modified working-tree code is explicitly recorded'))
    import importlib.metadata
    import tarfile
    root=Path(__file__).resolve().parents[1]
    write_new(args.output/'environment.json',dict(packages={d.metadata['Name']:d.version for d in importlib.metadata.distributions()}))
    with tarfile.open(args.output/'executed-source.tar.gz','x:gz') as archive:
        for path in sorted((root/'src').rglob('*.py'))+sorted((root/'experiments').glob('*.py')):
            archive.add(path,arcname=str(path.relative_to(root)))
    failures=0
    aborted=None
    for case in cases:
        if aborted:
            break
        folder=args.output/case['id']
        protocol=coverage_protocol(case,args.diagnostic,intensity_adapter=args.intensity_adapter)
        source_hashes={'volume.nii.gz':hashes[f'{case["dataset"]}/{case["subject"]}/volume.nii.gz'],
            'fiducials.pt':hashes[f'{case["dataset"]}/{case["subject"]}/fiducials.pt']}
        for view in case['views']:
            source_hashes[f'xrays/{view}.pt']=case['cameras'][view]['sha256']
            source_hashes[f'xrays/{view}.dcm']=hashes[f'{case["dataset"]}/{case["subject"]}/xrays/{view}.dcm']
        write_new(folder/'protocol.json',dict(protocol=protocol,sha256=protocol_hash(protocol),code_identity=identity,source_sha256=source_hashes))
        # Snapshot outside the output tree: no raw medical inputs become notebook outputs.
        try:
            with tempfile.TemporaryDirectory(prefix='dfvr-case-') as private:
                snapshot_case(case,args.data_root,Path(private),hashes)
                order=list(METHODS)
                random.Random(case['seed']).shuffle(order)
                for method in order:
                    cmd=[sys.executable,'-m','experiments.exp35_coverage','--roster',str(args.roster.resolve()),
                         '--hashes',str(args.hashes.resolve()),'--catalog',str(args.catalog.resolve()),
                         '--data-root',private,'--output',str(folder.resolve()),
                         '--case-id',case['id'],'--intensity-adapter',args.intensity_adapter,
                         '--worker',method,'--resource-gated','--gpu-index',str(args.gpu_index)]
                    if args.freeze:
                        cmd += ['--freeze',str(args.freeze.resolve())]
                    if args.diagnostic:
                        cmd.append('--diagnostic')
                    with (folder/f'{method}.log').open('x',encoding='utf-8') as log:
                        result=run_profiled(cmd,folder/f'{method}.resources.json',gpu_required=not args.diagnostic,
                            stdout=log,env=dict(os.environ,PYTHONUNBUFFERED='1'),
                            result_path=folder/f'{case["id"]}_{method}.json',protocol_sha256=protocol_hash(protocol),
                            timeout_s=protocol['resources']['worker_timeout_s'],
                            interval_s=protocol['resources']['interval_s'],max_gap_s=protocol['resources']['max_gap_s'],
                            gpu_index=None if args.diagnostic else args.gpu_index)
                    bad=result['returncode']!=0 or result['status']!='ok'
                    failures+=int(bad)
                    print(case['id'],method,result['status'],result['returncode'],flush=True)
        except Exception as exc:  # aqg: top-level boundary - preserve attempt accounting; uncertain cleanup stops further workers
            aborted=f'{type(exc).__name__}: {exc}'
            write_new(args.output/'aborted.json',dict(case_id=case['id'],error=aborted,
                remaining='not started: clean worker termination cannot be assumed'))
    summary=summarize(args.output,cases,args.diagnostic,intensity_adapter=args.intensity_adapter)
    if aborted or failures or summary['status']!='complete':
        raise SystemExit('Coverage run incomplete; all attempt artifacts retained')


if __name__=='__main__':
    main()
