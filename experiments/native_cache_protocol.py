"""Identity, conservative cost and paired acceptance for the cache study."""
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import tarfile
from experiments.learning_protocol import DEVELOPMENT_VIEWS
from experiments.native_reproducibility import configure_runtime,study_mode


def execution_identity(root,study="contrast-cache"):
    runtime=configure_runtime(study_mode(study))
    root=Path(root)
    names=subprocess.check_output(['git','-C',str(root),'ls-files'],text=True).splitlines()
    packages={n:importlib.metadata.version(n) for n in ('torch','diffdrr','numpy','timm')}
    if packages['diffdrr']!='0.6.1':raise ValueError('Study requires pinned DiffDRR 0.6.1')
    return dict(snapshot=subprocess.check_output(['git','-C',str(root),'rev-parse','HEAD'],text=True).strip(),
        files={n:hashlib.sha256((root/n).read_bytes()).hexdigest() for n in names},packages=packages,reproducibility=runtime,study=study,environment=sorted([d.metadata.get('Name','').lower(),d.version] for d in importlib.metadata.distributions()))


def verify_archive(root,archive,expected):
    root=Path(root)
    if hashlib.sha256(Path(archive).read_bytes()).hexdigest()!=expected:raise ValueError('Archive digest mismatch')
    names=set(subprocess.check_output(['git','-C',str(root),'ls-files'],text=True).splitlines())
    found=set()
    with tarfile.open(archive) as source:
        for member in source:
            if member.isdir():continue
            if not member.isfile() or member.name not in names or member.name in found:raise ValueError('Unexpected archive member')
            data=source.extractfile(member).read()
            if data!=subprocess.check_output(['git','-C',str(root),'show','HEAD:'+member.name]):raise ValueError('Archive differs from execution HEAD')
            found.add(member.name)
    if found!=names:raise ValueError('Archive and executed tracked file set differ')


def estimate_job(summary,resources):
    if summary['steps']!=8 or resources['status']!='ok' or resources['returncode']!=0:raise ValueError('Incomplete integration')
    fixed=max(0.,resources['worker_wall_s']-summary['training_loop_s'])
    return 1.5*(fixed+500*summary['training_loop_s']/8+2*summary['max_validation_s'])


def pair_checks(native,cached,steps):
    keys=('initial_model_sha256','pose_contrast_stream_sha256','volume_sha256','final_rng_sha256','validation_pose_sha256','identity')
    paired=all(native[k]==cached[k] for k in keys)
    complete=all(s['steps']==steps and s['density_calls']==steps and set(s['counts'])=={'target','prediction','model'} and all(v==steps for v in s['counts'].values()) for s in (native,cached))
    if native['dataset']!=cached['dataset'] or native['seed']!=cached['seed']:raise ValueError('Pair roster mismatch')
    acquired={r['view']:r['mtre_mm'] for r in native['acquired']}
    other={r['view']:r['mtre_mm'] for r in cached['acquired']}
    if set(acquired)!=set(DEVELOPMENT_VIEWS[native['dataset']]) or set(acquired)!=set(other):raise ValueError('Incomplete acquired roster')
    deltas={v:other[v]-acquired[v] for v in acquired}
    synthetic_delta=cached['history'][-1]['validation']['median_mtre_mm']-native['history'][-1]['validation']['median_mtre_mm']
    quality=cached['acquired_median_mtre_mm']-native['acquired_median_mtre_mm']<=.5 and max(deltas.values())<=1. and synthetic_delta<=.5
    native_time=native['setup_s']+native['training_loop_s'];cached_time=cached['setup_s']+cached['training_loop_s']
    ratio=native_time/cached_time
    return dict(paired=paired,complete=complete,quality_within_declared_limits=quality,acquired_deltas_mm=deltas,
        bytewise_render_stream_equal=native['target_input_stream_sha256']==cached['target_input_stream_sha256'],
        synthetic_median_delta_mm=synthetic_delta,setup_inclusive_speedup=ratio,
        synchronized_step_speedup=native['training_s']/cached['training_s'],
        demonstrated=paired and complete and quality and cached_time<=.98*native_time,
        caveat='Observed development parity limits; no statistical or clinical equivalence claim')


def compare_checkpoints(native_path,cached_path):
    import torch
    from experiments.native_density_cache import byte_equal
    native=torch.load(native_path,map_location='cpu',weights_only=True)['model_state_dict']
    cached=torch.load(cached_path,map_location='cpu',weights_only=True)['model_state_dict']
    if native.keys()!=cached.keys():raise ValueError('Checkpoint architecture mismatch')
    maximum=0.;error=0.;norm=0.;equal=True
    for key in native:
        a=native[key];b=cached[key];equal=equal and byte_equal(a,b)
        delta=(a.to(torch.float64)-b.to(torch.float64));maximum=max(maximum,float(delta.abs().max()))
        error+=float(delta.square().sum());norm+=float(a.to(torch.float64).square().sum())
    return dict(bitwise_equal=equal,max_abs=maximum,relative_l2=(error/max(norm,1e-30))**.5)
