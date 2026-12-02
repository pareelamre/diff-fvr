"""CLI-uploaded public-data development pilot; no external image logging.

Source archive path and digest must be supplied by the local CLI controller.
This process does not allocate/release accounts or purchase compute units.
"""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import time
import zipfile

os.environ.update(CUDA_VISIBLE_DEVICES='0',CUDA_DEVICE_ORDER='PCI_BUS_ID',
    HF_HUB_DISABLE_TELEMETRY='1',HF_HUB_DISABLE_PROGRESS_BARS='1',
    WANDB_MODE='disabled',WANDB_DISABLED='true',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2')


def run(cmd,**kwargs):
    print('RUN',cmd,flush=True)
    return subprocess.run(cmd,check=True,**kwargs)


def main():
    tag=os.environ.get('DFVR_RUN_ID','smoke8')
    if not tag or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-' for c in tag):
        raise ValueError('Run ID must be alphanumeric with optional hyphens')
    if not os.environ.get('DFVR_PRIVATE_ENV'):
        environment=Path('/content/qualified-env-'+tag)
        # Colab's Debian Python omits ensurepip; inherited pip still installs
        # into this interpreter's private sys.prefix.
        run([sys.executable,'-m','venv','--without-pip','--system-site-packages',str(environment)])
        env=dict(os.environ,DFVR_PRIVATE_ENV='1')
        raise SystemExit(subprocess.call([str(environment/'bin/python'),str(Path(__file__).resolve())],env=env))
    source=Path('/content/qualified-source.tar.gz')
    expected=os.environ['DFVR_SOURCE_SHA256']
    if hashlib.sha256(source.read_bytes()).hexdigest()!=expected:raise ValueError('Uploaded source archive hash mismatch')
    root=Path('/content/qualified-source-'+tag);root.mkdir(exist_ok=False)
    # Bootstrap cannot import the not-yet-extracted package. Apply the same
    # bounded extraction contract here; its helper is regression-tested below.
    with tarfile.open(source) as archive:
        members=archive.getmembers()
        if sum(m.size for m in members)>32*1024*1024:raise ValueError('Source archive exceeds size limit')
        for member in members:
            if not (member.isfile() or member.isdir()) or not (root/member.name).resolve().is_relative_to(root):
                raise ValueError('Source archive has unsafe member')
        archive.extractall(root,filter='data')
    run([sys.executable,'-m','pip','install','-q','--disable-pip-version-check','--no-deps','diffdrr==0.6.1','nanodrr==0.1.7'])
    run([sys.executable,'-m','pip','install','-q','--disable-pip-version-check',
        'torchio==1.2.1','roma==1.8.0','jaxtyping==0.3.11','pydicom==3.0.2','nibabel==5.4.2',
        'nvidia-ml-py==13.615.71','psutil==5.9.5','SimpleITK==2.5.8','huggingface_hub==1.33.0',
        'kornia==0.9.2','timm==1.0.31','einops==0.8.2','fastcore==2.2.37','wandb==0.28.1',
        'attrs==26.1.0','pyvista==0.49.2'])
    for cmd in (['git','init','-q'],['git','config','user.name','Source Snapshot'],
        ['git','config','user.email','snapshot@example.invalid'],['git','add','.'],
        ['git','commit','-qm','Exact development-source snapshot; origin recorded separately']):run(cmd,cwd=root)
    upstream=Path('/content/qualified-xvr-'+tag)
    run(['git','clone','-q','--filter=blob:none','--no-checkout','https://github.com/eigenvivek/xvr.git',str(upstream)])
    run(['git','checkout','-q','e5d135ca1aa3deb8eb4989dbbbd12d8277128b6c'],cwd=upstream)
    os.chdir(root);sys.path.insert(0,str(root))
    from experiments.learning_protocol import (use_upstream,DEVELOPMENT_VIEWS,run_stages,wait_owned_process,
        FOUNDATION_REVISION,FOUNDATION_SHA256,verify_warp)
    use_upstream(upstream)
    # Import before expensive downloads; use the actual pinned upstream implementation.
    from xvr.model.trainer import Trainer
    print('PINNED_NATIVE_TRAINER_IMPORTED',flush=True)
    run([sys.executable,'-m','unittest','discover','-s','tests','-p','test_learning_protocol.py'])
    from experiments.prepare_coverage import fetch,verify_entry
    from experiments.coverage import HF_REPO,HF_REVISION
    from huggingface_hub import hf_hub_download
    from experiments.process_resources import run_profiled
    results=Path('/content/qualified-results-'+tag);results.mkdir(exist_ok=False)
    import shutil
    shutil.copyfile(source,results/'executed-source.tar.gz')
    data=Path('/content/qualified-public-data')
    prepare_only=os.environ.get('DFVR_PREPARE_ONLY')=='1'
    catalog=json.loads((root/'outputs/coverage-20261130/acquisition-v4/catalog.json').read_text())
    masks=json.loads((root/'outputs/xvr-learning-20261201/development-mask-manifest.json').read_text())['records']
    def dataset_job(dataset):
        prefix=f'{dataset}/subject01/'
        needed={prefix+n for n in ('volume.nii.gz','fiducials.pt')}
        needed.update(prefix+f'xrays/{v}.{ext}' for v in DEVELOPMENT_VIEWS[dataset] for ext in ('pt','dcm'))
        for entry in catalog['files']:
            if entry['path'] not in needed:continue
            existing=Path('/content/dfvr-temp/diff-fvr-public-data')/entry['path']
            target=data/entry['path']
            if existing.is_file() and not target.exists():
                verify_entry(entry,existing)
                target.parent.mkdir(parents=True,exist_ok=True)
                os.link(existing,target)  # verified public inputs; workers only read them
            else:fetch(entry,data)
        record=next(m for m in masks if m['path']==prefix+'mask.nii.gz')
        mask=Path(hf_hub_download(HF_REPO,record['path'],repo_type='dataset',revision=HF_REVISION,token=False))
        if hashlib.sha256(mask.read_bytes()).hexdigest()!=record['sha256']:raise ValueError('Development mask hash mismatch')
        cmd=[sys.executable,'-m','experiments.exp39_qualified_pipeline','--dataset',dataset,
            '--data-root',str(data),'--upstream',str(upstream),'--output',str(results/dataset),
            '--mask',str(mask),'--steps',os.environ.get('DFVR_STEPS','8')]
        if os.environ.get('DFVR_FOUNDATION')=='1':
            foundation=Path(hf_hub_download('eigenvivek/xvr','wbct/model.pth',revision=FOUNDATION_REVISION,token=False))
            if foundation.stat().st_size!=85184395 or hashlib.sha256(foundation.read_bytes()).hexdigest()!=FOUNDATION_SHA256:
                raise ValueError('Foundation download differs from pinned identity')
            warp=Path(hf_hub_download(HF_REPO,prefix+'warp.txt',repo_type='dataset',revision=HF_REVISION,token=False))
            verify_warp(warp,dataset)
            cmd.extend(['--foundation',str(foundation),'--warp',str(warp)])
        if prepare_only:return dict(command=cmd,cwd=str(root),stage_kind='preparation_only')
        # Track the process tree: profiled workers can start independent sessions.
        process=subprocess.Popen(cmd,start_new_session=True)
        code=wait_owned_process(process,1250)
        if code:raise subprocess.CalledProcessError(code,cmd)
        terminal=json.loads((results/dataset/'terminal.json').read_text())
        if terminal['status']!='complete':raise RuntimeError('Dataset pipeline is incomplete; artifacts retained')
        return dict(terminal=terminal)
    try:
        stages=run_stages([(d,lambda d=d:dataset_job(d)) for d in ('deepfluoro','femur')],results/'dataset-stages')
        print('PREPARATION_STAGES' if prepare_only else 'PILOT_STAGES',json.dumps(stages),flush=True)
    finally:
        zip_path='/content/qualified-results-'+tag+'.zip'
        with zipfile.ZipFile(zip_path,'w',zipfile.ZIP_DEFLATED) as archive:
            for path in results.rglob('*'):
                if path.is_file():archive.write(path,path.relative_to(results).as_posix())
        print('ARTIFACT_READY '+zip_path,flush=True)
    if any(s['status']!='complete' for s in stages):raise SystemExit('One or more dataset stages incomplete')


if __name__=='__main__':main()
