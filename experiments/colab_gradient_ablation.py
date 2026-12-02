"""VM bootstrap for exp41 (DFVR-GRADIENT-ABLATION-1): pinned native XVR loss, public development inputs.

Started detached by the local CLI controller next to a source archive. Verifies the archive
digest, installs pinned packages into a private venv, checks out XVR at the pinned commit,
fetches catalog-verified subject01 development inputs, runs exp41 for both datasets and zips
the JSON results. No training, registration, account, purchase or raw-image export actions.

Environment: DFVR_RUN_ID, DFVR_SOURCE_SHA256, DFVR_DEVICE (cuda|cpu), DFVR_CONFIGS (optional).
"""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import zipfile

os.environ.update(HF_HUB_DISABLE_TELEMETRY='1', HF_HUB_DISABLE_PROGRESS_BARS='1',
                  WANDB_MODE='disabled', WANDB_DISABLED='true')
XVR = 'e5d135ca1aa3deb8eb4989dbbbd12d8277128b6c'


def run(cmd, **kwargs):
    print('RUN', cmd, flush=True)
    return subprocess.run(cmd, check=True, **kwargs)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def main():
    tag = os.environ['DFVR_RUN_ID']
    if not tag or any(c not in 'abcdefghijklmnopqrstuvwxyz0123456789-' for c in tag):
        raise ValueError('Run ID must be lowercase alphanumeric with optional hyphens')
    if not os.environ.get('DFVR_PRIVATE_ENV'):
        environment = Path('/content/ga-env-' + tag)
        run([sys.executable, '-m', 'venv', '--without-pip', '--system-site-packages', str(environment)])
        env = dict(os.environ, DFVR_PRIVATE_ENV='1')
        raise SystemExit(subprocess.call([str(environment / 'bin/python'), str(Path(__file__).resolve())], env=env))
    # Hash and extract one private snapshot so a later upload cannot swap the bytes in between.
    source = Path(f'/content/ga-source-{tag}.snapshot.tar.gz')
    shutil.copyfile('/content/ga-source.tar.gz', source)
    if sha256(source) != os.environ['DFVR_SOURCE_SHA256']:
        raise ValueError('Uploaded source archive hash mismatch')
    root = Path('/content/ga-source-' + tag)
    root.mkdir(exist_ok=False)
    with tarfile.open(source) as archive:
        for member in archive.getmembers():
            if not (member.isfile() or member.isdir()) or not (root / member.name).resolve().is_relative_to(root):
                raise ValueError('Source archive has unsafe member')
        archive.extractall(root, filter='data')
    run([sys.executable, '-m', 'pip', 'install', '-q', '--disable-pip-version-check', '--no-deps', 'diffdrr==0.6.1'])
    run([sys.executable, '-m', 'pip', 'install', '-q', '--disable-pip-version-check',
         'torchio==1.2.1', 'roma==1.8.0', 'jaxtyping==0.3.11', 'pydicom==3.0.2', 'nibabel==5.4.2',
         'nvidia-ml-py==13.615.71', 'psutil==5.9.5', 'SimpleITK==2.5.8', 'huggingface_hub==1.33.0',
         'kornia==0.9.2', 'timm==1.0.31', 'einops==0.8.2', 'fastcore==2.2.37', 'wandb==0.28.1',
         'attrs==26.1.0', 'pyvista==0.49.2'])
    upstream = Path('/content/ga-xvr-' + tag)
    run(['git', 'clone', '-q', '--filter=blob:none', '--no-checkout', 'https://github.com/eigenvivek/xvr.git',
         str(upstream)])
    run(['git', 'checkout', '-q', XVR], cwd=upstream)
    os.chdir(root)
    sys.path.insert(0, str(root))
    from experiments.prepare_coverage import fetch
    from experiments.learning_protocol import DEVELOPMENT_VIEWS
    catalog = json.loads((root / 'outputs/coverage-20261130/acquisition-v4/catalog.json').read_text())
    data = Path('/content/ga-public-data')
    results = Path('/content/ga-results-' + tag)
    results.mkdir(exist_ok=False)
    status = {}
    try:
        for dataset in ('deepfluoro', 'femur'):
            prefix = f'{dataset}/subject01/'
            needed = {prefix + n for n in ('volume.nii.gz', 'fiducials.pt')}
            needed.update(prefix + f'xrays/{v}.{ext}' for v in DEVELOPMENT_VIEWS[dataset] for ext in ('pt', 'dcm'))
            entries = [e for e in catalog['files'] if e['path'] in needed]
            if {e['path'] for e in entries} != needed:
                raise ValueError('Catalog lacks a required public input')
            for entry in entries:
                fetch(entry, data)
            cmd = [sys.executable, '-m', 'experiments.exp41_gradient_ablation', '--dataset', dataset,
                   '--data-root', str(data), '--upstream', str(upstream),
                   '--output', str(results / f'{dataset}.json'), '--device', os.environ.get('DFVR_DEVICE', 'cuda')]
            if os.environ.get('DFVR_CONFIGS'):
                cmd += ['--configs', os.environ['DFVR_CONFIGS']]
            with (results / f'{dataset}.log').open('x') as log:
                status[dataset] = subprocess.call(cmd, stdout=log, stderr=subprocess.STDOUT)
            print('DATASET_EXIT', dataset, status[dataset], flush=True)
    finally:
        pkgs = subprocess.run([sys.executable, '-m', 'pip', 'freeze'], capture_output=True, text=True).stdout
        (results / 'provenance.json').write_text(json.dumps(dict(run_id=tag, xvr_commit=XVR,
            source_sha256=os.environ['DFVR_SOURCE_SHA256'], device=os.environ.get('DFVR_DEVICE', 'cuda'),
            configs=os.environ.get('DFVR_CONFIGS'), pip_freeze=pkgs.splitlines()), indent=2))
        zip_path = Path(f'/content/ga-results-{tag}.zip')
        with zipfile.ZipFile(zip_path, 'x', zipfile.ZIP_DEFLATED) as archive:
            for path in sorted(results.rglob('*')):
                if path.is_file():
                    archive.write(path, path.relative_to(results).as_posix())
        ready = dict(path=str(zip_path), bytes=zip_path.stat().st_size, sha256=sha256(zip_path), status=status)
        Path(f'/content/ga-results-{tag}.ready.json').write_text(json.dumps(ready))
        print('ARTIFACT_READY', json.dumps(ready), flush=True)
    if len(status) != 2 or any(status.values()):
        raise SystemExit(f'Ablation incomplete: {status}; partial results retained')


if __name__ == '__main__':
    main()
