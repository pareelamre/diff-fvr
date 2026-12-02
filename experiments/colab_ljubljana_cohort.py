"""VM bootstrap for the frozen repaired-adapter Ljubljana vessel cohort (DFVR-LJ-REPAIRED-COHORT-1).

Uploaded with a source archive by the local CLI controller and started detached on a
Colab T4. It verifies the archive and freeze digests, installs pinned packages into a
private venv, fetches only catalog-verified public inputs for the requested subjects,
runs the exp37 controller (one NVML-profiled worker per subject and method) and zips
the results. No account, purchase, or raw-image export actions.

Environment: DFVR_RUN_ID, DFVR_SOURCE_SHA256, DFVR_FREEZE_SHA256, DFVR_SUBJECTS (space separated).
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

os.environ.update(CUDA_VISIBLE_DEVICES='0', CUDA_DEVICE_ORDER='PCI_BUS_ID',
                  HF_HUB_DISABLE_TELEMETRY='1', HF_HUB_DISABLE_PROGRESS_BARS='1',
                  OMP_NUM_THREADS='2', MKL_NUM_THREADS='2')
FREEZE = 'docs/plans/2026-12-02-ljubljana-repaired-cohort-freeze.json'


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
        environment = Path('/content/lj-env-' + tag)
        run([sys.executable, '-m', 'venv', '--without-pip', '--system-site-packages', str(environment)])
        env = dict(os.environ, DFVR_PRIVATE_ENV='1')
        raise SystemExit(subprocess.call([str(environment / 'bin/python'), str(Path(__file__).resolve())], env=env))

    # Hash and extract one private snapshot so a later upload cannot swap the bytes in between.
    source = Path(f'/content/lj-source-{tag}.snapshot.tar.gz')
    shutil.copyfile('/content/lj-source.tar.gz', source)
    if sha256(source) != os.environ['DFVR_SOURCE_SHA256']:
        raise ValueError('Uploaded source archive hash mismatch')
    root = Path('/content/lj-source-' + tag)
    root.mkdir(exist_ok=False)
    with tarfile.open(source) as archive:
        members = archive.getmembers()
        if sum(m.size for m in members) > 32 * 1024 * 1024:
            raise ValueError('Source archive exceeds size limit')
        for member in members:
            if not (member.isfile() or member.isdir()) or not (root / member.name).resolve().is_relative_to(root):
                raise ValueError('Source archive has unsafe member')
        archive.extractall(root, filter='data')
    if sha256(root / FREEZE) != os.environ['DFVR_FREEZE_SHA256']:
        raise ValueError('Frozen protocol differs from the pre-registered digest')
    freeze = json.loads((root / FREEZE).read_text())
    subjects = os.environ['DFVR_SUBJECTS'].split()
    if not subjects or any(s not in freeze['subjects'] for s in subjects):
        raise ValueError('Requested subject is outside the frozen roster')

    run([sys.executable, '-m', 'pip', 'install', '-q', '--disable-pip-version-check', '--no-deps', 'diffdrr==0.6.1'])
    run([sys.executable, '-m', 'pip', 'install', '-q', '--disable-pip-version-check',
         'torchio==1.2.1', 'roma==1.8.0', 'jaxtyping==0.3.11', 'pydicom==3.0.2', 'nibabel==5.4.2',
         'nvidia-ml-py==13.615.71', 'psutil==5.9.5', 'SimpleITK==2.5.8', 'huggingface_hub==1.33.0',
         'kornia==0.9.2', 'timm==1.0.31', 'einops==0.8.2', 'fastcore==2.2.37'])
    for cmd in (['git', 'init', '-q'], ['git', 'config', 'user.name', 'Source Snapshot'],
                ['git', 'config', 'user.email', 'snapshot@example.invalid'], ['git', 'add', '.'],
                ['git', 'commit', '-qm', 'Exact cohort-source snapshot; origin recorded separately']):
        run(cmd, cwd=root)
    os.chdir(root)
    sys.path.insert(0, str(root))
    # Colab site-packages ships a top-level `tests` package that shadows ours; discover by path.
    run([sys.executable, '-m', 'unittest', 'discover', '-s', 'tests', '-p', 'test_ljubljana_cohort.py'])

    from experiments.prepare_coverage import fetch
    catalog = json.loads((root / 'outputs/coverage-20261130/acquisition-v4/catalog.json').read_text())
    data = Path('/content/lj-public-data')
    needed = {'ljubljana/LICENSE'}
    for s in subjects:
        needed.update(f'ljubljana/{s}/{name}' for name in ('volume.nii.gz', 'fiducials.pt'))
        needed.update(f'ljubljana/{s}/xrays/{v}.{ext}' for v in ('frontal', 'lateral') for ext in ('pt', 'dcm'))
    entries = [e for e in catalog['files'] if e['path'] in needed]
    if {e['path'] for e in entries} != needed:
        raise ValueError('Catalog lacks a required public input')
    for entry in entries:
        fetch(entry, data)
    print('INPUTS_VERIFIED', len(entries), flush=True)

    results = Path('/content/lj-results-' + tag)
    s = freeze['settings']
    cmd = [sys.executable, '-m', 'experiments.exp37_ljubljana_vessels', '--data-root', str(data),
           '--output', str(results), '--subjects', *subjects, '--methods', *s['methods'],
           '--scale', str(s['scale']), '--micro-batch', str(s['micro_batch']),
           '--block-res', str(s['block_res']), '--grid-blocks', *map(str, s['grid_blocks']),
           '--freeze', FREEZE, '--freeze-sha256', os.environ['DFVR_FREEZE_SHA256']]
    code = None
    try:
        code = subprocess.call(cmd)
        print('CONTROLLER_EXIT', code, flush=True)
    finally:
        results.mkdir(exist_ok=True)
        write_provenance(results / 'provenance.json', tag, subjects)
        zip_path = Path(f'/content/lj-results-{tag}.zip')
        with zipfile.ZipFile(zip_path, 'x', zipfile.ZIP_DEFLATED) as archive:
            for path in sorted(results.rglob('*')):
                if path.is_file():
                    archive.write(path, path.relative_to(results).as_posix())
        ready = dict(path=str(zip_path), bytes=zip_path.stat().st_size, sha256=sha256(zip_path),
                     controller_exit=code, status='complete' if code == 0 else 'failed')
        Path(f'/content/lj-results-{tag}.ready.json').write_text(json.dumps(ready))
        print('ARTIFACT_READY', json.dumps(ready), flush=True)
    if code != 0:
        raise SystemExit(f'Cohort controller failed with exit {code}; partial results retained')


def write_provenance(path, tag, subjects):
    """Record what produced this bundle: digests, packages and the torch/CUDA build."""
    freeze_pkgs = subprocess.run([sys.executable, '-m', 'pip', 'freeze'], capture_output=True, text=True).stdout
    torch_build = subprocess.run([sys.executable, '-c', 'import torch;print(torch.__version__, torch.version.cuda)'],
                                 capture_output=True, text=True).stdout.split()
    Path(path).write_text(json.dumps(dict(run_id=tag, subjects=subjects,
        source_sha256=os.environ['DFVR_SOURCE_SHA256'], freeze_sha256=os.environ['DFVR_FREEZE_SHA256'],
        torch=torch_build[0] if torch_build else None, cuda=torch_build[1] if len(torch_build) > 1 else None,
        pip_freeze=freeze_pkgs.splitlines()), indent=2))


if __name__ == '__main__':
    main()
