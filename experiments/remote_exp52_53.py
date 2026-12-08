"""Build hash-bound remote launchers for exp52 (Kaggle) and exp53 (Colab).

Local tool only: it packs the committed source into a tar archive, embeds it in
a private Kaggle GPU script, or writes the Colab bootstrap. No credentials,
checkpoints or medical images enter the Kaggle script; Colab receives private
checkpoints only through ``colab upload`` to the user's own ephemeral VM.
"""
import argparse
import base64
import hashlib
import io
import json
from pathlib import Path
import subprocess
import tarfile

ROOT = Path(__file__).resolve().parents[1]
EXTRA = ['outputs/coverage-20261130/acquisition-v4/catalog.json', 'outputs/coverage-20261130/acquisition-v4/roster.json',
         'docs/plans/2026-12-02-ljubljana-repaired-cohort-freeze.json', 'tests/test_refinement_policies.py']
PIP_NODEPS = ['diffdrr==0.6.1', 'nanodrr==0.1.7']
PIP = ['torchio==1.2.1', 'roma==1.8.0', 'jaxtyping==0.3.11', 'pydicom==3.0.2', 'nibabel==5.4.2', 'SimpleITK==2.5.8',
       'huggingface_hub==1.33.0', 'kornia==0.9.2', 'timm==1.0.31', 'einops==0.8.2', 'fastcore==2.2.37', 'nvidia-ml-py==13.615.71', 'pyvista==0.49.2']
XVR_COMMIT = 'e5d135ca1aa3deb8eb4989dbbbd12d8277128b6c'


def source_archive():
    commit = subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True).strip()
    dirty = subprocess.check_output(['git', '-C', str(ROOT), 'status', '--porcelain', '--', 'src', 'experiments', 'tests'], text=True)
    files = sorted(p for p in (ROOT / 'src').rglob('*.py') if '__pycache__' not in p.parts)
    files += sorted((ROOT / 'experiments').glob('*.py')) + [ROOT / e for e in EXTRA]
    buffer = io.BytesIO()
    manifest = {}
    with tarfile.open(fileobj=buffer, mode='w:gz', format=tarfile.PAX_FORMAT) as archive:
        for path in files:
            name = path.relative_to(ROOT).as_posix()
            data = path.read_bytes().replace(b'\r\n', b'\n')  # working-tree snapshot; every file hash-bound below
            info = tarfile.TarInfo(name)
            info.size, info.mtime, info.mode = len(data), 0, 0o644
            archive.addfile(info, io.BytesIO(data))
            manifest[name] = hashlib.sha256(data).hexdigest()
    raw = buffer.getvalue()
    return raw, dict(origin_commit=commit, origin_dirty=dirty.splitlines(), archive_sha256=hashlib.sha256(raw).hexdigest(),
                     files=manifest)


KAGGLE_BODY = r'''
import hashlib, io, json, os, subprocess, sys, tarfile, threading, time, zipfile, traceback
from pathlib import Path
assert hashlib.sha256(SOURCE).hexdigest() == META['archive_sha256']
os.environ.update(HF_HUB_DISABLE_TELEMETRY='1', HF_HUB_DISABLE_PROGRESS_BARS='1', OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', CUDA_DEVICE_ORDER='PCI_BUS_ID')
root = Path('/tmp/dfvr-src'); root.mkdir(exist_ok=False)
with tarfile.open(fileobj=io.BytesIO(SOURCE)) as z:
    members = z.getmembers()
    assert {m.name for m in members} == set(META['files'])
    for m in members:
        assert m.isfile() and (root / m.name).resolve().is_relative_to(root)
        assert hashlib.sha256(z.extractfile(m).read()).hexdigest() == META['files'][m.name]
    z.extractall(root, filter='data')
work = Path('/kaggle/working'); results = work / 'exp52'; results.mkdir(parents=True, exist_ok=True)
status = dict(origin=META['origin_commit'], archive_sha256=META['archive_sha256'], jobs=META['jobs'], started=time.time())
def run(cmd, **kw):
    print('RUN', cmd, flush=True); return subprocess.run(cmd, check=True, **kw)
try:
    run([sys.executable, '-m', 'pip', 'install', '-q', '--disable-pip-version-check', '--no-deps', *META['pip_nodeps']])
    run([sys.executable, '-m', 'pip', 'install', '-q', '--disable-pip-version-check', *META['pip']])
    for c in (['git', 'init', '-q'], ['git', 'config', 'user.name', 'Snapshot'], ['git', 'config', 'user.email', 'snapshot@example.invalid'],
              ['git', 'add', '.'], ['git', 'commit', '-qm', 'exact launcher snapshot; origin ' + META['origin_commit']]):
        run(c, cwd=root)
    run([sys.executable, '-m', 'unittest', 'discover', '-s', 'tests', '-p', 'test_refinement_policies.py'], cwd=root, env=dict(os.environ, PYTHONPATH=str(root)))  # platform 'tests' packages shadow ours
    status['hardware'] = subprocess.check_output(['nvidia-smi', '--query-gpu=index,name,uuid,memory.total,driver_version', '--format=csv,noheader'], text=True)
    sys.path.insert(0, str(root))
    from experiments.prepare_coverage import fetch
    catalog = json.loads((root / 'outputs/coverage-20261130/acquisition-v4/catalog.json').read_text())
    roster = {c['id']: c for c in json.loads((root / 'outputs/coverage-20261130/acquisition-v4/roster.json').read_text())['cases']}
    data = Path('/tmp/dfvr-data'); needed = set()
    for gpu_jobs in META['jobs']:
        for dataset, case in gpu_jobs:
            subject, views = (case, ['frontal', 'lateral']) if dataset == 'ljubljana' else (roster[case]['subject'], roster[case]['views'])
            needed |= {f'{dataset}/{subject}/{n}' for n in ('volume.nii.gz', 'fiducials.pt')}
            needed |= {f'{dataset}/{subject}/xrays/{v}.{e}' for v in views for e in ('pt', 'dcm')}
    entries = [e for e in catalog['files'] if e['path'] in needed]
    assert {e['path'] for e in entries} == needed
    for e in entries: fetch(e, data)
    status['inputs_verified'] = len(entries)
    import torch
    gpus = torch.cuda.device_count(); status['gpus'] = gpus
    queues = [[] for _ in range(max(1, gpus))]
    for i, gpu_jobs in enumerate(META['jobs']): queues[i % len(queues)].extend(gpu_jobs)
    codes = {}
    def lane(index, jobs):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(index), PYTHONPATH=str(root))
        for dataset, case in jobs:
            cmd = [sys.executable, '-u', '-m', 'experiments.exp52_refinement_budget', '--dataset', dataset, '--case-id', case,
                   '--data-root', str(data), '--output', str(results / dataset)] + (['--skip-vessel-reference'] if dataset == 'ljubljana' and META['skip_vessel_reference'] else [])
            with (results / f'lane{index}.log').open('a') as log:
                codes[f'{dataset}/{case}'] = subprocess.call(cmd, cwd=root, env=env, stdout=log, stderr=subprocess.STDOUT)
            print('DONE', dataset, case, codes[f'{dataset}/{case}'], round(time.time() - status['started']), flush=True)
    threads = [threading.Thread(target=lane, args=(i, q)) for i, q in enumerate(queues)]
    for t in threads: t.start()
    for t in threads: t.join()
    status['exit_codes'] = codes
except Exception as exc:  # aqg: top-level boundary - retain the failure record with partial results
    status.update(error=f'{type(exc).__name__}: {exc}', traceback=traceback.format_exc())
finally:
    status['wall_s'] = time.time() - status['started']
    expected = sum(len(j) for j in META['jobs'])
    codes = status.get('exit_codes', {})
    status['ok'] = 'error' not in status and len(codes) == expected and all(c == 0 for c in codes.values())
    if not status['ok']:
        print('FAILED: launch incomplete or a job exited nonzero; partial results retained', flush=True)
    (results / 'launch-status.json').write_text(json.dumps(status, indent=1))
    with zipfile.ZipFile(work / 'exp52-results.zip', 'w', zipfile.ZIP_DEFLATED) as z:
        for p in results.rglob('*'):
            if p.is_file(): z.write(p, p.relative_to(results).as_posix())
    print(json.dumps({k: v for k, v in status.items() if k != 'traceback'}, indent=1), flush=True)
'''


def build_kaggle(args):
    raw, meta = source_archive()
    lanes = [[tuple(j.split(':', 1)) for j in lane.split(',') if j] for lane in args.lane]
    meta.update(jobs=lanes, pip=PIP, pip_nodeps=PIP_NODEPS, skip_vessel_reference=args.skip_vessel_reference)
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    slug = args.slug
    header = f"import base64,json\nSOURCE=base64.b64decode('{base64.b64encode(raw).decode()}')\nMETA=json.loads({json.dumps(json.dumps(meta))})\n"
    (out / f'{slug}.py').write_bytes((header + KAGGLE_BODY).encode())
    (out / 'kernel-metadata.json').write_text(json.dumps(dict(
        id=f'{args.user}/{slug}', title=slug, code_file=f'{slug}.py', language='python', kernel_type='script', is_private=True,
        enable_gpu=True, enable_tpu=False, enable_internet=True, dataset_sources=[], kernel_sources=[], competition_sources=[],
        model_sources=[], machine_shape='NvidiaTeslaT4'), indent=1))
    print(json.dumps(dict(out=str(out), archive_sha256=meta['archive_sha256'], origin=meta['origin_commit'], lanes=lanes)))


COLAB_BOOT = r'''
"""Detached Colab bootstrap for exp53; reads /content/e2e/{source.tar.gz,meta.json,ckpt/*.pt}."""
import hashlib, json, os, subprocess, sys, tarfile, time, zipfile, traceback
from pathlib import Path
base = Path('/content/e2e'); meta = json.loads((base / 'meta.json').read_text())
status = dict(started=time.time(), origin=meta['origin_commit'])
def run(cmd, **kw):
    print('RUN', cmd, flush=True); return subprocess.run(cmd, check=True, **kw)
results = base / 'results'; results.mkdir(exist_ok=True)
try:
    raw = (base / 'source.tar.gz').read_bytes(); assert hashlib.sha256(raw).hexdigest() == meta['archive_sha256']
    root = base / 'src'; root.mkdir(exist_ok=False)
    with tarfile.open(base / 'source.tar.gz') as z:
        for m in z.getmembers():
            assert m.isfile() and (root / m.name).resolve().is_relative_to(root)
            assert hashlib.sha256(z.extractfile(m).read()).hexdigest() == meta['files'][m.name]
        z.extractall(root, filter='data')
    for job, digest in meta['checkpoints'].items():
        assert hashlib.sha256((base / 'ckpt' / f'{job}.pt').read_bytes()).hexdigest() == digest, job
    run([sys.executable, '-m', 'pip', 'install', '-q', '--disable-pip-version-check', '--no-deps', *meta['pip_nodeps']])
    run([sys.executable, '-m', 'pip', 'install', '-q', '--disable-pip-version-check', *meta['pip']])
    for c in (['git', 'init', '-q'], ['git', 'config', 'user.name', 'Snapshot'], ['git', 'config', 'user.email', 'snapshot@example.invalid'],
              ['git', 'add', '.'], ['git', 'commit', '-qm', 'exact launcher snapshot; origin ' + meta['origin_commit']]):
        run(c, cwd=root)
    upstream = base / 'xvr'
    run(['git', 'clone', '-q', '--filter=blob:none', '--no-checkout', 'https://github.com/eigenvivek/xvr.git', str(upstream)])
    run(['git', 'checkout', '-q', meta['xvr_commit']], cwd=upstream)
    run([sys.executable, '-m', 'unittest', 'discover', '-s', 'tests', '-p', 'test_refinement_policies.py'], cwd=root, env=dict(os.environ, PYTHONPATH=str(root)))  # platform 'tests' packages shadow ours
    sys.path.insert(0, str(root))
    from experiments.prepare_coverage import fetch
    from experiments.exp53_end_to_end import select_views
    catalog = json.loads((root / 'outputs/coverage-20261130/acquisition-v4/catalog.json').read_text())['files']
    data = base / 'data'
    status['hardware'] = subprocess.check_output(['nvidia-smi', '--query-gpu=name,uuid,driver_version', '--format=csv,noheader'], text=True)
    codes = {}
    for dataset in meta['datasets']:
        prefix = f'{dataset}/subject01/'
        available = [e['path'].rsplit('/', 1)[1][:-4] for e in catalog if e['path'].startswith(prefix + 'xrays/') and e['path'].endswith('.dcm')]
        views = select_views(dataset, available)
        needed = {prefix + n for n in ('volume.nii.gz', 'fiducials.pt', 'warp.txt')} | {prefix + f'xrays/{v}.{e}' for v in views for e in ('pt', 'dcm')}
        for e in catalog:
            if e['path'] in needed: fetch(e, data)
        ck = base / 'ckpt'
        cmd = [sys.executable, '-u', '-m', 'experiments.exp53_end_to_end', '--dataset', dataset, '--data-root', str(data),
               '--checkpoints', str(ck), '--warp', str(data / prefix / 'warp.txt'), '--upstream', str(upstream),
               '--output', str(results / dataset), '--views', ','.join(views)] + (['--max-views', str(meta['max_views'])] if meta.get('max_views') else [])
        with (results / f'{dataset}.log').open('a') as log:
            codes[dataset] = subprocess.call(cmd, cwd=root, stdout=log, stderr=subprocess.STDOUT, env=dict(os.environ, PYTHONPATH=str(root)))
        print('DONE', dataset, codes[dataset], flush=True)
    status['exit_codes'] = codes
except Exception as exc:  # aqg: top-level boundary - retain the failure record with partial results
    status.update(error=f'{type(exc).__name__}: {exc}', traceback=traceback.format_exc())
finally:
    status['wall_s'] = time.time() - status['started']
    codes = status.get('exit_codes', {})
    status['ok'] = 'error' not in status and len(codes) == len(meta['datasets']) and all(c == 0 for c in codes.values())
    if not status['ok']:
        print('FAILED: launch incomplete or a job exited nonzero; partial results retained', flush=True)
    (results / 'launch-status.json').write_text(json.dumps(status, indent=1))
    with zipfile.ZipFile(base / 'exp53-results.zip', 'w', zipfile.ZIP_DEFLATED) as z:
        for p in results.rglob('*'):
            if p.is_file(): z.write(p, p.relative_to(results).as_posix())
    (base / 'READY').write_text(json.dumps(status.get('exit_codes', {})))
'''


def build_colab(args):
    raw, meta = source_archive()
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    checkpoints = {}
    for dataset in args.datasets:
        for job in (f'main-{dataset}-0-cached', f'main-{dataset}-0-fourier2', f'main-{dataset}-1-fourier2'):
            path = args.checkpoints / f'{job}.pt'
            checkpoints[job] = hashlib.sha256(path.read_bytes()).hexdigest()
    meta.update(pip=PIP, pip_nodeps=PIP_NODEPS, xvr_commit=XVR_COMMIT, datasets=args.datasets, checkpoints=checkpoints,
                max_views=args.max_views)
    (out / 'source.tar.gz').write_bytes(raw)
    (out / 'meta.json').write_text(json.dumps(meta, indent=1))
    (out / 'boot.py').write_bytes(COLAB_BOOT.encode())
    print(json.dumps(dict(out=str(out), archive_sha256=meta['archive_sha256'], origin=meta['origin_commit'], checkpoints=checkpoints)))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='cmd', required=True)
    k = sub.add_parser('kaggle')
    k.add_argument('--out', type=Path, required=True)
    k.add_argument('--slug', required=True)
    k.add_argument('--user', required=True)
    k.add_argument('--lane', action='append', required=True, help='comma-separated dataset:case jobs for one GPU lane')
    k.add_argument('--skip-vessel-reference', action='store_true')
    c = sub.add_parser('colab')
    c.add_argument('--out', type=Path, required=True)
    c.add_argument('--checkpoints', type=Path, required=True)
    c.add_argument('--datasets', nargs='+', default=['femur', 'deepfluoro'])
    c.add_argument('--max-views', type=int)
    args = p.parse_args()
    build_kaggle(args) if args.cmd == 'kaggle' else build_colab(args)


if __name__ == '__main__':
    main()
