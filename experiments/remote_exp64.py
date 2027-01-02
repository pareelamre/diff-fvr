"""Build hash-bound private payloads for exp64's nine patients at a given training budget.

exp65 (docs/plans/2026-12-15-exp65-long-training.md) runs exp64's two kernels with 2000-update initializers. The output
is a private Kaggle script kernel; the same script runs unchanged on a Colab T4 runtime once /kaggle/working exists. The
payload embeds one gzip archive of git-tracked files only: src/**/*.py, experiments/*.py, the CPU tests run on the
worker, the pinned catalog, the frozen exp64 roster and the plans and frozen inputs the training and registration code
reads. No credentials, checkpoints or medical images enter it; CT, X-rays, warps and masks are fetched on the worker
from the pinned public catalog / dataset revision and hash-checked. This tool allocates no compute.
"""
import argparse
import base64
import gzip
import hashlib
import io
import json
from pathlib import Path
import re
import subprocess
import tarfile

ROOT = Path(__file__).resolve().parents[1]
CPU_TESTS = ('test_exp64_nine_patients.py', 'test_learning_protocol.py', 'test_exp61_staged_pipeline.py', 'test_allocator_training.py',
             'test_fourier_training_speed.py', 'test_cone_beam_fvr.py')
EXTRAS = ['outputs/coverage-20261130/acquisition-v4/catalog.json', 'outputs/coverage-20261130/acquisition-v4/roster.json',
          'outputs/refinement-budget-20261205/colab-end-to-end/exp55-inputs.json',
          'outputs/xvr-learning-20261201/development-mask-manifest.json',
          'docs/plans/2026-12-07-exp64-nine-patient-extension.md', 'docs/plans/2026-12-07-exp64-roster.json',
          'docs/plans/2026-12-04-fourier-training-speed.md', 'docs/plans/2026-12-05-fourier-500-comparison.md',
          'docs/plans/2026-12-03-validation-freeze.json', 'docs/evidence/2026-12-03-native500-starts.json',
          'docs/plans/2026-12-15-exp65-long-training.md', 'docs/plans/2026-12-22-exp68-reference.json'] + [f'tests/{t}' for t in CPU_TESTS]
EXTRA_PIP = ['attrs==26.1.0', 'psutil==5.9.5', 'wandb==0.28.1']  # as in exp64
# exp64's slowest patient (femur, T4): native 556 s and Fourier 321 s whole training jobs at 500 updates, 1314 s of
# registration. Four times the updates gives about 2150 + 1180 + 1500 = 4830 s; the reserve adds 25 %.
NEW_PATIENT_RESERVE_S = 6000
MAX_SESSION_S = 43200  # Kaggle's GPU session limit (12 h)

BODY = r'''
import time
T0 = time.time()  # earliest point inside the session that the script can observe
import hashlib, io, json, os, subprocess, sys, tarfile, zipfile, traceback
from pathlib import Path
def need(ok, what):
    if not ok:
        raise RuntimeError(what)
need(hashlib.sha256(SOURCE).hexdigest() == META['archive_sha256'], 'archive digest differs from META')
os.environ.update(HF_HUB_DISABLE_TELEMETRY='1', HF_HUB_DISABLE_PROGRESS_BARS='1', OMP_NUM_THREADS='2', MKL_NUM_THREADS='2',
                  CUDA_DEVICE_ORDER='PCI_BUS_ID', WANDB_MODE='disabled')
root = Path(META['root']); root.mkdir(parents=True, exist_ok=False)
with tarfile.open(fileobj=io.BytesIO(SOURCE)) as z:
    members = z.getmembers()
    need({m.name for m in members} == set(META['files']), 'archive members differ from META')
    for m in members:
        need(m.isfile() and (root / m.name).resolve().is_relative_to(root), f'unsafe archive member {m.name}')
        need(hashlib.sha256(z.extractfile(m).read()).hexdigest() == META['files'][m.name], f'digest of {m.name}')
    z.extractall(root, filter='data')
sys.path.insert(0, str(root))
from experiments.remote_exp64 import commit_archive, may_start
work = Path(META['work']); results = work / META['results']; results.mkdir(parents=True, exist_ok=False)
private, caches, data = Path(META['private']), Path(META['caches']), Path(META['data'])
patients = [tuple(p) for p in META['patients']]
status = dict(kernel=META['kernel'], steps=META['steps'], archive_sha256=META['archive_sha256'], origin=META['origin'],
              attempt=META['attempt'], patients=patients, started=T0, smoke={}, full={})
def persist():
    status['wall_s'] = time.time() - T0
    status['ok'] = 'error' not in status and len(status['full']) == len(patients) and all(r['ok'] for r in status['full'].values())
    (results / 'launch-status.json').write_text(json.dumps(status, indent=1, default=str))
    partial = work / f"{META['results']}-results.zip.partial"
    with zipfile.ZipFile(partial, 'w', zipfile.ZIP_DEFLATED) as z:
        for p in results.rglob('*'):
            if p.is_file() and p.suffix not in ('.pt', '.pth', '.ckpt'): z.write(p, p.relative_to(results).as_posix())
    partial.replace(work / f"{META['results']}-results.zip")
def run(cmd, **kw):
    print('RUN', cmd, flush=True); return subprocess.run(cmd, check=True, **kw)
GPU_GATE = ("import torch; from fvr.triton_slice import HAS_TRITON; assert torch.cuda.is_available(), 'no CUDA'; "
            "c = torch.cuda.get_device_capability(0); assert c >= (7, 0), f'compute capability {c}: Triton slice kernel unsupported'; "
            "assert HAS_TRITON, 'Triton missing'; x = torch.randn(4, 4, device='cuda').to(torch.bfloat16); assert torch.isfinite((x * 2).float()).all(); "
            "print('GPU GATE OK', torch.__version__, torch.cuda.get_device_name(0), c)")
# Kaggle ships an unrelated installed `tests` package that shadows the archive's tests/ folder for dotted imports: bind
# `tests` to the archive's folder as a namespace package, then run unittest exactly as `python -m unittest`.
TEST_RUNNER = ("import sys, unittest, importlib.machinery as m, importlib.util as u; "
               "s = m.ModuleSpec('tests', None, is_package=True); s.submodule_search_locations = [sys.argv[1]]; "
               "sys.modules['tests'] = u.module_from_spec(s); unittest.main(module=None, argv=['python -m unittest', *sys.argv[2:]])")
try:
    # The training worker binds its identity to a git snapshot of the executed tree: commit exactly the verified archive.
    status['snapshot'] = commit_archive(root, META['files'], 'exp64 source archive ' + META['archive_sha256'])
    run([sys.executable, '-m', 'pip', 'install', '-q', '--disable-pip-version-check', '--no-deps', *META['pip_nodeps']])
    run([sys.executable, '-m', 'pip', 'install', '-q', '--disable-pip-version-check', *META['pip_list']])
    upstream = Path(META['upstream'])
    run(['git', 'clone', '-q', '--filter=blob:none', '--no-checkout', 'https://github.com/eigenvivek/xvr.git', str(upstream)])
    run(['git', 'checkout', '-q', META['xvr_commit']], cwd=upstream)
    status['xvr_commit'] = subprocess.check_output(['git', '-C', str(upstream), 'rev-parse', 'HEAD'], text=True).strip()
    need(status['xvr_commit'] == META['xvr_commit'], 'XVR checkout differs from the pinned commit')
    env = dict(os.environ, PYTHONPATH=str(root))
    gpu_env = dict(env, CUDA_VISIBLE_DEVICES='0', PYTHONPATH=f"{root}{os.pathsep}{root / 'src'}")
    status['hardware'] = subprocess.check_output(['nvidia-smi', '--query-gpu=index,name,uuid,memory.total,driver_version',
                                                  '--format=csv,noheader'], text=True)
    print(status['hardware'], flush=True)
    need('T4' in status['hardware'], 'exp65 runs on a Tesla T4, as exp64 did')
    run([sys.executable, '-c', GPU_GATE], cwd=root, env=gpu_env)
    tests = [sys.executable, '-c', TEST_RUNNER, str(root / 'tests'), 'discover']
    for pattern in META['cpu_tests']:
        run(tests + ['-s', 'tests', '-p', pattern], cwd=root, env=dict(env, CUDA_VISIBLE_DEVICES=''))
    run(tests + ['-v', '-s', 'tests', '-p', 'test_cone_beam_fvr.py', '-k', 'TestStreamingBuild'], cwd=root, env=gpu_env)
    from experiments.prepare_coverage import fetch
    from huggingface_hub import hf_hub_download
    catalog = {e['path']: e for e in json.loads((root / 'outputs/coverage-20261130/acquisition-v4/catalog.json').read_text())['files']}
    roster = json.loads((root / META['roster']).read_text())['patients']
    foundation = Path(hf_hub_download('eigenvivek/xvr', 'wbct/model.pth', revision=META['foundation_revision'], token=False))
    need(hashlib.sha256(foundation.read_bytes()).hexdigest() == META['foundation_sha256'], 'foundation hash')
    masks, fetched = {}, 0
    for d, s in patients:
        entry = roster[f'{d}/{s}']
        needed = {f'{d}/{s}/{n}' for n in ('volume.nii.gz', 'fiducials.pt', 'warp.txt')} | {f'{d}/{s}/xrays/{v}.{e}' for v in entry['views'] for e in ('pt', 'dcm')}
        for path in sorted(needed): fetch(catalog[path], data)
        fetched += len(needed)
        masks[(d, s)] = Path(hf_hub_download(META['hf_repo'], entry['mask']['path'], repo_type='dataset', revision=META['hf_revision'], token=False))
        need(hashlib.sha256(masks[(d, s)].read_bytes()).hexdigest() == entry['mask']['sha256'], f'{d}/{s} mask hash')
    status['inputs_fetched'] = fetched
    def call(cmd, log):
        with log.open('x') as handle:
            code = subprocess.call([str(c) for c in cmd], cwd=root, env=dict(env, CUDA_VISIBLE_DEVICES='0'), stdout=handle, stderr=subprocess.STDOUT)
        print(log.read_text()[-3000:], flush=True)
        return code
    def patient(index, d, s, stage):
        if not may_start(time.time() - T0, META['session_limit_s'], META['new_patient_reserve_s']):
            return dict(ok=False, not_run='insufficient session time left for a whole patient')
        smoke = stage == 'smoke'
        folder = results / stage / f'{d}-{s}'; folder.mkdir(parents=True, exist_ok=False)
        warp = data / d / s / 'warp.txt'
        record = dict(train=call([sys.executable, '-u', '-m', 'experiments.exp64_nine_patients', 'train', '--data-root', data, '--upstream', upstream,
                                  '--foundation', foundation, '--warp', warp, '--output', folder / 'training',
                                  '--private-root', private / stage / f'{d}-{s}', '--cache-root', caches / stage / f'{d}-{s}',
                                  '--dataset', d, '--subject', s, '--index', index, '--steps', 32 if smoke else META['steps'],
                                  '--archive-sha', META['archive_sha256']], folder / 'training.log'))
        if record['train'] == 0:
            views = ['--smoke', '--views', roster[f'{d}/{s}']['views'][0]] if smoke else []
            record['register'] = call([sys.executable, '-u', '-m', 'experiments.exp64_nine_patients', 'register', '--data-root', data,
                                       '--mask', masks[(d, s)], '--warp', warp, '--upstream', upstream,
                                       '--training', folder / 'training' / 'training.json', '--output', folder / 'register',
                                       '--dataset', d, '--subject', s, '--steps', META['steps'], *views], folder / 'register.log')
        record['ok'] = record['train'] == 0 and record.get('register') == 0
        print('PATIENT', stage, d, s, record, round(time.time() - T0), flush=True)
        return record
    t0 = time.time()
    for i, (d, s) in enumerate(patients):
        if (d, s) in [tuple(p) for p in META['smoke']]:
            status['smoke'][f'{d}/{s}'] = patient(i, d, s, 'smoke')
            persist()
    status['smoke_s'] = time.time() - t0
    need(all(r['ok'] for r in status['smoke'].values()), 'smoke run failed or did not fit; full run not started')
    for i, (d, s) in enumerate(patients):
        status['full'][f'{d}/{s}'] = patient(i, d, s, 'full')
        persist()
except Exception as exc:  # aqg: top-level boundary - retain the failure record with partial results
    status.update(error=f'{type(exc).__name__}: {exc}', traceback=traceback.format_exc())
finally:
    persist()
    if not status['ok']:
        print('FAILED: launch incomplete or a patient failed; partial results retained in launch-status.json', flush=True)
    print(json.dumps({k: v for k, v in status.items() if k != 'traceback'}, indent=1, default=str), flush=True)
'''


def commit_archive(root, files, message):
    """Commit exactly the archive's files in a fresh repository at ``root``; returns the commit. Literal paths, force-added:
    files written after extraction (the payload's own __pycache__) and ignore rules cannot change the committed tree."""
    git = ['git', '--literal-pathspecs', '-C', str(root), '-c', 'core.autocrlf=false', '-c', 'user.name=dfvr-snapshot',
           '-c', 'user.email=dfvr-snapshot@localhost']
    subprocess.run(['git', 'init', '-q', str(root)], check=True)
    subprocess.run(git + ['add', '-f', '--pathspec-from-file=-', '--pathspec-file-nul'], input='\0'.join(sorted(files)), text=True,
                   check=True)
    subprocess.run(git + ['commit', '-q', '-m', message], check=True)
    if set(subprocess.check_output(git + ['ls-files', '-z'], text=True).split('\0')) - {''} != set(files):
        raise ValueError('committed tree differs from the archive')
    return subprocess.check_output(git + ['rev-parse', 'HEAD'], text=True).strip()


def may_start(elapsed_s, limit_s, reserve_s):
    """A new patient starts only while a whole patient still fits in the session."""
    return elapsed_s + reserve_s <= limit_s


def source_archive(root=ROOT, allow_dirty=False, extras=EXTRAS):
    """Deterministic gzip archive (LF line ends, mtime 0) of git-tracked regular files: src/**/*.py, experiments/*.py and
    ``extras``. Scripts that draw figures (experiments/make_*.py) enter it only as extras: no job needs them, and Kaggle takes at most 1 MB.
    Untracked and ignored files never enter it; modified tracked files only with ``allow_dirty``."""
    root = Path(root).resolve()

    def git(*args):
        return subprocess.check_output(['git', '-C', str(root), *args], text=True)
    dirty = git('status', '--porcelain', '--', 'src', 'experiments', 'tests', 'docs', 'outputs').rstrip()
    if dirty and not allow_dirty:
        raise ValueError(f'Uncommitted source would not match the recorded origin commit:\n{dirty}')
    origin = git('rev-parse', 'HEAD').strip()
    tracked = set(git('ls-files', '-z', '--', 'src', 'experiments', *extras).split('\0')) - {''}
    untracked = [e for e in extras if e not in tracked]
    if untracked:
        raise ValueError(f'Launch inputs are not tracked at the origin commit: {untracked}')
    names = sorted({n for n in tracked if n.endswith('.py') and not n.startswith('experiments/make_')
                    and (n.startswith('src/') or (n.startswith('experiments/') and n.count('/') == 1))} | set(extras))
    buffer, files = io.BytesIO(), {}
    with tarfile.open(fileobj=buffer, mode='w', format=tarfile.PAX_FORMAT) as archive:
        for name in names:
            path = root / name
            if path.is_symlink() or not path.is_file() or not path.resolve().is_relative_to(root):
                raise ValueError(f'{name}: not a regular file inside the repository')
            data = path.read_bytes().replace(b'\r\n', b'\n')
            info = tarfile.TarInfo(name)
            info.size, info.mtime, info.mode = len(data), 0, 0o644
            archive.addfile(info, io.BytesIO(data))
            files[name] = hashlib.sha256(data).hexdigest()
    raw = gzip.compress(buffer.getvalue(), mtime=0)
    with tarfile.open(fileobj=io.BytesIO(raw)) as archive:
        if {m.name: hashlib.sha256(archive.extractfile(m).read()).hexdigest() for m in archive.getmembers()} != files:
            raise ValueError('Archive round trip differs')
    return raw, files, dict(origin=origin, dirty=dirty.splitlines())


def write_kernel(out, user, slug, code):
    """The private T4 Kaggle kernel folder; returns the script's digest."""
    out.mkdir(parents=True, exist_ok=False)
    (out / f'{slug}.py').write_bytes(code.encode())
    (out / 'kernel-metadata.json').write_text(json.dumps(dict(
        id=f'{user}/{slug}', title=slug, code_file=f'{slug}.py', language='python', kernel_type='script', is_private=True,
        enable_gpu=True, enable_tpu=False, enable_internet=True, dataset_sources=[], kernel_sources=[], competition_sources=[],
        model_sources=[], machine_shape='NvidiaTeslaT4'), indent=1))
    return hashlib.sha256(code.encode()).hexdigest()


def check_launch(slug, results, session_limit_s, reserve_s):
    if not re.fullmatch(r'[a-z0-9][a-z0-9-]{0,49}', slug) or not re.fullmatch(r'[a-z0-9_-]{1,30}', results):
        raise ValueError('Invalid slug or results folder')
    if not reserve_s < session_limit_s <= MAX_SESSION_S:
        raise ValueError(f'Session limit must exceed the reserve and stay within {MAX_SESSION_S} s')


def build(out, user, slug, kernel, steps, results, attempt, session_limit_s, allow_dirty=False):
    from experiments.exp64_nine_patients import KERNELS, TRAIN_TIMEOUT_S
    if kernel not in KERNELS or steps not in TRAIN_TIMEOUT_S or steps == 32:
        raise ValueError('Kernel or training budget outside the plan')
    return assemble(out, user, slug, kernel, KERNELS[kernel], steps, results, attempt, session_limit_s, NEW_PATIENT_RESERVE_S,
                    allow_dirty=allow_dirty)


def assemble(out, user, slug, kernel, patients, steps, results, attempt, session_limit_s, reserve_s, extras=EXTRAS, cpu_tests=CPU_TESTS,
             body=BODY, allow_dirty=False, smoke=None):
    """Write the private kernel folder that runs ``body`` for ``patients``; returns its receipt. ``smoke``: the patients of the
    32-update stage, by default the first of each anatomy."""
    from experiments.exp64_nine_patients import HF_REPO, HF_REVISION, ROSTER, check_roster, load_catalog
    from experiments.learning_protocol import EXP64_ROSTER, FOUNDATION_REVISION, FOUNDATION_SHA256, XVR_REVISION
    from experiments.remote_exp52_53 import PIP, PIP_NODEPS, XVR_COMMIT
    check_launch(slug, results, session_limit_s, reserve_s)
    if XVR_COMMIT != XVR_REVISION:
        raise ValueError('Pinned XVR revisions differ')
    check_roster(json.loads(ROSTER.read_text(encoding='utf-8')), load_catalog())
    raw, files, origin = source_archive(allow_dirty=allow_dirty, extras=extras)
    smoke = smoke or [next(p for p in patients if p[0] == d) for d in ('deepfluoro', 'femur') if any(p[0] == d for p in patients)]
    meta = dict(kernel=kernel, steps=steps, results=results, attempt=attempt, archive_sha256=hashlib.sha256(raw).hexdigest(),
                origin=origin, files=files, pip_nodeps=PIP_NODEPS, pip_list=PIP + EXTRA_PIP, xvr_commit=XVR_COMMIT, hf_repo=HF_REPO,
                hf_revision=HF_REVISION, roster=EXP64_ROSTER, foundation_revision=FOUNDATION_REVISION,
                foundation_sha256=FOUNDATION_SHA256, cpu_tests=list(cpu_tests), patients=[list(p) for p in patients],
                smoke=[list(p) for p in smoke], session_limit_s=session_limit_s, new_patient_reserve_s=reserve_s,
                root='/tmp/dfvr-src-exp64', work='/kaggle/working', data='/tmp/dfvr-data', upstream='/tmp/xvr-pinned',
                private='/tmp/dfvr-private', caches='/tmp/dfvr-caches')
    header = f"import base64,json\nSOURCE=base64.b64decode('{base64.b64encode(raw).decode()}')\nMETA=json.loads({json.dumps(json.dumps(meta))})\n"
    code = header + body
    compile(code, f'{slug}.py', 'exec')
    receipt = dict({k: v for k, v in meta.items() if k != 'files'}, kernel_sha256=write_kernel(out, user, slug, code), files=len(files))
    (out / 'source-receipt.json').write_text(json.dumps(receipt, indent=1))
    return receipt


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--user', required=True, help='Kaggle account that owns the private kernel')
    p.add_argument('--slug', required=True)
    p.add_argument('--kernel', choices=('a', 'b'), required=True)
    p.add_argument('--steps', type=int, choices=(500, 2000), required=True)
    p.add_argument('--results', help='results folder and zip stem inside /kaggle/working (default: exp65 at 2000 updates, else exp64)')
    p.add_argument('--attempt', type=int, default=1)
    p.add_argument('--session-limit-s', type=int, default=MAX_SESSION_S, help='host session limit, at most 12 h')
    p.add_argument('--allow-dirty', action='store_true', help='development only: the receipt then lists the dirty paths')
    a = p.parse_args()
    results = a.results or ('exp65' if a.steps == 2000 else 'exp64')
    receipt = build(a.out, a.user, a.slug, a.kernel, a.steps, results, a.attempt, a.session_limit_s, a.allow_dirty)
    print(json.dumps({k: receipt[k] for k in ('kernel', 'steps', 'patients', 'archive_sha256', 'kernel_sha256', 'origin')}, indent=1))


if __name__ == '__main__':
    main()
