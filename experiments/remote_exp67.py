"""Build the private T4 kernels for exp67 (docs/plans/2026-12-19-exp67-capture-studies.md).

As remote_exp66: a Kaggle script kernel that embeds a hash-verified archive of git-tracked files only, fetches the public
inputs by catalog digest, runs CPU tests, then one smoke case per study and dataset, then every case. Each GPU of the
session is one lane and runs one case at a time. No credentials, checkpoints or medical images enter the script, and the
controller never imports torch.
"""
import argparse
import base64
import hashlib
import json
from pathlib import Path

from experiments import exp67_capture_studies as exp67
from experiments.remote_exp64 import MAX_SESSION_S, check_launch, source_archive, write_kernel
from experiments.remote_exp66 import EXTRA_PIP, EXTRAS as EXP66_EXTRAS

CPU_TESTS = ('test_exp67_capture_studies.py', 'test_capture_range_followup.py', 'test_vessel_pipeline.py', 'test_spectral_search.py',
             'test_success_search.py', 'test_refinement_policies.py', 'test_process_resources.py')
EXTRAS = sorted({*EXP66_EXTRAS, *(f'tests/{t}' for t in CPU_TESTS), exp67.PLAN, exp67.ROSTER, 'docs/plans/2026-12-07-vessel-pipeline.md',
                 'docs/plans/2026-12-07-exp64-roster.json', 'docs/plans/2026-12-02-ljubljana-repaired-cohort-freeze.json'})
RESULTS = 'exp67'

BODY = r'''
import time
T0 = time.time()  # earliest point inside the session that the script can observe
import hashlib, io, json, os, subprocess, sys, tarfile, threading, zipfile, traceback
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
def need(ok, what):
    if not ok:
        raise RuntimeError(what)
need(hashlib.sha256(SOURCE).hexdigest() == META['archive_sha256'], 'archive digest differs from META')
os.environ.update(HF_HUB_DISABLE_TELEMETRY='1', HF_HUB_DISABLE_PROGRESS_BARS='1', OMP_NUM_THREADS='2', MKL_NUM_THREADS='2',
                  CUDA_DEVICE_ORDER='PCI_BUS_ID')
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
caches, data = Path(META['caches']), Path(META['data'])
status = dict(archive_sha256=META['archive_sha256'], origin=META['origin'], tasks=META['tasks'], started=T0, smoke={}, full={}, not_run=[])
lock = threading.Lock()
def persist():
    status['wall_s'] = time.time() - T0
    status['ok'] = ('error' not in status and not status['not_run'] and len(status['full']) == len(META['tasks'])
                    and all(c == 0 for c in status['full'].values()))
    (results / 'launch-status.json').write_text(json.dumps(status, indent=1, default=str))
    partial = work / f"{META['results']}-results.zip.partial"
    with zipfile.ZipFile(partial, 'w', zipfile.ZIP_DEFLATED) as z:
        for p in sorted(results.rglob('*')):
            if p.is_file() and p.suffix in ('.json', '.jsonl', '.log'): z.write(p, p.relative_to(results).as_posix())
    partial.replace(work / f"{META['results']}-results.zip")
def run(cmd, **kw):
    print('RUN', cmd, flush=True); return subprocess.run(cmd, check=True, **kw)
GPU_GATE = ("import torch; from fvr.triton_slice import HAS_TRITON; assert torch.cuda.is_available(), 'no CUDA'; "
            "assert HAS_TRITON, 'Triton missing'; print('GPU GATE OK', torch.__version__, torch.cuda.get_device_name(0))")
# Kaggle ships an unrelated installed `tests` package: bind `tests` to the archive's folder, then run unittest as usual.
TEST_RUNNER = ("import sys, unittest, importlib.machinery as m, importlib.util as u; "
               "s = m.ModuleSpec('tests', None, is_package=True); s.submodule_search_locations = [sys.argv[1]]; "
               "sys.modules['tests'] = u.module_from_spec(s); unittest.main(module=None, argv=['python -m unittest', *sys.argv[2:]])")
try:
    status['snapshot'] = commit_archive(root, META['files'], 'exp67 source archive ' + META['archive_sha256'])
    run([sys.executable, '-m', 'pip', 'install', '-q', '--disable-pip-version-check', '--no-deps', *META['pip_nodeps']])
    run([sys.executable, '-m', 'pip', 'install', '-q', '--disable-pip-version-check', *META['pip_list']])
    env = dict(os.environ, PYTHONPATH=f"{root}{os.pathsep}{root / 'src'}")
    status['hardware'] = subprocess.check_output(['nvidia-smi', '--query-gpu=index,name,uuid,memory.total,driver_version',
                                                  '--format=csv,noheader'], text=True)
    print(status['hardware'], flush=True)
    gpus = status['hardware'].strip().splitlines()
    need(gpus and all('T4' in g for g in gpus), 'exp67 runs on Tesla T4s')
    run([sys.executable, '-c', GPU_GATE], cwd=root, env=dict(env, CUDA_VISIBLE_DEVICES='0'))
    tests = [sys.executable, '-c', TEST_RUNNER, str(root / 'tests'), 'discover']
    for pattern in META['cpu_tests']:
        run(tests + ['-s', 'tests', '-p', pattern], cwd=root, env=dict(env, CUDA_VISIBLE_DEVICES=''))
    from experiments.prepare_coverage import fetch
    catalog = {e['path']: e for e in json.loads((root / 'outputs/coverage-20261130/acquisition-v4/catalog.json').read_text())['files']}
    for path in META['inputs']: fetch(catalog[path], data)
    status['inputs_fetched'] = len(META['inputs']); status['preparation_s'] = time.time() - T0
    persist()
    def case(stage, study, case_id, index):
        cmd = [sys.executable, '-u', '-m', 'experiments.exp67_capture_studies', 'run', '--study', study, '--case-id', case_id,
               '--data-root', str(data), '--output', str(results / stage), '--cache-root', str(caches / f'lane{index}'),
               '--gpu-index', str(index)] + (['--smoke'] if stage == 'smoke' else [])
        log = results / f'{stage}-{study}-{case_id}.log'
        with log.open('x') as handle:
            code = subprocess.call(cmd, cwd=root, env=dict(env, DFVR_SOURCE_SHA256=META['archive_sha256'], DFVR_EXP67_ROSTER=META['roster']),
                                   stdout=handle, stderr=subprocess.STDOUT)
        print(stage, study, case_id, 'gpu', index, 'exit', code, round(time.time() - T0), log.read_text()[-400:], flush=True)
        return code
    def stage(name, tasks):
        queue = deque(tasks)
        def lane(index):
            while True:
                with lock:
                    if not queue: return
                    study, case_id = queue.popleft()
                    if not may_start(time.time() - T0, META['session_limit_s'], META['reserve_s'][study]):
                        status['not_run'].append([name, study, case_id]); continue
                code = case(name, study, case_id, index)
                with lock:
                    status[name][f'{study}/{case_id}'] = code
                    persist()
        with ThreadPoolExecutor(len(gpus)) as pool:
            for future in [pool.submit(lane, i) for i in range(len(gpus))]: future.result()
    stage('smoke', META['smoke'])
    need(not status['not_run'] and all(c == 0 for c in status['smoke'].values()), 'a smoke case failed; no full case started')
    stage('full', META['tasks'])
except Exception as exc:  # aqg: top-level boundary - retain the failure record with partial results
    status.update(error=f'{type(exc).__name__}: {exc}', traceback=traceback.format_exc())
finally:
    with lock: persist()
    if not status['ok']:
        print('FAILED: launch incomplete or a case failed; partial results retained in launch-status.json', flush=True)
    print(json.dumps({k: v for k, v in status.items() if k not in ('traceback', 'tasks')}, indent=1, default=str), flush=True)
'''


def plan_launch(studies):
    """Every case of the given studies, the smoke cases (the first of each study and dataset) and the inputs they read."""
    if not studies or len(set(studies)) != len(studies):
        raise ValueError('Name each study once')
    tasks = [(s, c) for s in studies for c in exp67.study_cases(s)]
    first, inputs = {}, set()
    for study, case_id in tasks:
        case = exp67.load_study_case(study, case_id)
        first.setdefault((study, case['dataset']), (study, case_id))
        names = ['volume.nii.gz', 'fiducials.pt'] + [f'xrays/{v}.{e}' for v in case.get('views', ('frontal', 'lateral')) for e in ('pt', 'dcm')]
        inputs |= {f"{case['dataset']}/{case['subject']}/{n}" for n in names}
    return tasks, list(first.values()), sorted(inputs)


def build(out, user, slug, studies, session_limit_s=MAX_SESSION_S, allow_dirty=False):
    from experiments.remote_exp52_53 import PIP, PIP_NODEPS
    reserve = {s: len(exp67.STUDIES[s]['arms']) * exp67.STUDIES[s]['timeout_s'] for s in studies}
    check_launch(slug, RESULTS, session_limit_s, max(reserve.values()))
    tasks, smoke, inputs = plan_launch(studies)
    raw, files, origin = source_archive(allow_dirty=allow_dirty, extras=sorted({*EXTRAS, exp67.roster_path()}))
    meta = dict(results=RESULTS, archive_sha256=hashlib.sha256(raw).hexdigest(), origin=origin, files=files, pip_nodeps=PIP_NODEPS,
                pip_list=PIP + EXTRA_PIP, cpu_tests=list(CPU_TESTS), tasks=tasks, smoke=smoke, inputs=inputs, reserve_s=reserve,
                roster=exp67.roster_path(), session_limit_s=session_limit_s, root='/tmp/dfvr-src-exp67', work='/kaggle/working', data='/tmp/dfvr-data',
                caches='/tmp/dfvr-caches-exp67')
    code = (f"import base64,json\nSOURCE=base64.b64decode('{base64.b64encode(raw).decode()}')\nMETA=json.loads({json.dumps(json.dumps(meta))})\n"
            + BODY)
    compile(code, f'{slug}.py', 'exec')
    receipt = dict({k: v for k, v in meta.items() if k != 'files'}, kernel_sha256=write_kernel(out, user, slug, code), files=len(files))
    (out / 'source-receipt.json').write_text(json.dumps(receipt, indent=1))
    return receipt


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--user', required=True, help='Kaggle account that owns the private kernel')
    p.add_argument('--slug', required=True)
    p.add_argument('--study', choices=tuple(exp67.STUDIES), action='append', required=True, help='repeat for several; cases run in this order')
    p.add_argument('--session-limit-s', type=int, default=MAX_SESSION_S)
    p.add_argument('--allow-dirty', action='store_true', help='development only: the receipt then lists the dirty paths')
    a = p.parse_args()
    receipt = build(a.out, a.user, a.slug, a.study, a.session_limit_s, a.allow_dirty)
    print(json.dumps(dict(cases=len(receipt['tasks']), inputs=len(receipt['inputs']),
                          **{k: receipt[k] for k in ('smoke', 'archive_sha256', 'kernel_sha256', 'origin')}), indent=1))


if __name__ == '__main__':
    main()
