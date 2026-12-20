"""Build the private T4 kernel for exp66 (docs/plans/2026-12-15-exp66-bone-pipeline.md).

A Kaggle script kernel that also runs on Colab once /kaggle/working exists. It embeds a hash-verified archive of
git-tracked files only (remote_exp64.source_archive), fetches the cohort's public inputs by catalog digest, runs the
smoke case, then each case of the cohort with experiments.exp66_bone_pipeline, and rewrites a status file and the
results zip after every stage. The controller never imports torch: the profiled workers need the GPU to themselves.
No credentials, checkpoints or medical images enter the script.
"""
import argparse
import base64
import hashlib
import json
from pathlib import Path

from experiments.exp66_bone_pipeline import ARM_TIMEOUT_S, ARMS, DFVIEWS, FEMUR_CASES, PLAN, cases
from experiments.remote_exp64 import MAX_SESSION_S, check_launch, source_archive, write_kernel

CPU_TESTS = ('test_exp66_bone_pipeline.py', 'test_spectral_search.py', 'test_success_search.py', 'test_refinement_policies.py',
             'test_process_resources.py', 'test_capture_range_followup.py')
EXTRAS = ['outputs/coverage-20261130/acquisition-v4/catalog.json', 'outputs/coverage-20261130/acquisition-v4/roster.json', PLAN,
          DFVIEWS, *(f'tests/{t}' for t in CPU_TESTS)]
EXTRA_PIP = ['psutil==5.9.5']  # run_profiled; as in exp64
CASE_RESERVE_S = len(ARMS) * ARM_TIMEOUT_S  # a case starts only if all three arms could still run to their timeout
RESULTS = 'exp66'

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
status = dict(archive_sha256=META['archive_sha256'], origin=META['origin'], cases=META['cases'], started=T0, full={}, not_run=[])
def persist():
    status['wall_s'] = time.time() - T0
    status['case_status'] = {p.parent.name: json.loads(p.read_text())['status'] for p in sorted((results / 'full').glob('*/complete.json'))}
    status['ok'] = ('error' not in status and status.get('smoke') == 0 and sorted(status['full']) == sorted(META['cases'])
                    and all(c == 0 for c in status['full'].values()) and sorted(status['case_status']) == sorted(META['cases'])
                    and all(s == 'complete' for s in status['case_status'].values()))
    (results / 'launch-status.json').write_text(json.dumps(status, indent=1, default=str))
    partial = work / f"{META['results']}-results.zip.partial"
    with zipfile.ZipFile(partial, 'w', zipfile.ZIP_DEFLATED) as z:
        for p in results.rglob('*'):
            if p.is_file(): z.write(p, p.relative_to(results).as_posix())
    partial.replace(work / f"{META['results']}-results.zip")
def run(cmd, **kw):
    print('RUN', cmd, flush=True); return subprocess.run(cmd, check=True, **kw)
GPU_GATE = ("import torch; from fvr.triton_slice import HAS_TRITON; assert torch.cuda.is_available(), 'no CUDA'; "
            "c = torch.cuda.get_device_capability(0); assert c >= (7, 0), f'compute capability {c}: Triton slice kernel unsupported'; "
            "assert HAS_TRITON, 'Triton missing'; print('GPU GATE OK', torch.__version__, torch.cuda.get_device_name(0), c)")
# Kaggle ships an unrelated installed `tests` package that shadows the archive's tests/ folder for dotted imports: bind
# `tests` to the archive's folder as a namespace package, then run unittest exactly as `python -m unittest`.
TEST_RUNNER = ("import sys, unittest, importlib.machinery as m, importlib.util as u; "
               "s = m.ModuleSpec('tests', None, is_package=True); s.submodule_search_locations = [sys.argv[1]]; "
               "sys.modules['tests'] = u.module_from_spec(s); unittest.main(module=None, argv=['python -m unittest', *sys.argv[2:]])")
try:
    # The payload tests rebuild the payload from git-tracked files: commit exactly the verified archive.
    status['snapshot'] = commit_archive(root, META['files'], 'exp66 source archive ' + META['archive_sha256'])
    run([sys.executable, '-m', 'pip', 'install', '-q', '--disable-pip-version-check', '--no-deps', *META['pip_nodeps']])
    run([sys.executable, '-m', 'pip', 'install', '-q', '--disable-pip-version-check', *META['pip_list']])
    env = dict(os.environ, PYTHONPATH=f"{root}{os.pathsep}{root / 'src'}")
    status['hardware'] = subprocess.check_output(['nvidia-smi', '--query-gpu=index,name,uuid,memory.total,driver_version',
                                                  '--format=csv,noheader'], text=True)
    print(status['hardware'], flush=True)
    need('T4' in status['hardware'], 'exp66 measures on a Tesla T4')
    run([sys.executable, '-c', GPU_GATE], cwd=root, env=dict(env, CUDA_VISIBLE_DEVICES='0'))
    tests = [sys.executable, '-c', TEST_RUNNER, str(root / 'tests'), 'discover']
    for pattern in META['cpu_tests']:
        run(tests + ['-s', 'tests', '-p', pattern], cwd=root, env=dict(env, CUDA_VISIBLE_DEVICES=''))
    from experiments.prepare_coverage import fetch
    from experiments.exp66_bone_pipeline import input_names  # the files the worker reads (no torch import)
    catalog = {e['path']: e for e in json.loads((root / 'outputs/coverage-20261130/acquisition-v4/catalog.json').read_text())['files']}
    roster = {c['id']: c for c in json.loads((root / 'outputs/coverage-20261130/acquisition-v4/roster.json').read_text())['cases']}
    needed = set()
    for case in META['cases']:
        needed |= {f"{roster[case]['dataset']}/{roster[case]['subject']}/{n}" for n in input_names(roster[case])}
    for path in sorted(needed): fetch(catalog[path], data)
    status['inputs_fetched'] = len(needed)
    gpu_env = dict(env, CUDA_VISIBLE_DEVICES='0', DFVR_SOURCE_SHA256=META['archive_sha256'],
                   DFVR_EXP66_CAPTURE='1' if META.get('capture') else '0', DFVR_EXP66_XVR='1' if META.get('xvr') else '0')
    def exp66(stage, case_ids, extra=()):
        cmd = [sys.executable, '-u', '-m', 'experiments.exp66_bone_pipeline', 'run', *[x for c in case_ids for x in ('--case-id', c)],
               '--data-root', str(data), '--output', str(results / stage), '--cache-root', str(caches / stage), *extra]
        print('RUN', cmd, flush=True)
        log = results / f"{stage}-{'+'.join(case_ids)}.log"
        with log.open('x') as handle:
            code = subprocess.call(cmd, cwd=root, env=gpu_env, stdout=handle, stderr=subprocess.STDOUT)
        print(log.read_text()[-3000:], 'EXIT', code, round(time.time() - T0), flush=True)
        return code
    # Smoke: the first start of one femur and one pelvis case, every arm; any start that raises stops the launch.
    need(may_start(time.time() - T0, META['session_limit_s'], len(META['smoke']) * META['case_reserve_s']),
         'no session time left for the smoke cases')
    status['smoke'] = exp66('smoke', META['smoke'], ['--smoke'])
    persist()
    need(status['smoke'] == 0, 'smoke run failed; cohort not started')
    for case in META['cases']:
        if not may_start(time.time() - T0, META['session_limit_s'], META['case_reserve_s']):
            status['not_run'].append(case)
            continue
        status['full'][case] = exp66('full', [case])
        persist()
except Exception as exc:  # aqg: top-level boundary - retain the failure record with partial results
    status.update(error=f'{type(exc).__name__}: {exc}', traceback=traceback.format_exc())
finally:
    persist()
    if not status['ok']:
        print('FAILED: launch incomplete or a case failed; partial results retained in launch-status.json', flush=True)
    print(json.dumps({k: v for k, v in status.items() if k != 'traceback'}, indent=1, default=str), flush=True)
'''


def smoke_cases():
    """One femur and one pelvis case: both loaders, view sets and orientations run before the cohort."""
    return [FEMUR_CASES[0], cases()[0]]


def build(out, user, slug, session_limit_s, allow_dirty=False, capture=False, xvr=False):
    from experiments.remote_exp52_53 import PIP, PIP_NODEPS
    check_launch(slug, RESULTS, session_limit_s, CASE_RESERVE_S)
    if capture and xvr:
        raise ValueError('Capture sweep and learned starts require separate runs')
    roster = 'docs/plans/2026-12-19-xvr-biplanar-starts.json'
    raw, files, origin = source_archive(allow_dirty=allow_dirty, extras=EXTRAS + ([roster] if xvr else []))
    selected = sorted(json.loads(Path(roster).read_text())['starts']) if xvr else cases()
    smoke = selected[:1] if xvr else smoke_cases()
    meta = dict(results=RESULTS, archive_sha256=hashlib.sha256(raw).hexdigest(), origin=origin, files=files, pip_nodeps=PIP_NODEPS,
                pip_list=PIP + EXTRA_PIP, cpu_tests=list(CPU_TESTS), cases=selected, smoke=smoke, session_limit_s=session_limit_s,
                case_reserve_s=CASE_RESERVE_S, root='/tmp/dfvr-src-exp66', work='/kaggle/working', data='/tmp/dfvr-data',
                caches='/tmp/dfvr-caches-exp66', capture=capture, xvr=xvr)
    header = f"import base64,json\nSOURCE=base64.b64decode('{base64.b64encode(raw).decode()}')\nMETA=json.loads({json.dumps(json.dumps(meta))})\n"
    code = header + BODY
    compile(code, f'{slug}.py', 'exec')
    receipt = dict({k: v for k, v in meta.items() if k != 'files'}, kernel_sha256=write_kernel(out, user, slug, code), files=len(files))
    (out / 'source-receipt.json').write_text(json.dumps(receipt, indent=1))
    return receipt


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--user', required=True, help='Kaggle account that owns the private kernel')
    p.add_argument('--slug', required=True)
    p.add_argument('--session-limit-s', type=int, default=MAX_SESSION_S, help='host session limit, at most 12 h')
    p.add_argument('--allow-dirty', action='store_true', help='development only: the receipt then lists the dirty paths')
    p.add_argument('--capture', action='store_true', help='run eight new starts per specimen across four tiers')
    p.add_argument('--xvr', action='store_true', help='use the two archived XVR predictions on each matched pair')
    a = p.parse_args()
    receipt = build(a.out, a.user, a.slug, a.session_limit_s, a.allow_dirty, a.capture, a.xvr)
    print(json.dumps({k: receipt[k] for k in ('cases', 'smoke', 'archive_sha256', 'kernel_sha256', 'origin')}, indent=1))


if __name__ == '__main__':
    main()
