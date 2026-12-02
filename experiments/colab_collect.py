"""Collect a finished run by CLI, verify its bytes, then release idle compute.

This is the current job's cleanup controller, not a recurring automation.
It performs no model computation and never releases before verified download.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import time


def parse_snapshot(output,expected_path):
    lines=[line.removeprefix('DFVR_EXPORT ') for line in output.splitlines() if line.startswith('DFVR_EXPORT ')]
    if not lines:return None
    result=json.loads(lines[-1]);ready=result['ready']
    if ready is not None and (ready['path']!=expected_path or not 0<ready['bytes']<=4*1024**3
            or re.fullmatch('[a-f0-9]{64}',ready['sha256']) is None):
        raise ValueError('Unexpected export identity')
    return result


def verify_download(path,ready):
    path=Path(path);digest=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):digest.update(block)
    if path.stat().st_size!=ready['bytes'] or digest.hexdigest()!=ready['sha256']:
        raise ValueError('Downloaded artifact does not match completed remote export')


def promote_download(partial,output):
    # Windows antivirus/indexing can retain a just-downloaded large file briefly.
    for attempt in range(40):
        try:
            Path(partial).replace(output);return
        except PermissionError:
            if attempt==39:raise
            time.sleep(.25)


def probe_snapshot(colab,session,probe,expected,env):
    try:
        result=subprocess.run([colab,'exec','-s',session,'-f',str(probe),'--timeout','60'],
            capture_output=True,text=True,encoding='utf-8',env=env,timeout=120)
    except subprocess.TimeoutExpired:
        print('PROBE_RETRY: Colab connection timeout; runtime unchanged',flush=True)
        return None
    return parse_snapshot(result.stdout,expected) if result.returncode==0 else None


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--colab',required=True);p.add_argument('--session',required=True)
    p.add_argument('--remote-root',required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--max-wait-s',type=int,default=7200)
    args=p.parse_args()
    if re.fullmatch('/content/qualified-gpu-[A-Za-z0-9-]+',args.remote_root) is None:
        raise ValueError('Collector is restricted to this experiment output prefix')
    expected=args.remote_root+'.zip'
    code="""import json,subprocess
from pathlib import Path
root=Path(ROOT)
p=root/'export-ready.json'
ready=json.loads(p.read_text()) if p.exists() and p.stat().st_size<=1024 else None
gpu=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).split()
print('DFVR_EXPORT '+json.dumps(dict(ready=ready,gpu_pids=gpu)))
""".replace('ROOT',repr(args.remote_root))
    args.output.parent.mkdir(parents=True,exist_ok=True)
    env=dict(os.environ,PYTHONIOENCODING='utf-8')
    with tempfile.TemporaryDirectory(prefix='dfvr-collect-') as tmp:
        probe=Path(tmp)/'probe.py';probe.write_text(code,encoding='utf-8')
        deadline=time.monotonic()+args.max_wait_s
        while time.monotonic()<deadline:
            snapshot=probe_snapshot(args.colab,args.session,probe,expected,env)
            if snapshot is None or snapshot['ready'] is None:
                time.sleep(30);continue
            ready=snapshot['ready']
            if args.output.exists():verify_download(args.output,ready)
            else:
                partial=args.output.with_suffix('.partial')
                if not partial.exists():
                    subprocess.run([args.colab,'download','-s',args.session,expected,str(partial)],
                        check=True,env=env,timeout=600)
                verify_download(partial,ready);promote_download(partial,args.output)
            print('ARTIFACT_VERIFIED',args.output,ready['sha256'],flush=True)
            current=probe_snapshot(args.colab,args.session,probe,expected,env)
            if current is None:
                time.sleep(30);continue
            if current['gpu_pids']:
                print('RUNTIME_RETAINED: another GPU context is active',flush=True);return
            subprocess.run([args.colab,'stop','-s',args.session],check=True,env=env,timeout=120)
            print('RUNTIME_RELEASED',args.session,flush=True);return
    raise TimeoutError('No verified export before collection deadline; runtime retained to protect results')


if __name__=='__main__':main()
