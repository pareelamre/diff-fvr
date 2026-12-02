"""Run hash-bound prepared development commands after exclusive GPU access.

No allocation, purchasing, account changes, or raw-image export. Invoke through
Colab CLI in the private environment prepared by colab_qualified_pilot.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import zipfile


def load_prepared(path,expected):
    path=Path(path)
    if path.stat().st_size>64*1024:raise ValueError('Prepared command file exceeds bound')
    raw=path.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=expected:raise ValueError('Prepared command identity differs')
    rows=[json.loads(line) for line in raw.decode().splitlines()]
    if len(rows)!=2 or {r['stage'] for r in rows}!={'deepfluoro','femur'} or any(r['status']!='complete' for r in rows):
        raise ValueError('Prepared dataset roster is incomplete')
    return rows


def bounded_command(command,steps,output,*,candidates=None,timeout=None):
    if not 8<=steps<=1000 or steps%4:raise ValueError('Pilot steps require8..1000 in multiples of4')
    command=list(command)
    command[command.index('--steps')+1]=str(steps)
    command[command.index('--output')+1]=str(output)
    for key,value,valid in (('--candidates',candidates,candidates in (16,64)),
            ('--timeout-s',timeout,timeout is not None and 1200<=timeout<=7200)):
        if value is None:continue
        if not valid:raise ValueError('Unsupported bounded pilot override: '+key)
        if key in command:command[command.index(key)+1]=str(value)
        else:command.extend([key,str(value)])
    return command


def export_results(root):
    from experiments.learning_protocol import write_new
    root=Path(root);zip_path=root.with_suffix('.zip')
    with zipfile.ZipFile(zip_path,'x',zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(root.rglob('*')):
            if not path.is_file():continue
            if path.is_symlink() or not path.resolve().is_relative_to(root.resolve()):
                raise ValueError('Unexpected linked result artifact')
            archive.write(path,path.relative_to(root).as_posix())
    digest=hashlib.sha256()
    with zip_path.open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):digest.update(block)
    result=dict(path=str(zip_path),bytes=zip_path.stat().st_size,sha256=digest.hexdigest())
    write_new(root/'export-ready.json',result)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source-root',type=Path,required=True)
    p.add_argument('--source-commit',required=True)
    p.add_argument('--prepared',type=Path,required=True);p.add_argument('--prepared-sha',required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--steps',type=int,required=True)
    p.add_argument('--candidates',type=int,choices=(16,64));p.add_argument('--timeout-s',type=int)
    args=p.parse_args()
    if args.output.exists() or args.output.with_suffix('.zip').exists():raise FileExistsError('Refusing to overwrite an earlier run')
    rows=load_prepared(args.prepared,args.prepared_sha)
    # Validate all overrides before any subprocess or output mutation.
    commands={r['stage']:bounded_command(r['result']['command'],args.steps,args.output/r['stage'],
        candidates=args.candidates,timeout=args.timeout_s) for r in rows}
    revision=subprocess.check_output(['git','-C',str(args.source_root),'rev-parse','HEAD'],text=True).strip()
    dirty=subprocess.check_output(['git','-C',str(args.source_root),'status','--porcelain','--','src','experiments','tests'],text=True)
    if revision!=args.source_commit or dirty:raise ValueError('Prepared execution source changed')
    sys.path.insert(0,str(args.source_root))
    from experiments.learning_protocol import run_stages,wait_owned_process,write_new
    # This gate includes resident idle contexts: no exception for the notebook.
    from experiments.process_resources import NvmlMemory
    memory=NvmlMemory(device_index=0);identity=memory.identity;memory.close()
    args.output.mkdir(parents=True,exist_ok=False)
    shutil.copyfile(Path(__file__),args.output/'executed-controller.py')
    original=args.prepared.parent.parent/'executed-source.tar.gz'
    shutil.copyfile(original,args.output/'executed-source.tar.gz')
    write_new(args.output/'controller.json',dict(steps=args.steps,source_commit=revision,
        controller_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        prepared_sha256=args.prepared_sha,commands=commands,gpu_identity=identity,
        source_archive_sha256=hashlib.sha256(original.read_bytes()).hexdigest(),
        started_unix=time.time(),protocol='native Trainer and inference with recorded initialization, bounded custom refinement; resource-adapted pilot, not published full-pipeline replication'))
    def job(dataset):
        command=commands[dataset]
        with (args.output/(dataset+'-controller.log')).open('x') as log:
            process=subprocess.Popen(command,cwd=args.source_root,env=dict(os.environ),
                stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            timeout=int(command[command.index('--timeout-s')+1]) if '--timeout-s' in command else 1200
            code=wait_owned_process(process,timeout+50)
        terminal=args.output/dataset/'terminal.json'
        status=json.loads(terminal.read_text()) if terminal.exists() else None
        if code or status is None or status['status']!='complete':
            raise RuntimeError(f'{dataset} incomplete: code={code}; inspect retained terminal/logs')
        return status
    try:
        stages=run_stages([(d,lambda d=d:job(d)) for d in ('deepfluoro','femur')],args.output/'gpu-stages')
        write_new(args.output/'controller-terminal.json',dict(status='complete' if all(r['status']=='complete' for r in stages) else 'incomplete',stages=stages))
    finally:
        result=export_results(args.output)
        print('ARTIFACT_READY',result['path'],flush=True)
    if any(r['status']!='complete' for r in stages):raise SystemExit(1)


if __name__=='__main__':main()
