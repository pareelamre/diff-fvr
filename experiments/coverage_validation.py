"""Execution gates and bounded input snapshots for the acquired-image extension."""
import json
import math
from pathlib import Path
import shutil
import zipfile

from experiments.coverage import digest, safe_path


def require_release(is_worker, gated, stream):
    if is_worker and (not gated or stream.read(1)!=b'1'):
        raise RuntimeError('Coverage worker requires release by its resource profiler')
    if gated and not is_worker:
        raise RuntimeError('Resource gate is only valid for a worker')


def reserve_attempt(folder, case_id, method):
    stem=folder/f'{case_id}_{method}'
    if stem.with_suffix('.json').exists() or Path(str(stem)+'.failure.json').exists():
        raise FileExistsError(stem)
    with Path(str(stem)+'.trials.jsonl').open('x'):
        pass


def check_external_freeze(cases, diagnostic, freeze, identity, input_hashes, protocols):
    external=[c for c in cases if c['split']=='untouched_external_specimen']
    if not external:
        return
    if diagnostic or freeze is None:
        raise ValueError('External specimens require full-mode qualified source/protocol freeze')
    if (identity.get('git_status') or freeze.get('git_commit')!=identity.get('git_commit')
            or freeze.get('code_sha256')!=identity.get('code_sha256')
            or freeze.get('inputs_sha256')!=input_hashes
            or freeze.get('qualification',{}).get('status')!='qualified_full_gpu_pilot'):
        raise ValueError('External freeze differs from qualified code or inputs')
    qualification=freeze['qualification']
    if qualification.get('case_id')!='femur_subject01_04-19' or not qualification.get('pilot_summary_sha256'):
        raise ValueError('External freeze lacks adapter-development pilot evidence')
    if not math.isfinite(qualification.get('canonical_min_ncc',float('nan'))) or qualification['canonical_min_ncc']<.975:
        raise ValueError('External freeze failed canonical geometry qualification')
    for case in external:
        if freeze.get('protocols',{}).get(case['id'])!=protocols[case['id']]:
            raise ValueError('External freeze protocol mismatch')


def check_decode_bounds(root, case):
    import nibabel as nib
    import pydicom
    prefix=f'{case["dataset"]}/{case["subject"]}'
    volume=nib.load(safe_path(root,f'{prefix}/volume.nii.gz'))
    if len(volume.shape)!=3 or math.prod(volume.shape)>160_000_000 or volume.get_data_dtype().itemsize>4:
        raise ValueError('CT exceeds 160 million voxel / four-byte dtype decode budget')
    fids=safe_path(root,f'{prefix}/fiducials.pt')
    if fids.stat().st_size>1_048_576:
        raise ValueError('Fiducial file exceeds 1 MiB budget')
    with zipfile.ZipFile(fids) as archive:
        entries=archive.infolist()
        if len(entries)>64 or sum(e.file_size for e in entries)>1_048_576:
            raise ValueError('Fiducial tensor archive exceeds decode budget')
    for view in case['views']:
        path=safe_path(root,f'{prefix}/xrays/{view}.dcm')
        if path.stat().st_size>32_000_000:
            raise ValueError('X-ray file exceeds 32 MB budget')
        header=pydicom.dcmread(path,stop_before_pixels=True)
        if (not 2<=int(header.Rows)<=4096 or not 2<=int(header.Columns)<=4096
                or int(header.get('NumberOfFrames',1))!=1 or int(header.SamplesPerPixel)!=1
                or int(header.BitsAllocated) not in (8,16,32)):
            raise ValueError('Unsupported or excessive X-ray decode dimensions')


def snapshot_case(case, source_root, destination_root, hashes):
    prefix=f'{case["dataset"]}/{case["subject"]}'
    required=[f'{prefix}/volume.nii.gz',f'{prefix}/fiducials.pt']
    required += [f'{prefix}/xrays/{v}.{ext}' for v in case['views'] for ext in ('pt','dcm')]
    for relative in required:
        source=safe_path(source_root,relative)
        destination=safe_path(destination_root,relative)
        destination.parent.mkdir(parents=True,exist_ok=True)
        expected=case['cameras'][Path(relative).stem]['sha256'] if relative.endswith('.pt') and '/xrays/' in relative else hashes[relative]
        with source.open('rb') as original,destination.open('xb') as target:
            shutil.copyfileobj(original,target)
        if digest(destination)!=expected:
            raise ValueError('Input changed during private snapshot copy')
        destination.chmod(0o444)
    check_decode_bounds(destination_root,case)


def read_partial_rows(path):
    rows=[]
    if path.is_file():
        for line in path.read_text().splitlines():
            try:
                row=json.loads(line)
                if not isinstance(row,dict):
                    break
                rows.append(row)
            except json.JSONDecodeError:
                break  # Only complete, already-flushed records are recovered.
    return rows
