"""Acquire pinned public metadata and build an outcome-independent view roster."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import tempfile

from huggingface_hub import HfApi, hf_hub_download

from experiments.coverage import HF_REPO, HF_REVISION, FLAGGED, digest, load_camera, select_pairs, case_seed, safe_path

FILE_RULE = re.compile(r'(deepfluoro|femur|ljubljana)/(LICENSE|README\.md|subject\d{2}/(volume\.nii\.gz|fiducials\.pt|warp\.txt|xrays/[a-zA-Z0-9_]{1,32}\.(pt|dcm)))\Z')


def catalog(datasets):
    api = HfApi(token=False)
    files = []
    for dataset in datasets:
        for f in api.list_repo_tree(HF_REPO, dataset, recursive=True, repo_type='dataset', revision=HF_REVISION):
            if not hasattr(f, 'size') or not FILE_RULE.fullmatch(f.path):
                continue
            limit=65536 if '/xrays/' in f.path and f.path.endswith('.pt') else (1_048_576 if f.path.endswith('fiducials.pt') else 300_000_000)
            if not 0 < f.size <= limit:
                raise ValueError('Dataset file exceeds fixed acquisition budget')
            lfs = getattr(f, 'lfs', None)
            files.append(dict(path=f.path, size=f.size, sha256=lfs.sha256 if lfs else None,blob_id=f.blob_id))
            if len(files)>2000 or sum(e['size'] for e in files)>5_000_000_000:
                raise ValueError('Aggregate catalog exceeds fixed 2000-file / 5 GB budget')
    return dict(repo=HF_REPO, revision=HF_REVISION, files=sorted(files,key=lambda x:x['path']))


def verify_entry(entry, path):
    if path.stat().st_size!=entry['size']:
        raise ValueError(f'File size differs from pinned source: {entry["path"]}')
    if entry['sha256']:
        valid=digest(path)==entry['sha256']
    else:
        content=path.read_bytes()
        valid=hashlib.sha1(f'blob {len(content)}\0'.encode()+content).hexdigest()==entry.get('blob_id')
    if not valid:
        raise ValueError(f'Content differs from pinned source: {entry["path"]}')


def fetch(entry, root, reuse=None):
    dest = safe_path(root, entry['path'])
    if dest.is_file():
        verify_entry(entry,dest)
        return
    source=None
    if reuse is not None and entry['path'].startswith('deepfluoro/'):
        old = safe_path(reuse, entry['path'].removeprefix('deepfluoro/'))
        if old.is_file() and old.stat().st_size==entry['size'] and entry['sha256'] and digest(old)==entry['sha256']:
            source=old
    if source is None:
        source=Path(hf_hub_download(HF_REPO, entry['path'], repo_type='dataset', revision=HF_REVISION,token=False))
    verify_entry(entry,source)
    dest.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=dest.parent,prefix='.coverage-',delete=False) as stream:
        temporary=Path(stream.name)
        with source.open('rb') as original:
            shutil.copyfileobj(original,stream)
    try:
        verify_entry(entry,temporary)
        try:
            os.link(temporary,dest)  # Atomic no-replace publication; identical concurrent acquisitions may share it.
        except FileExistsError:
            verify_entry(entry,dest)
    finally:
        temporary.unlink()


def write_new(path, obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x',encoding='utf-8') as f:
        json.dump(obj,f,indent=2,allow_nan=False)


def camera_inventory(dataset, subject, folder, verified_names=None):
    if verified_names is None:
        if dataset!='ljubljana':
            raise ValueError('Bone inventory requires verified catalog membership')
        verified_names=[f.name for f in (folder/'xrays').glob('*.pt')]
    files=[safe_path(folder,f'xrays/{name}') for name in sorted(verified_names)]
    excluded=FLAGGED.get(subject,set()) if dataset=='deepfluoro' else set()
    if not excluded.issubset({f.stem for f in files}):
        raise ValueError('Flagged view absent from verified catalog')
    # DSA has rectangular detectors and a different intensity model. Inventory
    # those public files without asserting compatibility with the bone adapter.
    cameras={} if dataset=='ljubljana' else {f.stem:load_camera(f) for f in files}
    return cameras,dict(dataset=dataset,subject=subject,n_views=len(files),
        excluded_views=sorted(excluded),metadata_sha256={f.stem:digest(f) for f in files},
        qualification='inventory_only_separate_DSA_adapter_required' if dataset=='ljubljana' else 'camera_metadata_validated')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--reuse-deepfluoro',type=Path)
    p.add_argument('--download-selected',action='store_true')
    args=p.parse_args()
    cat=catalog(['deepfluoro','femur','ljubljana'])
    write_new(args.output/'catalog.json',cat)
    metadata=[f for f in cat['files'] if '/xrays/' in f['path'] and f['path'].endswith('.pt')]
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda e:fetch(e,args.data_root,args.reuse_deepfluoro),metadata))
    cases=[]
    inventory=[]
    for dataset,nsubjects in [('deepfluoro',6),('femur',5),('ljubljana',10)]:
        for i in range(1,nsubjects+1):
            subject=f'subject{i:02d}'
            folder=safe_path(args.data_root,f'{dataset}/{subject}')
            prefix=f'{dataset}/{subject}/xrays/'
            names=[e['path'].removeprefix(prefix) for e in metadata if e['path'].startswith(prefix)]
            cameras,record=camera_inventory(dataset,subject,folder,verified_names=names)
            excluded=FLAGGED.get(subject,set()) if dataset=='deepfluoro' else set()
            inventory.append(record)
            # Ljubljana is inventoried only: its DSA modality needs a separate adapter.
            if dataset=='ljubljana':
                continue
            for j,pair in enumerate(select_pairs({k:v['axis'] for k,v in cameras.items()},excluded=excluded,count=3 if dataset=='deepfluoro' else 1)):
                key=f'{dataset}_{subject}_{"-".join(pair["views"])}'
                cases.append(dict(id=key,dataset=dataset,subject=subject,**pair,
                                  split='development_view_expansion' if dataset=='deepfluoro' else ('adapter_development' if i==1 else 'untouched_external_specimen'),
                                  seed=case_seed(dataset,subject,pair['views']),
                                  cameras={v:cameras[v] for v in pair['views']}))
    roster=dict(schema='DFVR-COVERAGE-1',repo=HF_REPO,revision=HF_REVISION,
                selection='maximum angular separation plus nearest one-third/two-thirds maximum; metadata only',
                flagged_source='https://github.com/eigenvivek/xvr/blob/e5d135ca1aa3deb8eb4989dbbbd12d8277128b6c/experiments/evaluate.py',
                cases=cases,inventory=inventory,
                limitations=['DeepFluoro remains development anatomy','Femur subject01 reserved for adapter qualification',
                             'Femur subjects02-05 remain untouched until geometry and protocol freeze',
                             'Ljubljana inventory only; DSA is not assumed compatible with bone intensity model'])
    write_new(args.output/'roster.json',roster)
    if args.download_selected:
        required=set()
        for c in cases:
            prefix=f'{c["dataset"]}/{c["subject"]}'
            required.update([f'{prefix}/volume.nii.gz',f'{prefix}/fiducials.pt'])
            required.update(f'{prefix}/xrays/{v}.dcm' for v in c['views'])
        required.update(f'{d}/LICENSE' for d in ['deepfluoro','femur','ljubljana'])
        selected=[f for f in cat['files'] if f['path'] in required]
        absent=required-{f['path'] for f in selected}
        if absent:
            raise ValueError(f'Missing selected source files: {sorted(absent)}')
        print(f'Downloading/verifying {len(selected)} files, {sum(f["size"] for f in selected)/1e6:.1f} MB',flush=True)
        with ThreadPoolExecutor(max_workers=3) as pool:
            list(pool.map(lambda e:fetch(e,args.data_root,args.reuse_deepfluoro),selected))
        write_new(args.output/'selected-file-hashes.json',{f['path']:digest(safe_path(args.data_root,f['path'])) for f in selected})
    print(json.dumps(dict(cases=len(cases),inventory=inventory),indent=2),flush=True)


if __name__=='__main__':
    main()
