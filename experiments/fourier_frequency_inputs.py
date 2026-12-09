"""Receipts for already verified public inputs; no new parsing or data policy."""
import hashlib,json
from pathlib import Path
from experiments.learning_protocol import verify_development_inputs,subject_identity,CATALOG_LF_SHA256


def input_receipt(root,dataset,subject='subject01'):
    views=subject_identity(dataset,subject)['views']
    root=Path(root);verify_development_inputs(root,dataset,subject,views)
    prefix=f'{dataset}/{subject}/';names=['volume.nii.gz','fiducials.pt']+[f'xrays/{v}.{ext}' for v in views for ext in ('pt','dcm')]
    catalog=Path(__file__).resolve().parents[1]/'outputs/coverage-20261130/acquisition-v4/catalog.json'
    expected={r['path']:r['sha256'] for r in json.loads(catalog.read_bytes())['files']}
    files={prefix+n:hashlib.sha256((root/(prefix+n)).read_bytes()).hexdigest() for n in names}
    if any(v!=expected[n] for n,v in files.items()):raise ValueError('Verified input bytes changed')
    return dict(dataset=dataset,subject=subject,catalog_sha256=CATALOG_LF_SHA256,files=files)


def upstream_receipt(value):return {k:value[k] for k in ('commit','source_sha256')}
