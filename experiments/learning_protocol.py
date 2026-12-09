"""Small execution contracts shared by the qualified development pilot."""
import hashlib
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys
import io
import tarfile
import tempfile

XVR_REVISION='e5d135ca1aa3deb8eb4989dbbbd12d8277128b6c'
DEVELOPMENT_VIEWS={'deepfluoro':['000','001','002','004'],'femur':['04','08','09','11']}
CATALOG_LF_SHA256='02a489cc8a41c7e59c53b1e9f536be67a2d8c3cb50d34011b8a70bece30a3257'
MASK_SHA256={'deepfluoro':'82d6ee1985ae801db7982ea10e9cd2b62c5a806d44b975534a49c1cd8be7dd11',
    'femur':'62d06562fc9a30873d6c34de770996185f9a01a9dd18ed1e28e9089d6c6a310e'}
_UPSTREAM_EXPORTS={}
FOUNDATION_REVISION='daebc0c667a07ff29f2046c5e0fe7cd8d3057f8e'
FOUNDATION_SHA256='82a9fd05a61f22da949885e890bce9333e4d5abc091ec011ddfc4b3454d5ffba'
WARP_SHA256={'deepfluoro':'b86dd634578c18febd29926660a7bdc3a2d9a090403d08c344bb344043de81d6',
    'femur':'a36f39725300021d83dba4c41f322eaadab44cd6332f559cc10240f41a12e037'}


EXP64_ROSTER='docs/plans/2026-12-07-exp64-roster.json'


def subject_identity(dataset,subject):
    """Pinned warp, mask and acquired views: subject01's development pins, otherwise the frozen exp64 roster."""
    if subject=='subject01':
        return dict(warp_sha256=WARP_SHA256.get(dataset),warp_size=360,mask_sha256=MASK_SHA256.get(dataset),views=DEVELOPMENT_VIEWS.get(dataset))
    patients=json.loads((Path(__file__).resolve().parents[1]/EXP64_ROSTER).read_text(encoding='utf-8'))['patients']
    entry=patients.get(f'{dataset}/{subject}')
    if entry is None:raise ValueError(f'{dataset}/{subject} is not in the frozen exp64 roster')
    return dict(warp_sha256=entry['warp_sha256'],warp_size=entry['warp_size'],mask_sha256=entry['mask']['sha256'],views=list(entry['views']))


def verify_warp(path,dataset,subject='subject01'):
    path=Path(path);pinned=subject_identity(dataset,subject)
    if path.stat().st_size!=pinned['warp_size'] or hashlib.sha256(path.read_bytes()).hexdigest()!=pinned['warp_sha256']:
        raise ValueError(f'Development warp identity differs from pinned {subject}')


def safe_foundation_checkpoint(path,destination):
    """Only a pinned tensor-only payload reaches native unrestricted loading."""
    path=Path(path)
    if path.stat().st_size!=85184395 or hashlib.sha256(path.read_bytes()).hexdigest()!=FOUNDATION_SHA256:
        raise ValueError('Public foundation identity differs from pinned checkpoint')
    import torch
    payload=torch.load(path,map_location='cpu',weights_only=True)
    expected=dict(model_name='resnet34',parameterization='quaternion_adjugate',convention='ZXY',
        norm_layer='groupnorm',height=128,unit_conversion_factor=1000.)
    if any(payload['config'].get(k)!=v for k,v in expected.items()):raise ValueError('Unsupported foundation architecture')
    state=payload['model_state_dict']
    if not isinstance(state,dict) or not all(isinstance(k,str) and isinstance(v,torch.Tensor) for k,v in state.items()):
        raise ValueError('Foundation payload must contain tensors only')
    # Native _load_checkpoint uses weights_only=False; never pass external pickle
    # bytes to it. Re-serialize only the already safely decoded tensor dictionary.
    with Path(destination).open('xb') as stream:torch.save(dict(model_state_dict=dict(state)),stream)
    return expected


def make_training_drr(subject, profile):
    from diffdrr.drr import DRR
    return DRR(subject,sdd=float(profile['sdd']),height=int(profile['height']),
        delx=float(profile['delx']),reverse_x_axis=False,renderer='trilinear',voxel_shift=0.)


def native_image_loss(metric,transforms,pred,target):
    """Use the pinned Trainer's full image normalization for qualification."""
    return 1-metric(transforms(target),transforms(pred)).mean()


def require_views(folder, views):
    if not views or len(set(views))!=len(views) or any(not v.isdecimal() for v in views):
        raise ValueError('Expected unique explicit numeric development views')
    paths=[Path(folder)/f'{v}.{ext}' for v in views for ext in ('pt','dcm')]
    for path in paths:
        if not path.is_file():raise FileNotFoundError(path)
    return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def verify_development_inputs(root,dataset,subject,views,catalog=None):
    from experiments.coverage import safe_path
    from experiments.prepare_coverage import verify_entry
    from experiments.coverage_validation import check_decode_bounds
    catalog=Path(catalog) if catalog else Path(__file__).resolve().parents[1]/'outputs/coverage-20261130/acquisition-v4/catalog.json'
    if hashlib.sha256(catalog.read_bytes().replace(b'\r\n',b'\n')).hexdigest()!=CATALOG_LF_SHA256:
        raise ValueError('Inputs require the independently pinned catalog')
    prefix=f'{dataset}/{subject}/'
    needed={prefix+n for n in ('volume.nii.gz','fiducials.pt')}
    needed.update(prefix+f'xrays/{v}.{ext}' for v in views for ext in ('pt','dcm'))
    entries={e['path']:e for e in json.loads(catalog.read_text())['files']}
    if not needed<=entries.keys():raise ValueError('Requested input is absent from pinned catalog')
    for relative in needed:verify_entry(entries[relative],safe_path(root,relative))
    check_decode_bounds(root,dict(dataset=dataset,subject=subject,views=views))


def qualifies(rows):
    if not rows or any(not r.get('finite') for r in rows):return False
    rotations=[r['rotation_cosine'] for r in rows]
    translations=[r['translation_cosine'] for r in rows]
    if not all(math.isfinite(x) for x in rotations+translations):return False
    positive=sum(a>0 and b>0 for a,b in zip(rotations,translations))/len(rows)
    return positive>=.8 and statistics.median(rotations)>=.8 and statistics.median(translations)>=.5


def verify_mask(mask,dataset,volume,subject='subject01'):
    if Path(mask).stat().st_size>8*1024*1024:raise ValueError('Development mask exceeds compressed size limit')
    if hashlib.sha256(Path(mask).read_bytes()).hexdigest()!=subject_identity(dataset,subject)['mask_sha256']:
        raise ValueError(f'Development mask identity differs from pinned {subject}')
    import nibabel as nib
    import numpy as np
    image=nib.load(volume);labels=nib.load(mask)
    if image.shape!=labels.shape or not np.allclose(image.affine,labels.affine,atol=1e-5):
        raise ValueError('Development mask geometry differs from verified CT')


def json_safe(value):
    if isinstance(value,float) and not math.isfinite(value):return None
    if isinstance(value,dict):return {k:json_safe(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [json_safe(v) for v in value]
    return value


def pipeline_status(training,refinements,expected):
    valid=bool(training) and all(t['status']=='complete' for t in training)
    valid=valid and expected>0 and len(refinements)==expected and all(r['status']=='ok' for r in refinements)
    return 'complete' if valid else 'incomplete'


def extract_source(source,root):
    """Extract a bounded source-only archive without links or path escapes."""
    root=Path(root).resolve()
    with tarfile.open(source) as archive:
        members=archive.getmembers()
        if sum(m.size for m in members)>32*1024*1024:raise ValueError('Source archive exceeds size limit')
        for member in members:
            if not (member.isfile() or member.isdir()) or not (root/member.name).resolve().is_relative_to(root):
                raise ValueError('Source archive has unsafe member')
        archive.extractall(root,filter='data')


def wait_owned_process(process,timeout):
    """Reap tracked descendants even when workers start their own sessions."""
    import psutil
    import time
    parent=psutil.Process(process.pid);owned={};deadline=time.monotonic()+timeout
    try:
        while True:
            try:
                for child in parent.children(recursive=True):owned[(child.pid,child.create_time())]=child
            except psutil.NoSuchProcess:pass
            code=process.poll()
            if code is not None:return code
            if time.monotonic()>deadline:raise subprocess.TimeoutExpired(process.args,timeout)
            time.sleep(.2)
    finally:
        # Ownership includes creation time, so recycled PIDs never get killed.
        for (pid,created),child in reversed(list(owned.items())):
            try:
                if child.is_running() and child.create_time()==created:child.kill()
            except psutil.NoSuchProcess:pass
        if process.poll() is None:process.kill()
        process.wait(timeout=10)
        _,alive=psutil.wait_procs(list(owned.values()),timeout=10)
        if any(c.is_running() and c.status()!=psutil.STATUS_ZOMBIE for c in alive):
            raise RuntimeError('Owned descendants remain alive; runtime must be released')


class NativeRenderAdapter:
    """Keep native no-grad targets and replace only the gradient image branch."""
    def __init__(self,original,replacement,contrast,*,retain_samples=False,reference=None):
        self.original=original;self.replacement=replacement;self.contrast=contrast
        self.stream=[];self.world2grid=None
        self.samples=[];self.retain_samples=retain_samples;self.reference=reference
        self.max_target_roundoff=0.

    def __call__(self,tmp,seg,world2grid,pose):
        import torch
        matrix=world2grid.matrix.detach()
        if self.world2grid is None:self.world2grid=matrix.clone()
        elif not torch.equal(self.world2grid,matrix):raise ValueError('Native world2grid changed during fixed-CT training')
        if not torch.is_grad_enabled():
            result=self.original(tmp,seg,world2grid,pose)
            if self.reference is not None:
                if len(self.stream)>=len(self.reference):raise ValueError('Paired target reference is incomplete')
                reference=self.reference[len(self.stream)]
                saved=tuple(value.to(actual) for value,actual in zip(reference,result))
                if result[0].shape!=saved[0].shape or not torch.allclose(result[0],saved[0],rtol=1e-5,atol=1e-6):
                    raise ValueError('Native target regeneration differs beyond float roundoff')
                if not torch.equal(result[1],saved[1]) or not torch.equal(result[2],saved[2]):
                    raise ValueError('Native target mask or retention differs')
                self.max_target_roundoff=max(self.max_target_roundoff,float((result[0]-saved[0]).abs().max()))
                result=saved  # Both arms consume exactly the same target bytes.
            if self.retain_samples:self.samples.append(tuple(value.detach().cpu().clone() for value in result))
            payload=pose.matrix.detach().cpu().numpy().tobytes()+repr(self.contrast()).encode()
            payload+=result[0].detach().cpu().numpy().tobytes()+result[2].detach().cpu().numpy().tobytes()
            self.stream.append(hashlib.sha256(payload).hexdigest())
            return result
        if self.replacement is None:return self.original(tmp,seg,world2grid,pose)
        if seg is not None:raise ValueError('Fourier image replacement cannot silently discard mask channels')
        image=self.replacement(pose.matrix,self.contrast());mask=image>0
        return image,mask,mask.float().flatten(1).mean(1)>.1


def write_new(path, data):
    encoded=json.dumps(data,indent=2,allow_nan=False)
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x',encoding='utf-8') as stream:stream.write(encoded)


def run_stages(stages, output):
    output=Path(output);output.mkdir(parents=True,exist_ok=True);rows=[]
    with (output/'stages.jsonl').open('x',encoding='utf-8') as stream:
        for name,run in stages:
            try:
                row=dict(stage=name,status='complete',result=run())
                json.dumps(row,allow_nan=False)
            except Exception as exc:  # aqg: top-level boundary - retain independent stage failures
                row=dict(stage=name,status='failed',error=f'{type(exc).__name__}: {exc}')
            rows.append(row);stream.write(json.dumps(row,allow_nan=False)+'\n');stream.flush()
    return rows


def use_upstream(root):
    root=Path(root).resolve()
    commit=subprocess.check_output(['git','-C',str(root),'rev-parse','HEAD'],text=True).strip()
    dirty=subprocess.check_output(['git','-C',str(root),'status','--porcelain','--','src'],text=True)
    if commit!=XVR_REVISION or dirty:raise ValueError('Native XVR source must match clean pinned revision')
    key=(str(root),commit)
    if key not in _UPSTREAM_EXPORTS:
        export=Path(tempfile.mkdtemp(prefix='dfvr-native-'))
        raw=subprocess.check_output(['git','-C',str(root),'archive','--format=tar',XVR_REVISION,'src/xvr'])
        hashes={}
        with tarfile.open(fileobj=io.BytesIO(raw)) as archive:
            for member in archive.getmembers():
                destination=(export/member.name).resolve()
                if not destination.is_relative_to(export) or not (member.isfile() or member.isdir()):
                    raise ValueError('Unsafe pinned-source archive member')
                if member.isdir():destination.mkdir(parents=True,exist_ok=True);continue
                data=archive.extractfile(member).read();destination.parent.mkdir(parents=True,exist_ok=True)
                destination.write_bytes(data);destination.chmod(0o444)
                hashes[member.name]=hashlib.sha256(data).hexdigest()
        _UPSTREAM_EXPORTS[key]=dict(commit=commit,source_sha256=hashes,export_root=str(export))
    identity=_UPSTREAM_EXPORTS[key]
    verify_upstream_modules(identity)
    source=str(Path(identity['export_root'])/'src')
    if source not in sys.path:sys.path.insert(0,source)
    return identity


def verify_upstream_modules(identity):
    export=Path(identity['export_root'])
    for name,module in list(sys.modules.items()):
        if name=='xvr' or name.startswith('xvr.'):
            path=Path(getattr(module,'__file__','')).resolve()
            if not path.is_relative_to(export):raise ValueError('Imported XVR module is outside pinned export')
            expected=identity['source_sha256'].get(path.relative_to(export).as_posix())
            if expected!=hashlib.sha256(path.read_bytes()).hexdigest():raise ValueError('Imported native XVR source changed')
