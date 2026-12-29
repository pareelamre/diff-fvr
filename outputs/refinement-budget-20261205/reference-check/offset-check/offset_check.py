"""Exploratory, after exp76: does the search still end 0.5 mm off on simulated pelvis X-rays when the NanoDRR offset is zero?"""
import json, sys, time
from pathlib import Path
root, data = Path('/tmp/tool'), Path('/tmp/tool-data'); sys.path[:0] = [str(root), str(root / 'src')]
import torch, pydicom
from diffdrr.data import read
from diffdrr.drr import DRR
from diffdrr.pose import RigidTransform
from experiments.prepare_coverage import fetch
from fvr import CameraView, register_two_views
import fvr.registration as registration
steps = registration.steps if hasattr(registration, 'steps') else __import__('fvr._pose_search', fromlist=['x'])
catalog = {e['path']: e for e in json.loads((root / 'outputs/coverage-20261130/acquisition-v4/catalog.json').read_text())['files']}
original, picked, ZERO = steps.calibrate_nanodrr_pair, [], [False]
def patched(ct, *a, **k):
    A, B, iso, ncc = original(ct, *a, **k); centre = ct.isocenter.to(iso); picked.append((iso - centre).tolist())
    return A, B, centre if ZERO[0] else iso, ncc
steps.calibrate_nanodrr_pair = patched
out = {}
for name, w in json.load(open('/content/tool/pairs.json')).items():
    base = f"{w['dataset']}/{w['subject']}"; folder = data / base; ct = str(folder / 'volume.nii.gz')
    for f in ['volume.nii.gz', 'fiducials.pt'] + [f'xrays/{v}.{e}' for v in w['views'] for e in ('pt', 'dcm')]: fetch(catalog[f'{base}/{f}'], data)
    p = torch.load(folder / 'fiducials.pt', weights_only=True).double().reshape(-1, 3); subject = read(ct, orientation='AP')
    def move(T, R): m = T.double() @ torch.linalg.inv(R.double()); return p @ m[:3, :3].T + m[:3, 3] - p
    views = {'simulated': [], 'acquired': []}
    for v in w['views']:
        pt = torch.load(folder / 'xrays' / f'{v}.pt', weights_only=True); i = pt['intrinsics']; pose = pt['pose'].reshape(4, 4).float(); n = int(i['height'])
        camera = dict(sdd=float(i['sdd']), x0=float(i['x0']), y0=float(i['y0']), pose=pose)
        d = torch.from_numpy(pydicom.dcmread(folder / 'xrays' / f'{v}.dcm').pixel_array.astype('float32')); off = (d.shape[0] - n) // 2
        views['acquired'].append(CameraView(image=torch.flip(-d[off:off + n, off:off + n], dims=[-1]), delx=float(i['delx']), **camera))
        delx = float(i['delx']) * n / 512
        with torch.no_grad(): image = DRR(subject, sdd=camera['sdd'], height=512, delx=delx, x0=camera['x0'], y0=camera['y0']).cuda()(RigidTransform(pose[None].cuda()))
        views['simulated'].append(CameraView(image=image.squeeze().cpu(), delx=delx, **camera)); torch.cuda.empty_cache()
    out[name] = dict(exp76_error_mm=w['exp76_error_mm'])
    for kind, (a, b) in views.items():
        for ZERO[0] in (False, True):
            r = register_two_views(ct, a, b, torch.tensor(w['initial_pose'])); m = move(r.pose, a.pose)
            out[name][f"{kind}, {'zero' if ZERO[0] else 'picked'}"] = dict(error_mm=float(m.norm(dim=1).mean()), shift=m.mean(0).tolist(), loss=r.loss)
    out[name]['picked_offset_mm'] = picked[-1]
    print(name, json.dumps(out[name]), flush=True); Path('/content/tool/result-offset.json').write_text(json.dumps(out, indent=1))
print('OFFSET_END', flush=True)
