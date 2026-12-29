"""Final version of the tool on the VM. Limits fixed before the run:
1. four real pairs: within 0.2 mm of the archived pose moved by the half-voxel offset that the experiments' alignment had added
   (pelvis02: 0,-.5,-.5; pelvis05: 0,-.5,0; femurs: none), and the same candidate counts;
2. simulated X-rays of five pelves: within 0.2 mm of the true pose.
3. XVR's own trainer: update times at batch 16 (the experiments' recipe) and at XVR's default batch, with both renderers (no limit)."""
import gc, json, os, sys, time, traceback
from pathlib import Path
root, data = Path('/tmp/tool2'), Path('/tmp/tool-data')
sys.path[:0] = [str(root), str(root / 'src'), str(root / 'examples'), '/tmp/xvr-pinned/src']
os.environ['WANDB_MODE'] = 'disabled'
import torch, pydicom
from diffdrr.data import read
from diffdrr.drr import DRR
from diffdrr.pose import RigidTransform
from fvr import CameraView, register_two_views, use_fourier_images
import fvr
out = dict(package=fvr.__file__, real={}, simulated={}, training={})
def save(): Path('/content/tool/result-final.json').write_text(json.dumps(out, indent=1))
def gap(T, R, p): m = T.double() @ torch.linalg.inv(R.double()); return float((p @ m[:3, :3].T + m[:3, 3] - p).norm(dim=1).mean())
def case(w, linear, simulate):
    folder = data / w['dataset'] / w['subject']; ct = str(folder / 'volume.nii.gz'); subject = read(ct, orientation='AP') if simulate else None; views = []
    for v in w['views']:
        pt = torch.load(folder / 'xrays' / f'{v}.pt', weights_only=True); i = pt['intrinsics']; n = int(i['height']); pose = pt['pose'].reshape(4, 4).float()
        camera = dict(sdd=float(i['sdd']), x0=float(i['x0']), y0=float(i['y0']), pose=pose)
        if simulate:
            delx = float(i['delx']) * n / 512
            with torch.no_grad(): image = DRR(subject, sdd=camera['sdd'], height=512, delx=delx, x0=camera['x0'], y0=camera['y0']).cuda()(RigidTransform(pose[None].cuda())).squeeze().cpu()
        else:
            d = torch.from_numpy(pydicom.dcmread(folder / 'xrays' / f'{v}.dcm').pixel_array.astype('float32')); off = (d.shape[0] - n) // 2; crop = d[off:off + n, off:off + n]; image, delx = torch.flip(crop if linear else -crop, dims=[-1]), float(i['delx'])
        views.append(CameraView(image=image, delx=delx, **camera)); torch.cuda.empty_cache()
    return register_two_views(ct, *views, w['initial_pose']), views[0].pose, torch.load(folder / 'fiducials.pt', weights_only=True).double().reshape(-1, 3)
OFFSET = {'deepfluoro_subject02_015-098': (0, -.5, -.5), 'deepfluoro_subject05_015-040': (0, -.5, 0)}
try:
    for name, w in json.load(open('/content/tool/expected.json')).items():
        r, true, p = case(w, name.startswith('femur_subject04'), False); moved = torch.eye(4, dtype=torch.float64); moved[:3, 3] = torch.tensor(OFFSET.get(name, (0, 0, 0)))
        out['real'][name] = dict(to_expected_mm=gap(r.pose, moved @ torch.tensor(w['final_pose']).double(), p), error_mm=gap(r.pose, true, p), archived_error_mm=w['final_mtre_mm'], loss=r.loss, ncc=r.calibration_ncc, same_counts=r.candidates == w['counts']); print(name, out['real'][name], flush=True); save()
    for name, w in json.load(open('/content/tool/pairs.json')).items():
        r, true, p = case(w, False, True); out['simulated'][name] = dict(error_mm=gap(r.pose, true, p), loss=r.loss, ncc=r.calibration_ncc); print(name, out['simulated'][name], flush=True); save()
    out['passed'] = all(x['to_expected_mm'] <= .2 and x['same_counts'] for x in out['real'].values()) and all(x['error_mm'] <= .2 for x in out['simulated'].values()); save()
except Exception: out['registration_error'] = traceback.format_exc()[-1500:]; save()
import train_xvr_faster as example
from xvr.model.trainer import Trainer
for label, change in (('batch 16', {}), ('batch 116', dict(batch_size=116))):
    for kind, updates in (('fourier', 80), ('native', 40)):
        try:
            gc.collect(); torch.cuda.empty_cache(); torch.manual_seed(0); folder = Path(f'/tmp/tool-final-{label[6:]}-{kind}'); folder.mkdir()
            t = Trainer(volpath=str(data / 'deepfluoro/subject02/volume.nii.gz'), maskpath=None, outpath=str(folder), orientation='AP', **example.PELVIS, **{**example.RECIPE, **change})
            if kind == 'fourier': use_fourier_images(t, str(data / 'deepfluoro/subject02/volume.nii.gz'))
            times, losses = [], []; torch.cuda.reset_peak_memory_stats()
            for itr in range(updates):
                torch.cuda.synchronize(); s = time.perf_counter(); log = t.step(itr, None)[0]; torch.cuda.synchronize(); times.append(time.perf_counter() - s); losses.append(float(log['loss']))
            out['training'][f'{label}, {kind}'] = dict(update_s=sorted(times[10:])[len(times[10:]) // 2], first=sum(losses[:10]) / 10, last=sum(losses[-10:]) / 10, peak_gb=torch.cuda.max_memory_allocated() / 1e9)
        except Exception as e: out['training'][f'{label}, {kind}'] = dict(error=str(e)[:300])
        print(label, kind, out['training'][f'{label}, {kind}'], flush=True); save(); t = None
print('FINAL_END', flush=True)
