"""Which half-voxel offset does the alignment step pick for every pelvis and femur CT? One pair of X-rays per CT, a second pair where given."""
import json, sys
from pathlib import Path
root, data = Path('/tmp/tool'), Path('/tmp/tool-data'); sys.path[:0] = [str(root), str(root / 'src')]
import torch
from diffdrr.drr import DRR
from diffdrr.pose import RigidTransform, convert
from experiments.prepare_coverage import fetch
import fvr.registration as registration, fvr._pose_search as steps
catalog = {e['path']: e for e in json.loads((root / 'outputs/coverage-20261130/acquisition-v4/catalog.json').read_text())['files']}
c = torch.tensor(registration._settings('full')['canonical_poses'], device='cuda', dtype=torch.float32); c = convert(c[:, :3], c[:, 3:], parameterization='euler_angles', convention='ZYX').matrix
out = {}
for base in sorted({'/'.join(p.split('/')[:2]) for p in catalog if p.startswith(('deepfluoro/', 'femur/')) and p.endswith('/volume.nii.gz')}):
    folder = data / base; fetch(catalog[f'{base}/volume.nii.gz'], data); subject, ct = registration._load_ct(str(folder / 'volume.nii.gz')); ct = ct.to(dtype=torch.float32, device='cuda'); out[base] = []
    names = sorted(p for p in catalog if p.startswith(f'{base}/xrays/') and p.endswith('.pt'))
    for pair in ((names[0], names[-1]), (names[len(names) // 3], names[len(names) // 2])):
        cams = []
        for n in pair:
            fetch(catalog[n], data); i = torch.load(data / n, weights_only=True)['intrinsics']; delx = float(i['delx']) * int(i['height']) / 256
            cams.append((DRR(subject, sdd=float(i['sdd']), height=256, delx=delx, x0=float(i['x0']), y0=float(i['y0'])).cuda(), dict(sdd=float(i['sdd']), delx=delx, x0=float(i['x0']), y0=float(i['y0']), H=256)))
        A, B, iso, ncc = steps.calibrate_nanodrr_pair(ct, cams[0][0], RigidTransform(c[:1]), cams[0][1], cams[1][0], RigidTransform(c[1:]), cams[1][1], min_ncc=.9)
        out[base].append(dict(pair=[Path(n).stem for n in pair], offset_mm=(iso - ct.isocenter.to(iso)).tolist(), ncc=float(ncc))); del cams, A, B; torch.cuda.empty_cache()
    print(base, out[base], flush=True); Path('/content/tool/result-picks.json').write_text(json.dumps(out, indent=1))
print('PICKS_END', flush=True)
