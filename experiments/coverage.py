"""Metadata-only acquired-view coverage; no registration outcomes select cases."""
import hashlib
import itertools
import math
from pathlib import Path, PurePosixPath

import numpy as np
import torch


HF_REVISION = '7a46053ffba5cd3e10779b27cb0d010d0c06178b'
HF_REPO = 'eigenvivek/xvr-data'
# Acquisition v4 was regenerated against the pinned HF tree, including git blob
# hashes for non-LFS documentation. A different cohort needs a reviewed new pin.
EXPECTED_ACQUISITION = {
    'catalog': '834287d34c82d9bd609b0697b35d8b2a93eac0f6b191eb40e9beb8ac693d04cf',
    'roster': 'a5d217edcb8628434360636e52106e8d4138200fa4e0c4f86fa1ec92a9cac530',
    'hashes': 'bf4c6bde70bbb4d5ff45670d97ad8ae5a14e3928ccdab6ae14dd3835f8169a7a',
}
# Source: eigenvivek/xvr experiments/evaluate.py, upstream DeepFluoro issue #8.
# Apply before outcomes; retain the original J34 evidence without rewriting it.
FLAGGED = {'subject01': {'003', '050'}, 'subject04': {'002', '004'}}


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def safe_path(root, relative):
    if not isinstance(relative, str) or '\\' in relative or ':' in relative:
        raise ValueError('Unsafe relative input path')
    p = PurePosixPath(relative)
    if p.is_absolute() or '..' in p.parts or not p.parts:
        raise ValueError('Unsafe relative input path')
    root = Path(root).resolve()
    result = (root / str(p)).resolve()
    if not result.is_relative_to(root):
        raise ValueError('Input escapes dataset root')
    return result


def load_camera(path):
    path = Path(path)
    if path.stat().st_size > 65536:
        raise ValueError('Camera metadata exceeds 64 KiB budget')
    d = torch.load(path, map_location='cpu', weights_only=True)
    if not isinstance(d, dict) or not isinstance(d.get('pose'), torch.Tensor):
        raise ValueError('Camera must contain a pose tensor')
    pose = d['pose'].double().numpy()
    if pose.shape != (1, 4, 4) or not np.isfinite(pose).all():
        raise ValueError('Camera pose must be finite SE(3)')
    r = pose[0, :3, :3]
    if (not np.allclose(pose[0, 3], [0, 0, 0, 1], atol=1e-6)
            or not np.allclose(r.T@r, np.eye(3), atol=1e-4)
            or not np.isclose(np.linalg.det(r), 1, atol=1e-4)):
        raise ValueError('Camera pose must be finite SE(3)')
    intr = d.get('intrinsics')
    keys = ('sdd', 'delx', 'dely', 'x0', 'y0', 'height', 'width')
    if not isinstance(intr, dict) or any(k not in intr for k in keys):
        raise ValueError('Camera intrinsics incomplete')
    v = np.array([intr[k] for k in keys], dtype=float)
    if (not np.isfinite(v).all() or np.any(v[:3] <= 0)
            or not (2 <= v[5] <= 4096) or v[5] != v[6] or v[5] != int(v[5])
            or not np.isclose(v[1], v[2], rtol=1e-5)):
        raise ValueError('Unsupported square-pixel camera geometry')
    # Exact central ray for the DiffDRR AP reorientation used by J34.
    # Calibration maps detector center to [x0,y0,sdd]; AP maps it to [x0,-sdd,y0].
    ray = r @ np.array([v[3], -v[0], v[4]])
    return dict(axis=(ray/np.linalg.norm(ray)).tolist(), pose=pose.tolist(),
                intrinsics={k: float(intr[k]) for k in keys}, sha256=digest(path))


def select_pairs(views, excluded=(), count=3):
    if not isinstance(count, int) or not 1 <= count <= 3:
        raise ValueError('Select between one and three pairs')
    axes = {}
    for name, axis in sorted(views.items()):
        a = np.asarray(axis, dtype=float)
        if a.shape != (3,) or not np.isfinite(a).all() or np.linalg.norm(a) <= 1e-12:
            raise ValueError('Optical axes must be finite nonzero 3-vectors')
        if name not in excluded:
            axes[name] = a / np.linalg.norm(a)
    pairs = [dict(views=[a,b], angle_deg=math.degrees(math.acos(float(np.clip(axes[a]@axes[b],-1,1)))))
             for a,b in itertools.combinations(axes,2)]
    pairs = [p for p in pairs if p['angle_deg'] >= 1.]
    if len(pairs) < count:
        raise ValueError('Insufficient distinct nondegenerate view pairs')
    maximum = sorted(pairs, key=lambda p:(-round(p['angle_deg'],10),p['views']))[0]
    selected = [dict(maximum, rule='maximum_separation_anchor')]
    for fraction in (1/3, 2/3)[:count-1]:
        available = [p for p in pairs if p['views'] not in [x['views'] for x in selected]]
        chosen = min(available, key=lambda p:(round(abs(p['angle_deg']-maximum['angle_deg']*fraction),10),p['views']))
        selected.append(dict(chosen, rule=f'nearest_{fraction:.6f}_of_max_separation'))
    return selected


def random_survivors(pool, count, seed):
    if pool.ndim != 2 or pool.shape[1] != 6 or not 1 <= count <= len(pool):
        raise ValueError('Invalid candidate pool or survivor count')
    indices = np.random.default_rng(seed).choice(len(pool), size=count, replace=False).tolist()
    return pool[indices].clone(), indices


def case_seed(dataset, subject, pair):
    key = f'{dataset}/{subject}/{"+".join(pair)}'.encode()
    return 35000 + int(hashlib.sha256(key).hexdigest()[:7], 16)
