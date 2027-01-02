"""The package's two-view search with PoU-FVR or NanoDRR as its renderer, and the reading of one pair of X-rays. Used by the two speed checks, exp78_speed_check.py and exp82_diffdrr_speed.py.

The runs of 31 December 2026 and 2 January 2027 used a larger file that also holds a study that is not published yet. The functions here are copied from it without a change, except that
``Xray``, ``Patient`` and ``load_pair`` leave out what only that study needs.
"""
import importlib.util
import math
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
ARMS = ('fourier', 'nanodrr')
SOLVED_MM = 2.


def stopwatch(seconds, device):
    """``lap(name)`` writes the seconds since the last call into ``seconds``."""
    begun = [time.perf_counter()]

    def lap(name):
        if device.type == 'cuda':
            torch.cuda.synchronize()
        now = time.perf_counter()
        seconds[name], begun[0] = now - begun[0], now
    return lap


class Xray:
    """One X-ray for the search: ``image`` (N, N) with larger values where more is absorbed, and its camera."""

    def __init__(self, image, sdd, delx, x0=0., y0=0.):
        self.raw, self.sdd, self.delx, self.x0, self.y0 = torch.as_tensor(image, dtype=torch.float32), sdd, delx, x0, y0


def reduced(ct, k):
    """A NanoDRR subject with k x k x k voxels averaged, at the same place."""
    from nanodrr.data import Subject
    v = ct.image
    v = F.avg_pool3d(F.pad(v, [x for n in reversed(v.shape[-3:]) for x in (0, (-n) % k)]), k)
    scale = torch.diag(torch.tensor([k, k, k, 1.], device=v.device))
    scale[:3, 3] = (k - 1) / 2
    to_world = ct.voxel_to_world @ scale
    return Subject(v, torch.zeros_like(v), to_world, torch.linalg.inv(to_world.double()).float(), Subject._make_voxel_to_grid(v.shape).to(v.device), ct.isocenter,
                   max_label=0, convert_to_mu=False)


class ShortSearch:
    """``register_two_views(..., search='short')`` for several starts of one pair, with either renderer in the search and the screening.
    ``size='full'`` is the package's full search, for the speed check."""

    def __init__(self, arm, subject, ct, first, second, X, device, height=256, size='short'):
        from diffdrr import pose as pose_module
        from diffdrr.drr import DRR
        from fvr import _pose_search as steps, registration as reg
        from fvr.cone_beam_fvr import PerspectiveSlabFVR
        S = self.S = reg._settings(size)
        self.X, self.device = torch.as_tensor(X, dtype=torch.float32, device=device), device
        canonical = torch.tensor(S['canonical_poses'], device=device)
        canonical = pose_module.convert(canonical[:, :3], canonical[:, 3:], parameterization='euler_angles', convention='ZYX').matrix
        canonical = [pose_module.RigidTransform(canonical[i:i + 1]) for i in (0, 1)]
        pou = lattice = None
        if arm == 'fourier':
            pou = PerspectiveSlabFVR.from_diffdrr_subject(subject, grid_blocks=S['screen_grid'], block_res=S['block_res'], pad_mult=S['padding'], use_triton=True).to(device)
            if device.type == 'cuda':
                pou.to_precision(torch.bfloat16)
        fast, self.images, self.render = reduced(ct, 2) if arm == 'nanodrr' else None, {}, {}

        def fourier(lattice):
            return lambda P: pou._forward_from_lattice(P, lattice)

        def nano(renderer, volume, iso, samples):
            return lambda P: renderer(volume, steps.pose_to_nano_rt(P, iso), n_samples=samples, backend='auto')
        for pixels in (height, height // S['sds']['height_div']):
            images, detectors, cameras = [], [], []
            for x in (first, second):
                image, delx = reg._resize(x.raw, x.delx, pixels)
                images.append(image.to(device))
                detectors.append(DRR(subject, sdd=x.sdd, height=pixels, delx=delx, x0=x.x0, y0=x.y0).to(device))
                cameras.append(dict(sdd=x.sdd, delx=delx, x0=x.x0, y0=x.y0, H=pixels))
            self.images[pixels] = images
            if pixels == height or arm == 'nanodrr':
                *nanos, iso, ncc = steps.calibrate_nanodrr_pair(ct, detectors[0], canonical[0], cameras[0], detectors[1], canonical[1], cameras[1], min_ncc=S['calibration_min_ncc'])
            if pixels == height:
                self.render['refine'] = [nano(r, ct, iso, S['nano_samples']) for r in nanos]
            if arm == 'fourier':
                lattice = [pou.cache_diffdrr_geometry(d, pixels) for d in detectors]
                self.render[pixels] = [fourier(x) for x in lattice]
            else:
                self.render[pixels] = [nano(r, fast, iso, 64) for r in nanos]

    @torch.enable_grad()
    def __call__(self, start):
        from fvr import _pose_search as steps
        S, start = self.S, torch.as_tensor(start, dtype=torch.float32, device=self.device)[None]
        sds, (large, small) = S['sds'], self.images
        xA, xB, xA_s, xB_s = *self.images[large], *self.images[small]
        self.seconds = {}
        lap = stopwatch(self.seconds, self.device)

        def pair(which):
            return lambda dT: tuple(f(dT @ p) for f, p in zip(self.render[which], (start, start @ self.X)))
        pool = steps.spectral_pool(
            lambda theta: pair(small)(steps.se3_exp(theta)), (xA_s, xB_s), lambda ims: steps.biplanar_edge_loss(ims[0], ims[1], xA_s, xB_s),
            steps.rotation_grid(sds['rotation_deg'], sds['step_deg'], device=self.device), (0.,), peaks=sds['peaks'], keep=sds['keep'], chunk=sds['chunk'],
            delta_mm=sds['delta_mm'], rot_tol=math.radians(sds['rot_tol_deg']), trans_tol_mm=sds['trans_tol_mm'], translation_iters=sds['translation_iters'])
        lap('grid')
        screened, _ = steps.screen_chunked(
            lambda chunk, k: steps.optimize_topk(pair(large), chunk, xA, xB, S['screen_steps'], top_k=k, lr_rot=S['lr_rotation'], lr_trans=S['lr_translation']),
            pool.theta[:S['candidates']], top_k=S['screen_pool'], chunk=S['screen_chunk'])
        lap('screening')
        theta, losses = steps.budgeted_polish(pair('refine'), screened[:S['schedule'][0][0]], xA, xB, S['schedule'], lr_rot=S['polish_lr_rotation'], lr_trans=S['polish_lr_translation'])
        lap('refinement')
        return (steps.se3_exp(theta[:1]) @ start)[0].detach(), float(losses[0])


def mtre(P, reference, landmarks):
    M = np.asarray(P, float) @ np.linalg.inv(reference)
    return float(np.linalg.norm(landmarks @ M[:3, :3].T + M[:3, 3] - landmarks, axis=1).mean())


class Patient:
    """The CT with everything that is computed once per CT."""

    def __init__(self, path, device):
        from fvr import registration as reg
        self.device = device
        self.subject, ct = reg._load_ct(path)
        reg._check_ct(self.subject)
        self.ct = ct.to(dtype=torch.float32, device=device)


def shared():
    """The reading of cameras and X-rays from the shared test set."""
    path = next(p for p in (ROOT / 'benchmarks/fixed-starts/fixed_starts.py', Path(__file__).with_name('fixed_starts.py')) if p.is_file())
    spec = importlib.util.spec_from_file_location('fixed_starts', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_pair(data, case):
    import pydicom
    fs, folder, xrays, reference = shared(), data / case['dataset'] / case['subject'], [], []
    linear = f"{case['dataset']}/{case['subject']}" in fs.read_json(Path(fs.__file__).with_name('starts.json'))['stored_as_line_integrals']
    for v in case['views']:
        camera = torch.load(folder / 'xrays' / f'{v}.pt', weights_only=True, map_location='cpu')
        c = {k: float(camera['intrinsics'][k]) for k in ('height', 'sdd', 'delx', 'x0', 'y0')}
        image = fs.attenuation(pydicom.dcmread(folder / 'xrays' / f'{v}.dcm').pixel_array, dict(size=int(c['height']), stored_as='line integrals' if linear else 'intensity'))
        xrays.append(Xray(image, c['sdd'], c['delx'], c['x0'], c['y0']))
        reference.append(camera['pose'].double().numpy().reshape(4, 4))
    landmarks = torch.load(folder / 'fiducials.pt', weights_only=True, map_location='cpu').double().numpy().reshape(-1, 3)
    return xrays, np.linalg.inv(reference[0]) @ reference[1], reference[0], landmarks
