"""Experiment 82: the paper's search and drawings with PoU-FVR against DiffDRR, at DiffDRR's usual and at fast settings (docs/plans/2027-01-02-exp82-diffdrr-speed.md).

  draw    time and edge agreement of each renderer on one CT
  search  the package's complete searches from stored network predictions, by the renderer of the grid and the screening
  judge   the plan's rule on the files of both
"""
import argparse
import json
import math
from pathlib import Path
from statistics import median
import time

import torch
import torch.nn.functional as F

from experiments import exp78_search as exp78
from experiments.exp78_speed_check import FASTER, SIZES, STARTS

USUAL, FAST = 'diffdrr500', 'diffdrr64'
SETTINGS = {USUAL: (1, 500), 'diffdrr100': (1, 100), FAST: (2, 64)}  # CT reduced by, samples per ray
USUAL_SUBJECTS = ('subject02', 'subject05')  # searched with DiffDRR's usual settings too
RAYS = 16 * 256 ** 2 * 64  # samples per batch: about 4 GB with the gradient


def batch(pixels, samples):
    return max(1, min(64, RAYS // (pixels * samples)))


class DiffDrawings:
    """DiffDRR's trilinear renderer on the CT averaged over ``k`` x ``k`` x ``k`` voxels, at the same place."""

    def __init__(self, drr, k, samples):
        import copy
        from diffdrr.pose import RigidTransform
        from diffdrr.renderers import Trilinear
        self.drr, self.samples, self.rigid = copy.copy(drr), samples, RigidTransform
        self.drr._modules, self.drr._buffers = dict(drr._modules), dict(drr._buffers)
        self.drr._modules['renderer'] = Trilinear(drr.renderer.voxel_shift)
        if k > 1:
            v = drr.density[None, None]
            v = F.avg_pool3d(F.pad(v, [x for n in reversed(v.shape[-3:]) for x in (0, (-n) % k)]), k)[0, 0]
            to_coarse = torch.diag(torch.tensor([1 / k, 1 / k, 1 / k, 1.], device=v.device))
            to_coarse[:3, 3] = -drr.renderer.voxel_shift * (k - 1) / k  # DiffDRR samples the CT at (index + voxel_shift) / size
            self.drr._buffers['density'], self.drr._buffers['_affine_inverse'] = v, to_coarse @ drr._affine_inverse

    def __call__(self, P):
        return self.drr(self.rigid(P), n_points=self.samples)


class DiffSearch(exp78.ShortSearch):
    """The package's search with DiffDRR in the grid and the screening and NanoDRR, as always, in the last refinement."""

    def __init__(self, arm, subject, ct, first, second, X, device, height=256, size='short'):
        super().__init__('nanodrr', subject, ct, first, second, X, device, height, size)
        from diffdrr.drr import DRR
        from fvr import registration as reg
        k, samples = SETTINGS[arm]
        for pixels in (height, height // self.S['sds']['height_div']):
            drawn = []
            for x in (first, second):
                drr = DRR(subject, sdd=x.sdd, height=pixels, delx=reg._resize(x.raw, x.delx, pixels)[1], x0=x.x0, y0=x.y0).to(device)
                drawn.append(DiffDrawings(drr, k, samples))
            self.render[pixels] = [self.in_parts(f, batch(pixels ** 2, samples)) for f in drawn] if pixels != height else drawn
        self.S = dict(self.S, screen_chunk=batch(height ** 2, 2 * samples))  # both views are in one graph

    @staticmethod
    def in_parts(draw, count):
        return lambda P: torch.cat([draw(P[i:i + count]) for i in range(0, len(P), count)])


# ------------------------------------------------------------------------------------------ drawing

def edges(x):
    k = torch.tensor([[-1., 0, 1], [-2, 0, 2], [-1, 0, 1]], device=x.device)
    return F.conv2d(F.avg_pool2d(x.float(), 2), torch.stack([k, k.T])[:, None], padding=1)


def agreement(a, b):
    a, b = (edges(x).flatten(1) for x in (a, b))
    a, b = (x - x.mean(1, keepdim=True) for x in (a, b))
    return float(((a * b).sum(1) / (a.norm(dim=1) * b.norm(dim=1))).median())


def stopwatch(draw, theta, gradient, count, repeats=3):
    """Median milliseconds for all poses in batches of ``count``, after one run that does not count, and the images."""
    sync, times = torch.cuda.synchronize if theta.is_cuda else (lambda: None), []
    for _ in range(repeats + 1):
        sync()
        begun, images = time.perf_counter(), []
        for part in theta.split(count):
            x = part.clone().requires_grad_(gradient)
            with torch.set_grad_enabled(gradient):
                image = draw(x)
                if gradient:
                    image.square().mean().backward()
            images.append(image.detach())
        sync()
        times.append(1e3 * (time.perf_counter() - begun))
    return median(times[1:]), torch.cat(images)


def poses_around(count, device):
    u = torch.rand(count, 6, generator=torch.Generator().manual_seed(0)) * 2 - 1
    return (u * torch.tensor([math.pi / 12] * 3 + [20.] * 3)).to(device)


def bone_arms(subject, ct, c, S, pixels, count, device):
    """{renderer: (theta -> images, batch)} for the camera of a typical C-arm."""
    from diffdrr.drr import DRR
    from diffdrr.pose import RigidTransform
    from fvr import _pose_search as steps
    from fvr.cone_beam_fvr import PerspectiveSlabFVR
    camera = dict(sdd=1020., delx=.194 * 1536 / pixels, x0=0., y0=0., H=pixels)
    drr = DRR(subject, sdd=1020., height=pixels, delx=camera['delx']).to(device)
    nano, _, iso, _ = steps.calibrate_nanodrr_pair(ct, drr, RigidTransform(c[:1]), camera, drr, RigidTransform(c[1:]), camera, min_ncc=.9)
    pou = PerspectiveSlabFVR.from_diffdrr_subject(subject, grid_blocks=S['screen_grid'], block_res=S['block_res'], pad_mult=S['padding'], use_triton=True).to(device)
    if count == 64:
        pou.to_precision(torch.bfloat16)  # as in the search; training keeps FP32
    lattice = pou.cache_diffdrr_geometry(drr, pixels)

    def pose(theta):
        return steps.se3_exp(theta) @ c[:1]

    def diff(k, samples):
        drawings = DiffDrawings(drr, k, samples)
        return lambda theta: drawings(pose(theta)), min(count, batch(pixels ** 2, samples))

    def fast(volume, samples):
        return lambda theta: nano(volume, steps.pose_to_nano_rt(pose(theta), iso), n_samples=samples, backend='auto'), count
    return {'fourier': (lambda theta: pou._forward_from_lattice(pose(theta), lattice), count), **{name: diff(*x) for name, x in SETTINGS.items()},
            'nanodrr500': fast(ct, 500), 'nanodrr64': fast(exp78.reduced(ct, 2), 64)}


def draw_bone(path, device):
    from diffdrr import pose as pose_module
    from fvr import registration as reg
    S = reg._settings('full')
    subject, ct = reg._load_ct(path)
    ct = ct.to(dtype=torch.float32, device=device)
    c = torch.tensor(S['canonical_poses'], device=device)
    c = pose_module.convert(c[:, :3], c[:, 3:], parameterization='euler_angles', convention='ZYX').matrix
    for pixels, count, gradient in ((128, 64, False), (256, 64, True), (128, 16, True)):
        torch.cuda.empty_cache()
        yield f"{pixels} px, {count} poses{', gradient' if gradient else ''}", bone_arms(subject, ct, c, S, pixels, count, device), poses_around(count, device), gradient


def draw_vessels(folder, device):
    """The vessel study's own image sizes, cameras and Fourier settings."""
    from diffdrr.data import read
    from experiments.exp37_ljubljana_vessels import load_ljubljana_view
    from experiments.vessel_pipeline_run import registration_protocol
    from fvr import _pose_search as steps
    from fvr.cone_beam_fvr import PerspectiveSlabFVR
    P = registration_protocol()
    L = P['ljubljana']
    subject = read(str(folder / 'volume.nii.gz'), orientation='AP')
    reference, _, drr, meta = load_ljubljana_view(subject, folder, 'frontal', L['scale'], device)
    pou = PerspectiveSlabFVR.from_diffdrr_subject(subject, grid_blocks=tuple(L['grid_blocks']), block_res=L['block_res'], pad_mult=P['parameters']['padding'], use_triton=True, energy_thresh=1e-4).to(device)
    pou.to_precision(torch.bfloat16)
    shape = meta['height'], meta['width']
    lattice = pou.cache_diffdrr_geometry(drr, shape)

    def pose(theta):
        return steps.se3_exp(theta) @ reference.matrix

    def diff(k, samples):
        drawings = DiffDrawings(drr, k, samples)
        return lambda theta: drawings(pose(theta)), batch(shape[0] * shape[1], samples)
    arms = {'fourier': (lambda theta: pou._forward_from_lattice(pose(theta), lattice), 32), **{name: diff(*x) for name, x in dict(SETTINGS, diffdrr200=(1, 200)).items()}}
    yield f'{shape[0]} x {shape[1]} px, 64 poses, gradient', arms, poses_around(64, device), True


def draw(a, device):
    out = {}
    for name, parts in (('deepfluoro/subject03', draw_bone), ('femur/subject03', draw_bone), ('ljubljana/subject01', draw_vessels)):
        if name.split('/')[0] not in a.parts:
            continue
        where = a.data / name
        for size, arms, theta, gradient in parts(where / 'volume.nii.gz' if parts is draw_bone else where, device):
            result = {arm: stopwatch(f, theta, gradient, count) for arm, (f, count) in arms.items()}
            for arm, (ms, images) in result.items():
                row = out.setdefault(name, {}).setdefault(size, {})[arm] = dict(ms=ms, edges=agreement(images, result[USUAL][1]), batch=arms[arm][1])
                print('DRAW', name, size, arm, {k: round(v, 4) for k, v in row.items()}, flush=True)
            del result
            a.out.write_text(json.dumps(dict(gpu=torch.cuda.get_device_name(), draw=out)), encoding='utf-8')


# ------------------------------------------------------------------------------------------ complete search

def runs(cases):
    """[(case, renderer)]: the first pair of every patient, with DiffDRR's usual settings only for USUAL_SUBJECTS."""
    firsts = {(c['dataset'], c['subject']): c for c in reversed(cases)}
    return [(c, arm) for _, c in sorted(firsts.items()) for arm in ('fourier', FAST, *([USUAL] if c['subject'] in USUAL_SUBJECTS else []))]


def search(a, device):
    cases, rows, patient, owner, warm = json.loads((exp78.ROOT / STARTS).read_text(encoding='utf-8'))['cases'], [], None, None, set()
    for case, arm in runs(cases):
        if case['dataset'] not in a.parts:
            continue
        if owner != (case['dataset'], case['subject']):
            owner = case['dataset'], case['subject']
            patient = exp78.Patient(a.data / owner[0] / owner[1] / 'volume.nii.gz', device)
        xrays, X, reference, landmarks = exp78.load_pair(a.data, case)
        for size in SIZES[::-1]:
            torch.cuda.synchronize()
            begun = time.perf_counter()
            program = (exp78.ShortSearch if arm == 'fourier' else DiffSearch)(arm, patient.subject, patient.ct, *xrays, X, device, size=size)
            torch.cuda.synchronize()
            setup, times = time.perf_counter() - begun, []
            # a first run compiles; the long runs of the usual settings are timed once
            for _ in range((3 if arm == 'fourier' else 1) + ((arm, size) not in warm and (arm, size) != (USUAL, 'full'))):
                pose, loss = program(case['start'])
                times.append(dict(program.seconds, total=sum(program.seconds.values())))
            warm.add((arm, size))
            times = times[-3:] if arm == 'fourier' else times[-1:]
            rows.append(dict(id=case['id'], dataset=owner[0], arm=arm, size=size, setup_s=setup, search_s=median(t['total'] for t in times), times=times, loss=loss,
                             error_mm=exp78.mtre(pose.cpu().numpy(), reference, landmarks)))
            r = rows[-1]
            print('SEARCH', r['id'], size, arm, f"{r['search_s']:.2f} s", {k: round(v, 2) for k, v in times[-1].items()}, f"setup {setup:.2f} s, {r['error_mm']:.2f} mm", flush=True)
            a.out.write_text(json.dumps(dict(gpu=torch.cuda.get_device_name(), rows=rows)), encoding='utf-8')
            del program
            torch.cuda.empty_cache()


def judge(rows, cases):
    """DiffDRR's time over PoU-FVR's, pair by pair, and the plan's rule for the fast settings. DiffDRR was timed once per pair, so the ratio of the first runs is reported beside it."""
    wanted = sorted((c['id'], arm, size) for c, arm in runs(cases) for size in SIZES)
    if sorted((r['id'], r['arm'], r['size']) for r in rows) != wanted:
        raise ValueError('The results differ from the planned pairs, renderers and searches')
    for r in rows:
        if not all(math.isfinite(x) for x in (r['error_mm'], r['search_s'], r['loss'], *(t['total'] for t in r['times']))):
            raise ValueError(f"{r['id']}, {r['arm']}, {r['size']}: not a finite result")
    by, out = {(r['id'], r['arm'], r['size']): r for r in rows}, {}
    for arm in (FAST, USUAL):
        for size in SIZES:
            for part in ('deepfluoro', 'femur'):
                pairs = [(by[c['id'], 'fourier', size], by[c['id'], arm, size]) for c, a in runs(cases) if a == arm and c['dataset'] == part]
                ratio = [d['search_s'] / f['search_s'] for f, d in pairs]
                out[f'{arm}/{size}/{part}'] = dict(
                    pairs=len(pairs), median=median(ratio), median_first_run=median(d['times'][0]['total'] / f['times'][0]['total'] for f, d in pairs), smallest=min(ratio), largest=max(ratio), fourier_s=median(f['search_s'] for f, _ in pairs), diffdrr_s=median(d['search_s'] for _, d in pairs),
                    lost=sum(f['error_mm'] < exp78.SOLVED_MM <= d['error_mm'] for f, d in pairs), gained=sum(d['error_mm'] < exp78.SOLVED_MM <= f['error_mm'] for f, d in pairs))
    fast = [v for k, v in out.items() if k.startswith(FAST)]
    return dict(faster_without_condition=all(v['median'] >= FASTER and not v['lost'] for v in fast), diffdrr_over_fourier=out)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('command', choices=('draw', 'search', 'judge'))
    p.add_argument('--data', type=Path)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--parts', nargs='+', default=['deepfluoro', 'femur', 'ljubljana'])
    p.add_argument('--results', type=Path, nargs='+', default=[], help="files of 'search', for 'judge'")
    a = p.parse_args()
    if a.command == 'judge':
        rows = [r for f in a.results for r in json.loads(f.read_text(encoding='utf-8'))['rows']]
        result = judge(rows, json.loads((exp78.ROOT / STARTS).read_text(encoding='utf-8'))['cases'])
        a.out.write_text(json.dumps(result, indent=1) + '\n', encoding='utf-8', newline='\n')
        print(json.dumps(result, indent=1))
    else:
        dict(draw=draw, search=search)[a.command](a, torch.device('cuda'))


if __name__ == '__main__':
    main()
