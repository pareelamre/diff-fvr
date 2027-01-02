"""Experiment 81, step 3: the two remedies that its plan named before any run (docs/plans/2026-12-31-exp81-instruments.md).

Leave metal out: pixels much darker than what surrounds them are found in the X-ray itself, widened, and ignored in every image comparison of
the search. Teach the network: random instruments are drawn into the training images. Neither is told where the instruments of a pair are.

The search's sources are pinned by digest (exp54's protocol) and stay as they are: its comparisons are replaced while one search runs.
"""
from collections import Counter
from contextlib import contextmanager
from functools import lru_cache
import math
from pathlib import Path

import torch
import torch.nn.functional as F

from experiments.exp81_instruments import SCATTER, STEEL, TITANIUM
from src.fvr.cone_beam_fvr import _get_sobel_kernels

# Metal: darker by DARKER (natural logarithm) than everything around it up to AROUND_MM on the detector; chosen on the X-rays of the practice patients.
GRID, AROUND_MM, DARKER, WIDEN_MM = 512, 60.0, 1.0, 2.0
# Random instruments of one training image: none in a quarter of the images, otherwise one to MOST. Sizes in mm.
NONE, MOST, PLATES, STEELS, AWAY_MM = 0.25, 8, 0.2, 0.7, 40.0
LENGTH, RADIUS, WIDTH, THICKNESS = (40.0, 200.0), (0.6, 12.0), (10.0, 50.0), (1.0, 5.0)
LOWEST = (0.05, 0.3)  # light behind the densest bone, as a share of the open field


# ------------------------------------------------------------------------------------------ leave metal out

def _box(x, pixels, sign):
    """Largest (sign 1) or smallest (sign -1) value in a square around every pixel."""
    k = int(round(pixels)) | 1
    x = F.pad(sign * x, (k // 2,) * 4, mode='replicate')
    return sign * F.max_pool2d(F.max_pool2d(x, (k, 1), 1), (1, k), 1)


def metal(pixels, camera):
    """(1, 1, GRID, GRID) mask of the metal in the calibrated middle of a stored X-ray, whose pixels grow with the light."""
    size = int(camera['intrinsics']['height'])
    edge, mm = (len(pixels) - size) // 2, camera['intrinsics']['delx'] * size / GRID
    middle = torch.as_tensor(pixels[edge:edge + size, edge:edge + size].astype('float32'))[None, None]
    light = F.interpolate(middle, size=(GRID, GRID), mode='area').clamp(min=1).log()
    around = _box(_box(light, AROUND_MM / mm, 1), AROUND_MM / mm, -1)  # the image without dark things narrower than AROUND_MM
    return _box((around - light > DARKER).float(), 2 * WIDEN_MM / mm, 1)


@lru_cache(maxsize=None)
def metal_of(folder, view):
    import pydicom
    from experiments.coverage import load_camera
    xrays = Path(folder) / 'xrays'
    return metal(pydicom.dcmread(xrays / f'{view}.dcm').pixel_array, load_camera(xrays / f'{view}.pt'))


def usable(mask):
    """1 where neither a Sobel gradient nor one of the image smoothed over 3 x 3 pixels touches the mask."""
    return 1 - F.max_pool2d(mask, 5, 1, 2)


def similarity(pred, target, valid):
    """``edge_dominant_ncc`` (reduction 'none') over the valid pixels only."""
    size = pred.shape[-1]
    crop = max(4, size // 8)
    inner = slice(crop, -crop)
    w = valid[..., inner, inner]
    n = w.sum((-2, -1), keepdim=True).clamp(min=1)

    def ncc(a, b):
        a, b = (x - (x * w).sum((-2, -1), keepdim=True) / n for x in (a, b))
        return ((a * b * w).sum((-2, -1)) / ((a.square() * w).sum((-2, -1)) * (b.square() * w).sum((-2, -1))).clamp(min=1e-12).sqrt()).mean(1)

    def gradients(a, b):
        return 0.5 * sum(ncc(*(F.conv2d(x, k, padding=1)[..., inner, inner] for x in (a, b))) for k in _get_sobel_kernels(a.device, a.dtype))
    fine = gradients(pred, target)
    if size < 96:
        return fine
    return 0.75 * fine + 0.25 * gradients(*(F.avg_pool2d(x, 3, 1, 1) for x in (pred, target)))


@contextmanager
def metal_left_out():
    """While active, every X-ray that the search loads is searched for metal, and no comparison with it sees those pixels. Yields a function
    that lists, per loaded X-ray, the share left out and how often it was compared: by correlation (``shifts``) and by the search's loss."""
    from experiments import exp32_reviewer_rebuttal_gpu as exp32, exp33_softspot_fixes_gpu as exp33, refinement_policies, spectral_search
    load, field = exp32._load_deepfluoro_view, spectral_search.edge_field
    known, losses, shifts = {}, Counter(), Counter()  # known: id of an X-ray -> (the X-ray, which keeps its id, valid pixels, view)

    def loading(subject, folder, view, H, device, **options):
        found = load(subject, folder, view, H=H, device=device, **options)
        mask = F.max_pool2d(metal_of(folder, view), GRID // H).flip(-1)  # the loader reverses the columns
        known[id(found[1])] = found[1], usable(mask).to(found[1]), view
        return found

    def fields(images):
        if id(images) not in known:
            return field(images)  # a rendered image: what meets the metal is multiplied by zero, and only peaks of the same image are compared
        shifts[id(images)] += 1
        return field(images) * known[id(images)][1][:, 0]

    def loss(image_a, image_b, xray_a, xray_b):
        parts = [similarity(image.float(), xray.float(), known[id(xray)][1]) for image, xray in ((image_a, xray_a), (image_b, xray_b))]
        losses.update((id(xray_a), id(xray_b)))
        return 1.0 - 0.5 * (parts[0] + parts[1])
    changes = [(exp32, '_load_deepfluoro_view', loading), (spectral_search, 'edge_field', fields)] + [(m, '_biplanar_edge_loss', loss) for m in (exp32, exp33, refinement_policies)]
    before = [getattr(m, name) for m, name, _ in changes]
    try:
        for m, name, new in changes:
            setattr(m, name, new)
        yield lambda: [dict(view=view, size=x.shape[-1], left_out=float(1 - valid.mean()), losses=losses[i], shifts=shifts[i]) for i, (x, valid, view) in known.items()]
    finally:
        for (m, name, _), old in zip(changes, before, strict=True):
            setattr(m, name, old)


def check_use(used, spectral):
    """Refuses a search of which one comparison did not go through the mask: both X-rays in full size, and for the Fourier search also in half size."""
    sizes = Counter(u['size'] for u in used)
    if not used or set(sizes.values()) != {2} or len(sizes) != 1 + spectral or any(not u['losses'] for u in used):
        raise ValueError(f'Not every comparison left the metal out: {used}')
    if spectral and any(u['shifts'] != (u['size'] == min(sizes)) for u in used):
        raise ValueError(f'Not every correlation left the metal out: {used}')


# ------------------------------------------------------------------------------------------ teach the network

def lengths(centre, axes, half, round_, directions):
    """Millimetres (B, N) that rays from the origin (unit ``directions``, (N, 3)) run inside one solid per image: a cylinder along its first axis
    where ``round_``, otherwise a box. ``axes`` (B, 3, 3) holds the unit axes in rows, ``half`` (B, 3) half the sizes along them."""
    centre, axes, half, directions = (x.double() for x in (centre, axes, half, directions))  # a thin wire is the small difference of large squares
    o, d = -(axes @ centre[..., None])[..., 0], axes @ directions.T  # (B, 3) and (B, 3, N)
    d = torch.where(d.abs() < 1e-9, torch.full_like(d, 1e-9), d)
    a, b = ((sign * half - o)[..., None] / d for sign in (-1, 1))
    enter, leave = torch.minimum(a, b), torch.maximum(a, b)
    box = leave.amin(1) - enter.amax(1)
    p, q, r = d[:, 1:].square().sum(1), (d[:, 1:] * o[:, 1:, None]).sum(1), o[:, 1:].square().sum(1, keepdim=True) - half[:, 1:2] ** 2
    root = q * q - p * r
    reach = root.clamp(min=0).sqrt() / p
    cylinder = torch.where(root > 0, torch.minimum(leave[:, 0], -q / p + reach) - torch.maximum(enter[:, 0], -q / p - reach), torch.zeros_like(root))
    return torch.where(round_[:, None], cylinder, box).clamp(min=0)


def darken(line, light, lowest):
    """Rendered images (attenuation, zero in the open field) as XVR would prepare an acquired X-ray with this much ``light`` left by instruments.

    XVR takes an acquired X-ray to 0..1 and then the logarithm of one plus it. Metal is darker than any bone, so beside it all bone looks fainter.
    ``lowest``: the light behind the densest bone. Images without instruments are returned unchanged."""
    top = line.max()
    behind = lowest + (1 - lowest) * (2 ** (1 - line / top) - 1)
    seen = behind * light
    low = torch.minimum(seen.amin((1, 2, 3), keepdim=True), lowest)
    return torch.where(light.amin((1, 2, 3), keepdim=True) < 1, top * (1 - torch.log2(1 + (seen - low) / (1 - low))), line)


class Instruments:
    """Random cylinders and plates for a batch of training images, drawn with their own random numbers, so that poses and augmentation stay those of
    the training without instruments. They lie around the point of the central ray at the patient's depth."""

    def __init__(self, detector, seed):
        points = detector.calibration(detector.target)[0]  # the source is the origin, the central ray the third axis
        self.directions, self.shape = points / points.norm(dim=1, keepdim=True), (detector.height, detector.width)
        self.ahead = detector.reorient.matrix[0, :3, 2]
        self.random = torch.Generator(points.device).manual_seed(seed)

    def depth(self, poses):
        """Distance from the source to the plane through the CT's centre, along the central ray."""
        return -((poses[:, :3, :3] @ self.ahead) * poses[:, :3, 3]).sum(1)

    def light(self, poses):
        n, like, depth = len(poses), dict(generator=self.random, device=poses.device), self.depth(poses)

        def between(low, high):
            return low + (high - low) * torch.rand(n, **like)
        count = torch.where(torch.rand(n, **like) < NONE, 0, torch.randint(1, MOST + 1, (n,), **like))
        taken = torch.zeros(n, len(self.directions), device=poses.device)
        for k in range(MOST):
            centre = AWAY_MM * torch.randn(n, 3, **like)
            centre[:, 2] += depth
            long, other = (F.normalize(v, dim=1) for v in torch.randn(2, n, 3, **like))
            wide = F.normalize(torch.linalg.cross(long, other), dim=1)
            axes = torch.stack([long, wide, torch.linalg.cross(long, wide)], 1)
            radius, round_ = torch.exp(between(*map(math.log, RADIUS))), torch.rand(n, **like) >= PLATES
            half = torch.stack([between(*LENGTH) / 2, torch.where(round_, radius, between(*WIDTH) / 2), torch.where(round_, radius, between(*THICKNESS) / 2)], 1)
            mu = torch.where(torch.rand(n, **like) < STEELS, STEEL, TITANIUM)
            taken += (k < count)[:, None] * mu[:, None] * lengths(centre, axes, half, round_, self.directions)
        return (SCATTER + (1 - SCATTER) * torch.exp(-taken)).reshape(n, 1, *self.shape)

    def __call__(self, line, poses):
        lowest = LOWEST[0] + (LOWEST[1] - LOWEST[0]) * torch.rand(len(line), 1, 1, 1, generator=self.random, device=line.device)
        return darken(line, self.light(poses), lowest)


def teach(trainer, seed):
    """Draws instruments into the images on which ``trainer`` trains its network."""
    plain, instruments = trainer.render_samples, Instruments(trainer.drr.detector, seed)

    def render_samples(density, seg, world2grid, pose):
        image, mask, keep = plain(density, seg, world2grid, pose)
        return instruments(image, pose.matrix), mask, keep
    trainer.render_samples = render_samples
