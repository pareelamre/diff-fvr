"""Training images for XVR's pose-only recipe from PoU-FVR or NanoDRR instead of XVR's own renderer (exp70).

A renderer maps the update's density volume, the pose matrices and the bone contrast to ``(image, mask, keep)``, as XVR's
``Trainer.render_samples`` does. Nothing here is differentiated. Plan: docs/plans/2026-12-25-exp70-training-image-renderers.md."""
from importlib.metadata import version
import statistics

import torch

FOURIER_FLOOR = .003  # a pixel is covered above this share of the batch maximum: PoU-FVR's background rings around zero
EXPECTED = {'pose-fourier': dict(renderer='PoU-FVR', blocks=[4] * 3, block_res=64, pad_mult=2, spectra_dtype='torch.float32',
                                 triton=True, covered_above=FOURIER_FLOOR),
            'pose-nanodrr': dict(renderer='NanoDRR', version='0.1.7', backend='triton', n_samples=500, covered_above=0.)}

MIN_NCC = {'pose-fourier': .9, 'pose-nanodrr': .98}  # median with XVR's held-out images; less means wrong geometry, not a bad network


def covered(image, floor, threshold):
    """XVR's rule for using an image: more than ``threshold`` of its pixels are covered."""
    mask = image > floor * image.max()
    return mask, mask.float().flatten(1).mean(1) > threshold


class FourierInputs:
    needs_density = False  # the two cached bases give the exact contrast

    def __init__(self, subject, drr, threshold, device='cuda', use_triton=True, blocks=4, block_res=64):
        from src.fvr.xvr_learning import ContrastDecomposedPoUFVR
        self.fvr = ContrastDecomposedPoUFVR.from_diffdrr_subject(subject, grid_blocks=(blocks,) * 3, block_res=block_res, pad_mult=2,
                                                                 use_triton=use_triton, build_device=device)
        self.lattice = self.fvr.cache_diffdrr_geometry(drr, drr.detector.height)
        self.threshold, self.blocks = threshold, blocks

    def describe(self):
        return dict(renderer='PoU-FVR', blocks=[self.blocks] * 3, block_res=self.fvr.block_res, pad_mult=self.fvr.pad_mult,
                    spectra_dtype=str(self.fvr.F_blk_ri_0.dtype), triton=self.fvr.use_triton, covered_above=FOURIER_FLOOR)

    @torch.no_grad()
    def __call__(self, density, matrices, contrast):
        image = self.fvr.forward_from_lattice(matrices, self.lattice, contrast=contrast).clamp(min=0.)
        return image, *covered(image, FOURIER_FLOOR, self.threshold)


class NanoInputs:
    """NanoDRR on XVR's rays: source and detector points of the same DiffDRR camera, sampled inside the volume only."""
    needs_density = True

    def __init__(self, drr, threshold, backend='triton', n_samples=500):
        detector = drr.detector
        self.source, self.target = detector.source, detector.calibration(detector.target)
        self.reorient, self.size = detector.reorient.matrix, (detector.height, detector.width)
        # DiffDRR indexes voxels (i, j, k); a [D, H, W] volume is addressed as (W, H, D), so [i, j, k] storage needs (k, j, i).
        self.world_to_voxel = drr.affine_inverse.matrix[0][[2, 1, 0, 3]].to(self.source)
        self.voxel_to_world, self.to_grid = torch.linalg.inv(self.world_to_voxel), None
        self.threshold, self.backend, self.n_samples = threshold, backend, n_samples

    def describe(self):
        return dict(renderer='NanoDRR', version=version('nanodrr'), backend=self.backend, n_samples=self.n_samples, covered_above=0.)

    @torch.no_grad()
    def __call__(self, density, matrices, contrast):
        from nanodrr.data import Subject
        from nanodrr.drr.renderer import render
        volume = density[None, None]
        if self.to_grid is None:
            self.to_grid = Subject._make_voxel_to_grid(volume.shape).to(self.world_to_voxel)
        subject = Subject(volume, volume.new_zeros(1, 1, 1, 1, 1), self.voxel_to_world, self.world_to_voxel, self.to_grid,
                          volume.new_zeros(3), max_label=0, convert_to_mu=False)
        image = render(subject, None, matrices @ self.reorient, None, *self.size, n_samples=self.n_samples, src=self.source,
                       tgt=self.target, backend=self.backend)
        return image, *covered(image, 0., self.threshold)


def make_inputs(arm, subject, drr, threshold):
    renderer = FourierInputs(subject, drr, threshold) if arm == 'pose-fourier' else NanoInputs(drr, threshold)
    if renderer.describe() != EXPECTED[arm]:
        raise ValueError(f'Training-image renderer differs from the plan: {renderer.describe()}')
    return renderer


def agreement(reference, image):
    """Per image: NCC with the reference, NCC of the horizontal and vertical differences, and the ratio of the mean values."""
    def ncc(a, b):
        a, b = (v.flatten(1) - v.flatten(1).mean(1, keepdim=True) for v in (a, b))
        return ((a * b).sum(1) / (a.norm(dim=1) * b.norm(dim=1)).clamp(min=1e-12)).tolist()

    def edges(v):
        return torch.cat([v.diff(dim=-1).flatten(1), v.diff(dim=-2).flatten(1)], 1)
    return dict(ncc=ncc(reference, image), gradient_ncc=ncc(edges(reference), edges(image)),
                mean_ratio=(image.flatten(1).mean(1) / reference.flatten(1).mean(1).clamp(min=1e-12)).tolist())


def check_agreement(arm, values, visible):
    """The plan's minimum agreement with XVR's images on the visible held-out poses."""
    ncc = statistics.median(v for v, seen in zip(values['ncc'], visible) if seen) if values else 0.
    if not ncc >= MIN_NCC[arm]:
        raise ValueError(f'{arm}: the training images do not agree with XVR\'s (median NCC {ncc:.3f})')
