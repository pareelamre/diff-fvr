"""Make XVR's own trainer (https://github.com/eigenvivek/xvr) render its training images with PoU-FVR.

    trainer = xvr.model.trainer.Trainer(..., weight_ncc=0.0, geodesic_only=True)
    use_fourier_images(trainer, 'ct.nii.gz')
    trainer.train()

Only the pose term is trained (``geodesic_only=True``): the images are training inputs and are never
differentiated. Written against XVR commit e5d135ca1aa3deb8eb4989dbbbd12d8277128b6c, whose ``Trainer.step``
calls ``transform_hu_to_density(volume, contrast)`` and then ``render_samples(density, seg, world2grid, pose)``.
Both are replaced for this trainer, the first only while a step runs: train one CT per process.
The images and the rule that keeps them are those of the repository's experiments.
"""
import inspect
from pathlib import Path
import sys

from .registration import _require

XVR_COMMIT = 'e5d135ca1aa3deb8eb4989dbbbd12d8277128b6c'
FLOOR = .003  # a pixel is covered above this share of the batch maximum: PoU-FVR's background rings around zero


def use_fourier_images(trainer, subject_or_path, blocks=4, block_res=64):
    """Replace ``trainer``'s training-image renderer by PoU-FVR, in place.

    Args:
        trainer: an XVR ``Trainer`` for one CT, with ``geodesic_only=True``.
        subject_or_path: the same CT (the trainer's ``volpath``), as a file or a ``diffdrr.data.read`` subject.
        blocks, block_res: partition-of-unity blocks per axis and voxels per block (the experiments' values).
    """
    torch = _require('torch')
    data = _require('diffdrr.data')
    from .xvr_learning import ContrastDecomposedPoUFVR

    if not getattr(trainer, 'geodesic_only', False):
        raise ValueError('create the trainer with geodesic_only=True (and weight_ncc=0): only the pose term is supported')
    if not getattr(trainer, 'single_subject', False):
        raise ValueError('only training on one CT is supported (volpath must be one file)')
    if getattr(trainer, '_fourier_images', False):
        raise ValueError('this trainer already renders with PoU-FVR')
    module = sys.modules.get(type(trainer).__module__)
    if (not hasattr(module, 'transform_hu_to_density') or not hasattr(trainer, 'img_threshold')
            or [*inspect.signature(trainer.render_samples).parameters] != ['tmp', 'seg', 'world2grid', 'pose']):
        raise ValueError(f'this XVR version is not supported; use commit {XVR_COMMIT}')
    drr = trainer.drr
    detector = drr.detector
    if detector.height != detector.width:
        raise ValueError('only square detectors are supported')
    subject = (data.read(str(subject_or_path), orientation='AP') if isinstance(subject_or_path, (str, Path))
               else subject_or_path)
    device = drr.affine_inverse.matrix.device  # not density: XVR sets it to None
    volume = trainer.load(None, torch.float32, device)[0]
    affine = torch.as_tensor(subject.volume.affine, dtype=torch.float32, device=device)
    mine = subject.volume.data.squeeze(0).to(device=device, dtype=volume.dtype)
    if (mine.shape != volume.shape or not torch.equal(mine, volume)
            or not torch.allclose(torch.linalg.inv(affine), drr.affine_inverse.matrix[0].to(affine), atol=1e-4)):
        raise ValueError('this is not the CT the trainer was built with (voxels or affine differ)')
    if not torch.allclose(affine[:3, :3], torch.diag(torch.diagonal(affine[:3, :3])), atol=1e-5):
        raise ValueError('the CT affine must be axis-aligned: resample the volume first')

    renderer = ContrastDecomposedPoUFVR.from_diffdrr_subject(subject, grid_blocks=(blocks,) * 3, block_res=block_res,
                                                             pad_mult=2, use_triton=True, build_device=device)
    lattice = renderer.cache_diffdrr_geometry(drr, detector.height)
    native_step = trainer.step
    contrast = [None]

    def keep_volume(volume, value):
        contrast[0] = float(value)
        return volume  # the renderer's two cached volumes give the exact contrast, so no density is computed

    def step(itr, subject):
        original = module.transform_hu_to_density
        module.transform_hu_to_density = keep_volume
        try:
            return native_step(itr, subject)
        finally:
            module.transform_hu_to_density, contrast[0] = original, None

    @torch.no_grad()
    def render_samples(tmp, seg, world2grid, pose):
        if contrast[0] is None:
            raise RuntimeError(f'no contrast for this render: it is only supported inside Trainer.step of XVR {XVR_COMMIT}')
        image = renderer.forward_from_lattice(pose.matrix, lattice, contrast=contrast[0]).clamp(min=0.)
        mask = image > FLOOR * image.max()
        return image, mask, mask.float().flatten(1).mean(1) > trainer.img_threshold

    trainer.step, trainer.render_samples, trainer._fourier_images = step, render_samples, True
    return renderer
