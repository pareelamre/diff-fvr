"""Fixed-CT two-basis density cache for the pinned native XVR contrast rule."""
from contextlib import contextmanager
import math
import torch
from src.fvr.xvr_learning import decompose_hu_density_bases


def byte_equal(a,b):
    return a.dtype==b.dtype and a.shape==b.shape and torch.equal(a.contiguous().view(torch.uint8),b.contiguous().view(torch.uint8))


class NativeDensityCache:
    def __init__(self, volume):
        if volume.ndim!=3 or volume.requires_grad or not torch.isfinite(volume).all():
            raise ValueError('Cache requires a finite fixed three-dimensional HU tensor')
        self.volume=volume
        self.identity=self._identity(volume)
        self.b0,self.b1,stats=decompose_hu_density_bases(volume)
        self.softmax=torch.tensor(stats.max_soft,device=volume.device,dtype=torch.float32)
        self.bonemax=torch.tensor(stats.max_bone_hu,device=volume.device,dtype=torch.float32)
        self.minimum=torch.tensor(stats.soft_min,device=volume.device,dtype=torch.float32)
        self.has_bone=stats.has_bone
        self.calls=0

    @staticmethod
    def _identity(volume):
        return (volume.data_ptr(),volume._version,volume.shape,volume.stride(),volume.dtype,volume.device)

    def __call__(self, volume, contrast):
        if self._identity(volume)!=self.identity:raise ValueError('Cached HU tensor storage or contents changed')
        contrast=float(contrast)
        if not math.isfinite(contrast) or contrast<1.:raise ValueError('Contrast must be finite and at least one')
        # Keep multiplication and subtraction in FP32, as in the native transfer.
        maximum=torch.maximum(self.softmax,self.bonemax*contrast-self.minimum) if self.has_bone else self.softmax
        density=self.b1*contrast+self.b0
        density/=maximum
        self.calls+=1
        return density


@contextmanager
def density_patch(module, replacement):
    original=module.transform_hu_to_density
    module.transform_hu_to_density=replacement
    try:yield
    finally:module.transform_hu_to_density=original
