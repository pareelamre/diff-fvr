"""
Diff-FVR: Differentiable Fourier Volume Rendering for 3D-2D Registration.
Author: Pareel Amre, TU Dresden
"""

from .fvr_engine import FourierVolumeRenderer
from .diff_fvr import DifferentiableFourierVolumeRenderer
from .core_engine import RobustDiffFVREngine, detect_radio_opaque_metal
from .gradients import SpectralGradientEngine
from .articulated_spine import ArticulatedSpineModel, VertebralSegment
from .raycasting_drr import raycast_drr
from .rotation_2d import rotate_2d_fft
from .dicom_loader import load_dicom_series, create_spine_phantom, hu_to_attenuation
from .registration_3d2d import compute_mtre_6dof
from .cli import main_render, main_register
from .registration import CameraView, RegistrationResult, register_two_views  # optional packages load on use
from .xvr_training import use_fourier_images

try:
    from .cone_beam_fvr import PerspectiveSlabFVR, SLAB_PRESETS, sample_isocenter_parity_offsets
    from .torch_engine import TorchDiffFVREngine
    _has_torch = True
except ImportError:
    PerspectiveSlabFVR = None
    SLAB_PRESETS = None
    sample_isocenter_parity_offsets = None
    TorchDiffFVREngine = None
    _has_torch = False

__version__ = "1.3.1"

__all__ = [
    "FourierVolumeRenderer",
    "DifferentiableFourierVolumeRenderer",
    "PerspectiveSlabFVR",
    "SLAB_PRESETS",
    "sample_isocenter_parity_offsets",
    "RobustDiffFVREngine",
    "detect_radio_opaque_metal",
    "SpectralGradientEngine",
    "ArticulatedSpineModel",
    "VertebralSegment",
    "TorchDiffFVREngine",
    "raycast_drr",
    "rotate_2d_fft",
    "load_dicom_series",
    "create_spine_phantom",
    "hu_to_attenuation",
    "compute_mtre_6dof",
    "CameraView",
    "RegistrationResult",
    "register_two_views",
    "use_fourier_images",
    "main_render",
    "main_register"
]
