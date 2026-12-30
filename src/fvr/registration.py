"""Register a CT volume to two calibrated X-rays (the paper's "Fourier-first search").

    result = register_two_views('ct.nii.gz', view_a, view_b, initial_pose)

Steps: candidate poses from a rotation grid rendered by PoU-FVR at half resolution, a short PoU-FVR
optimisation of the best candidates at full resolution, then NanoDRR refinement with successive halving.

Conventions
-----------
* **Units**: millimetres and radians.
* **World**: the frame of ``diffdrr.data.read(path, orientation='AP')``: the scanner axes of the CT file
  (RAS+), moved so that the centre of the volume is the origin.
* **Pose**: a 4x4 rigid camera-to-world matrix, the matrix of the ``diffdrr.pose.RigidTransform`` that
  ``diffdrr.drr.DRR`` takes. Its translation ``pose[:3, 3]`` is the X-ray source in world coordinates,
  the central ray points along ``-pose[:3, 1]``, image columns grow along ``+pose[:3, 0]`` and image
  rows grow along ``-pose[:3, 2]``.
* **Image**: line integrals (more attenuation = larger value), square, in the pixel layout of
  ``DRR(subject, sdd, height, delx, x0, y0)(pose)``. With the principal point ``(x0, y0)`` in mm, the
  central ray meets the detector at column ``(N-1)/2 - x0/delx`` and row ``(N-1)/2 + y0/delx``.
* **Raw X-rays**: a radiograph that stores intensity has to be turned into line integrals first. For the
  DeepFluoro X-rays distributed with XVR the experiments crop to the calibrated square, negate the pixel
  values (not when they are already linearised) and flip the image left to right:
  ``image = torch.flip(-crop, dims=[-1])``.

Only the relative pose of the two views, ``view_a.pose^-1 @ view_b.pose``, is used, so the two view
poses may be given in any common frame (for example the C-arm's). ``initial_pose`` and the result are
view A's camera in the CT world frame. The relative pose is taken as exact: the patient must not move
between the two X-rays.

Reach of the search
-------------------
The full and the short search turn the CT about the axes of the world frame through its centre, by up to
15 degrees each, and solve the shift from the images. A start that is further off is not recovered, and a
result is always returned: check it. On 91 pairs of real X-rays (pelvis and femur), every registration that
ended near its reference had ``loss`` 0.14 to 0.41, and failed searches had a median of 0.65, but some of
them only 0.24. A high loss means a failure; a low one does not prove success.

The settings were tested with source-to-detector distances of about 1 m and CT volumes centred between
source and detector. Not for clinical use.
"""
from dataclasses import dataclass
import importlib
import math
from numbers import Integral
from pathlib import Path
import time
import warnings

# from GitHub: the released package 1.2.0 does not have these functions yet
INSTALL = 'pip install "diff-fvr[registration] @ git+https://github.com/pareelamre/diff-fvr"'
POOR_LOSS = .5  # above every good registration of the experiments' 91 real pairs (at most 0.41)

_FULL = dict(
    height=256, candidates=64, screen_pool=8, screen_chunk=64, screen_steps=35, screen_grid=(2, 2, 2), block_res=64,
    padding=2, lr_rotation=.015, lr_translation=1.5, polish_lr_rotation=.008, polish_lr_translation=.8,
    calibration_min_ncc=.975, nano_samples=500,
    canonical_poses=[[0., 0., 0., 0., 850., 0.], [0., 0., .6, 0., 850., 0.]],
    schedule=[(8, 20), (4, 20), (2, 40)],
    sds=dict(rotation_deg=15.0, step_deg=5.0, peaks=3, keep=256, height_div=2, chunk=64, delta_mm=10.0,
             rot_tol_deg=5.0, trans_tol_mm=10.0, translation_iters=1))
_SHORT = dict(candidates=8, screen_pool=2, schedule=[(2, 40), (1, 40)])


def _settings(search):
    if search not in ('full', 'short'):
        raise ValueError(f"search must be 'full' or 'short', not {search!r}")
    return dict(_FULL, **(_SHORT if search == 'short' else {}))


def _require(name, install=INSTALL):
    """Import an optional package, or say which one is missing and how to install it."""
    try:
        return importlib.import_module(name)
    except ImportError as error:
        raise ImportError(f'this needs the package "{name}" ({error}). Install it with: {install}') from error


def _rigid(value, name):
    """A finite 4x4 rigid matrix as float32, from an array or a DiffDRR ``RigidTransform``. Always a copy."""
    torch = _require('torch')
    matrix = torch.as_tensor(getattr(value, 'matrix', value)).detach().to(dtype=torch.float32, device='cpu', copy=True)
    if matrix.shape == (1, 4, 4):
        matrix = matrix[0]
    if matrix.shape != (4, 4):
        raise ValueError(f'{name} must be a 4x4 matrix, got shape {tuple(matrix.shape)}')
    rotation = matrix[:3, :3]
    if not (torch.isfinite(matrix).all()
            and torch.allclose(matrix[3], torch.tensor([0., 0., 0., 1.]))
            and torch.allclose(rotation.T @ rotation, torch.eye(3), atol=1e-4)
            and abs(float(torch.linalg.det(rotation)) - 1.0) < 1e-4):
        raise ValueError(f'{name} must be a finite rigid transform (rotation with determinant +1, last row 0 0 0 1)')
    return matrix


@dataclass(frozen=True, eq=False)
class CameraView:
    """One X-ray and its camera. See the module docstring for the conventions.

    image: (N, N) or (1, 1, N, N) tensor of line integrals, at any resolution.
    sdd:   source-to-detector distance, mm.
    delx:  pixel spacing of ``image`` as given, mm (square pixels).
    pose:  4x4 camera-to-world matrix of this view, in a frame shared with the other view.
    x0, y0: principal point in mm, as ``diffdrr.drr.DRR`` takes it.
    """
    image: object
    sdd: float
    delx: float
    pose: object
    x0: float = 0.0
    y0: float = 0.0

    def __post_init__(self):
        torch = _require('torch')
        image = torch.as_tensor(self.image).detach().to(dtype=torch.float32, device='cpu', copy=True)
        if image.ndim == 4 and image.shape[:2] == (1, 1):
            image = image[0, 0]
        if image.ndim != 2 or image.shape[0] != image.shape[1] or image.shape[0] < 2:
            raise ValueError(f'image must be square, (N, N) or (1, 1, N, N); got shape {tuple(image.shape)}')
        if not torch.isfinite(image).all():
            raise ValueError('image must be finite')
        if image.min() == image.max():
            raise ValueError('image is constant: there is nothing to register')
        for name in ('sdd', 'delx', 'x0', 'y0'):
            value = float(getattr(self, name))
            if not math.isfinite(value) or (name in ('sdd', 'delx') and value <= 0):
                raise ValueError(f'{name} must be finite{" and positive" if name in ("sdd", "delx") else ""}, got {value}')
            object.__setattr__(self, name, value)
        object.__setattr__(self, 'image', image)
        object.__setattr__(self, 'pose', _rigid(self.pose, 'pose'))


@dataclass(frozen=True, eq=False)
class RegistrationResult:
    """pose, pose_b: the estimated 4x4 camera-to-world matrices of the two views in the CT world frame.
    loss: final edge loss (0 is a perfect match; see the module docstring for typical values).
    seconds, candidates: per stage, for information; their keys may change.
    calibration_ncc: agreement of NanoDRR with DiffDRR."""
    pose: object
    pose_b: object
    loss: float
    seconds: dict
    candidates: dict
    calibration_ncc: float


def _resize(image, delx, height):
    """(N, N) -> (1, 1, height, height) and the matching pixel spacing."""
    F = _require('torch').nn.functional
    out = F.interpolate(image[None, None], size=(height, height), mode='bilinear', align_corners=False)
    if out.min() == out.max():
        raise ValueError(f'image is constant at {height} pixels: there is nothing to register')
    return out, delx * (image.shape[-1] / height)


def _check_ct(subject):
    """Refuse a subject that breaks the conventions; returns the half diagonal of the volume in mm."""
    torch = _require('torch')
    if getattr(subject, 'orientation', None) != 'AP':
        raise ValueError("the subject must come from diffdrr.data.read(..., orientation='AP')")
    affine = torch.as_tensor(subject.density.affine, dtype=torch.float64)[:3, :3]
    spacing = torch.diagonal(affine)
    if not torch.allclose(affine, torch.diag(spacing), atol=1e-5):
        raise ValueError('the CT affine must be axis-aligned (no oblique or swapped axes): resample the volume first')
    if float(spacing.abs().max() - spacing.abs().min()) >= 1e-3:
        raise ValueError(f'CT voxels must be isotropic, got {[round(float(s), 4) for s in spacing.abs()]} mm: resample the volume first')
    if max(abs(float(c)) for c in subject.volume.get_center()) > .01:
        raise ValueError('the centre of the volume must be the world origin: read the CT with center_volume=True')
    volume = subject.volume.data
    if not torch.allclose(_require('diffdrr.data').transform_hu_to_density(volume, 1.0), subject.density.data.float(), atol=1e-4):
        raise ValueError('the density of the subject is not that of its CT (bone_attenuation_multiplier, labels or an edit)')
    if float(volume.min()) > -200:
        warnings.warn('the CT has no value below -200: is it in Hounsfield units?', stacklevel=3)
    return .5 * float((torch.tensor(volume.shape[-3:]) * spacing.abs()).norm())


def _check_aim(pose, sdd, radius, name):
    """Catch inverted poses, metres and wrong frames: the CT centre lies between source and detector, near the central ray."""
    source, ray = pose[:3, 3], -pose[:3, 1]
    depth = -float(source @ ray)
    miss = float((source + depth * ray).norm())
    if not (.1 * sdd < depth < sdd and miss < radius):
        raise ValueError(f'{name} does not look at the CT: its centre is {depth:.0f} mm along the central ray (expected between {.1 * sdd:.0f} and '
                         f'{sdd:.0f}) and {miss:.0f} mm beside it. Poses are camera-to-world, in mm, with the CT centre as origin')


def _check_angle(pose_a, pose_b):
    angle = math.degrees(math.acos(max(-1., min(1., float(pose_a[:3, 1] @ pose_b[:3, 1])))))
    if min(angle, 180 - angle) < 5:
        warnings.warn(f'the two views have almost the same direction ({angle:.1f} degrees apart): the depth is poorly determined', stacklevel=3)


def _load_ct(subject_or_path):
    """The CT as a DiffDRR subject (for PoU-FVR) and as a NanoDRR subject."""
    torch = _require('torch')
    data = _require('diffdrr.data')
    nano = _require('nanodrr.data')
    if isinstance(subject_or_path, (str, Path)):
        path = Path(subject_or_path)
        if not path.is_file():
            raise ValueError(f'no CT file at {path}')
        subject = data.read(str(path), orientation='AP')
        ct = nano.Subject.from_filepath(str(path))
    else:
        subject = subject_or_path
        _check_ct(subject)
        tio = _require('torchio')
        ct = nano.Subject.from_images(tio.ScalarImage(tensor=subject.volume.data, affine=subject.volume.affine))
    return subject, ct


def register_two_views(subject_or_path, view_a, view_b, initial_pose, *, search='full', device=None, height=256):
    """Estimate view A's camera pose from two calibrated X-rays.

    Args:
        subject_or_path: CT in Hounsfield units, as a file (any format torchio reads) or a subject from
            ``diffdrr.data.read(..., orientation='AP')``. Voxels must be isotropic and the affine axis-aligned.
        view_a, view_b: ``CameraView``s with a known relative pose.
        initial_pose: rough 4x4 pose of view A in the CT world frame (see "Reach of the search" above).
        search: ``'full'`` (the paper's search) or ``'short'`` (fewer candidates and updates; tested on the
            pelvis only).
        device: default: CUDA when available, else CPU (slow). Triton is used on CUDA when installed. The
            Fourier volumes have half precision on CUDA, so results differ slightly from the CPU's.
        height: working resolution in pixels (the paper's value is 256); both images are resampled to it.

    Returns:
        ``RegistrationResult``.
    """
    torch = _require('torch')
    S = _settings(search)
    if isinstance(height, bool) or not isinstance(height, Integral) or height < 32:
        raise ValueError(f'height must be a whole number of at least 32 pixels, got {height!r}')
    if not isinstance(view_a, CameraView) or not isinstance(view_b, CameraView):
        raise ValueError('view_a and view_b must be CameraView objects')
    initial, height = _rigid(initial_pose, 'initial_pose'), int(height)
    device = torch.device(device if device is not None else ('cuda' if torch.cuda.is_available() else 'cpu'))
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise ValueError('CUDA is not available')
    _require('diffdrr.drr')
    _require('nanodrr')
    with torch.inference_mode(False), torch.enable_grad():  # the search optimises, whatever mode the caller is in
        return _register(subject_or_path, view_a, view_b, initial, S, device, height)


def _register(subject_or_path, view_a, view_b, initial, S, device, height):
    import torch
    from diffdrr import pose as pose_module
    from diffdrr.drr import DRR
    from . import _pose_search as steps
    from .cone_beam_fvr import PerspectiveSlabFVR

    seconds = {}
    clock = [time.perf_counter()]

    def lap(name):
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
        now = time.perf_counter()
        seconds[name], clock[0] = now - clock[0], now

    subject, ct = _load_ct(subject_or_path)
    radius = _check_ct(subject)
    relative = torch.linalg.inv(view_a.pose) @ view_b.pose
    _check_aim(initial, view_a.sdd, radius, 'initial_pose (view A)')
    _check_aim(initial @ relative, view_b.sdd, radius, 'view B, placed relative to initial_pose,')
    _check_angle(view_a.pose, view_b.pose)
    ct = ct.to(dtype=torch.float32, device=device)
    half = height // S['sds']['height_div']

    def camera(view, size):
        image, delx = _resize(view.image, view.delx, size)
        drr = DRR(subject, sdd=view.sdd, height=size, delx=delx, x0=view.x0, y0=view.y0).to(device)
        return image.to(device), drr, dict(sdd=view.sdd, delx=delx, x0=view.x0, y0=view.y0, H=size)

    xA, drrA, intrA = camera(view_a, height)
    xB, drrB, intrB = camera(view_b, height)
    canonical = torch.tensor(S['canonical_poses'], device=device, dtype=torch.float32)
    canonical = pose_module.convert(canonical[:, :3], canonical[:, 3:], parameterization='euler_angles', convention='ZYX')
    canonA, canonB = (pose_module.RigidTransform(canonical.matrix[i:i + 1]) for i in (0, 1))
    nanoA, nanoB, iso, ncc = steps.calibrate_nanodrr_pair(ct, drrA, canonA, intrA, drrB, canonB, intrB,
                                                          min_ncc=S['calibration_min_ncc'])
    pou = PerspectiveSlabFVR.from_diffdrr_subject(subject, grid_blocks=S['screen_grid'], block_res=S['block_res'],
                                                  pad_mult=S['padding'], use_triton=True).to(device)
    if device.type == 'cuda':
        pou.to_precision(torch.bfloat16)
    latA, latB = pou.cache_diffdrr_geometry(drrA, height), pou.cache_diffdrr_geometry(drrB, height)
    xA_s, drr_s, _ = camera(view_a, half)
    latA_s = pou.cache_diffdrr_geometry(drr_s, half)
    xB_s, drr_s, _ = camera(view_b, half)
    latB_s = pou.cache_diffdrr_geometry(drr_s, half)
    del drrA, drrB, drr_s

    centre = initial.to(device)[None]
    centre_b = centre @ relative.to(device)

    def search_render(theta):
        dT = steps.se3_exp(theta)
        return pou._forward_from_lattice(dT @ centre, latA_s), pou._forward_from_lattice(dT @ centre_b, latB_s)

    def screen_render(dT):
        return pou._forward_from_lattice(dT @ centre, latA), pou._forward_from_lattice(dT @ centre_b, latB)

    def refine_render(dT):
        return (nanoA(ct, steps.pose_to_nano_rt(dT @ centre, iso), n_samples=S['nano_samples'], backend='auto'),
                nanoB(ct, steps.pose_to_nano_rt(dT @ centre_b, iso), n_samples=S['nano_samples'], backend='auto'))
    lap('setup')

    sds = S['sds']
    pool = steps.spectral_pool(
        search_render, (xA_s, xB_s), lambda ims: steps.biplanar_edge_loss(ims[0], ims[1], xA_s, xB_s),
        steps.rotation_grid(sds['rotation_deg'], sds['step_deg'], device=device), (0.0,), peaks=sds['peaks'],
        keep=sds['keep'], chunk=sds['chunk'], delta_mm=sds['delta_mm'], rot_tol=math.radians(sds['rot_tol_deg']),
        trans_tol_mm=sds['trans_tol_mm'], translation_iters=sds['translation_iters'])
    lap('spectral_search')
    screened, _ = steps.screen_chunked(
        lambda chunk, k: steps.optimize_topk(screen_render, chunk, xA, xB, S['screen_steps'], top_k=k,
                                             lr_rot=S['lr_rotation'], lr_trans=S['lr_translation']),
        pool.theta[:S['candidates']], top_k=S['screen_pool'], chunk=S['screen_chunk'])
    lap('screen')
    survivors = S['schedule'][0][0]
    theta, losses = steps.budgeted_polish(refine_render, screened[:survivors], xA, xB, S['schedule'],
                                          lr_rot=S['polish_lr_rotation'], lr_trans=S['polish_lr_translation'])
    pose = (steps.se3_exp(theta[:1]) @ centre)[0].detach().cpu()
    loss = float(losses[0])
    lap('refinement')
    if not (math.isfinite(loss) and bool(torch.isfinite(pose).all())):
        raise RuntimeError('registration produced a non-finite pose or loss')
    if loss > POOR_LOSS:
        warnings.warn(f'the images still differ after the registration (loss {loss:.2f}; good ones ended below {POOR_LOSS}): check the '
                      'starting pose and whether the X-rays are line integrals in the right left-right order', stacklevel=3)
    counts = dict(spectral=len(pool.theta), screened=min(len(pool.theta), S['candidates']),
                  refined=min(len(screened), survivors), spectral_renders=pool.renders)
    return RegistrationResult(pose=pose, pose_b=pose @ relative, loss=loss, seconds=seconds, candidates=counts, calibration_ncc=float(ncc))
