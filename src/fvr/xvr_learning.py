"""
Two-Basis Contrast-Decomposed PoU-FVR for XVR Pose-Regression Learning.

Solves the contrast-augmentation caching obstacle in patient-specific XVR training:
The unnormalized HU transfer is affine in the bone
attenuation multiplier `c >= 1.0`:

    density(x; c) = (B0(x) + c * B1(x)) / V_max(c),

where B0 and B1 are contrast-independent 3D fields precomputed once per patient CT.
Linearity of the 3D FFT lets two cached slab spectra (F0, F1) preserve the exact density contrast rule
within approximate Fourier rendering for `c ~ Uniform(1.0, 10.0)` with zero per-step 3D FFTs
and full differentiability with respect to SE(3) camera poses.

All code paths are device-agnostic (CPU and CUDA; no hardcoded `.cuda()` calls).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .cone_beam_fvr import PerspectiveSlabFVR, _make_pou_1d, _sinc2_precomp_1d
from .triton_slice import fourier_slice_3d, pou_pinhole_warp_sum


@dataclass
class ContrastBasisStats:
    """Scalar normalization metadata for exact HU-to-density two-basis reconstruction."""

    soft_min: float
    max_soft: float
    max_bone_hu: float
    has_bone: bool

    def v_max(self, contrast: float) -> float:
        c = float(contrast)
        if c < 1.0:
            raise ValueError(f"contrast multiplier must be >= 1.0 (got {c})")
        if not self.has_bone:
            return self.max_soft
        return max(self.max_soft, c * self.max_bone_hu - self.soft_min)


def decompose_hu_density_bases(
    vol_hu: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, ContrastBasisStats]:
    """
    Decompose a 3D CT Hounsfield-unit volume into two contrast-independent basis
    volumes ``(B0, B1)`` such that for every ``c >= 1.0``:

        transform_hu_to_density(vol_hu, c) == (B0 + c * B1) / stats.v_max(c).
    """
    vol = vol_hu.detach().to(dtype=torch.float32)
    soft_mask = (vol > -800.0) & (vol <= 350.0)
    bone_mask = vol > 350.0
    if not bool(soft_mask.any()):
        raise ValueError("Volume has no soft-tissue voxels (-800 < HU <= 350)")

    soft_min = float(vol[soft_mask].min().item())
    b0 = torch.zeros_like(vol)
    b0[soft_mask] = vol[soft_mask] - soft_min
    b0[bone_mask] = -soft_min

    b1 = torch.zeros_like(vol)
    has_bone = bool(bone_mask.any())
    if has_bone:
        b1[bone_mask] = vol[bone_mask]
        max_bone_hu = float(vol[bone_mask].max().item())
    else:
        max_bone_hu = 0.0

    max_soft = float(b0[soft_mask].max().item())
    if max_soft <= 0.0 and not has_bone:
        raise ValueError("Degenerate constant volume cannot be normalized")

    stats = ContrastBasisStats(
        soft_min=soft_min,
        max_soft=max_soft,
        max_bone_hu=max_bone_hu,
        has_bone=has_bone,
    )
    return b0, b1, stats


class ContrastDecomposedPoUFVR(nn.Module):
    """
    Differentiable PoU-FVR caching two aligned 3D Fourier bases (B0, B1) for exact
    per-step contrast augmentation in XVR pose-regression training.
    """

    def __init__(
        self,
        b0_world: torch.Tensor,
        b1_world: torch.Tensor,
        stats: ContrastBasisStats,
        vox_mm: Union[float, Tuple[float, float, float]] = 1.0,
        origin_world_mm: Tuple[float, float, float] = (0.0, 0.0, 0.0),
        axis_signs: Tuple[float, float, float] = (1.0, 1.0, 1.0),
        grid_blocks: Tuple[int, int, int] = (2, 2, 2),
        block_res: int = 64,
        pad_mult: int = 2,
        overlap: float = 0.25,
        energy_thresh: float = 1e-3,
        dtype: torch.dtype = torch.float32,
        use_triton: bool = True,
        build_device: Optional[Union[str, torch.device]] = None,
    ):
        """``build_device``: as in ``PerspectiveSlabFVR``. None transforms all blocks in one batch on the host; a device
        transforms one block at a time there, straight into ``dtype`` storage, and every buffer ends up on it."""
        super().__init__()
        self.stats = stats
        self.use_triton = bool(use_triton)
        self._diffdrr_geom_cache: Dict[Tuple, Tuple[torch.Tensor, ...]] = {}

        dev = torch.device("cpu" if build_device is None else build_device)
        v0 = b0_world.detach().float().to(dev)
        v1 = b1_world.detach().float().to(dev)
        if v0.ndim != 3 or v1.shape != v0.shape:
            raise ValueError(f"Expected matching 3D basis volumes, got {tuple(v0.shape)} and {tuple(v1.shape)}")
        n0, n1, n2 = v0.shape

        if isinstance(vox_mm, (tuple, list)):
            sp = tuple(float(x) for x in vox_mm)
            if not (abs(sp[0] - sp[1]) < 1e-3 and abs(sp[1] - sp[2]) < 1e-3):
                raise ValueError(f"Volume spacing must be isotropic (got {sp})")
            self.vox_mm = sp[0]
        else:
            self.vox_mm = float(vox_mm)

        self.block_res = int(block_res)
        self.pad_mult = int(pad_mult)
        self.P = self.block_res * self.pad_mult

        k0, k1, k2 = grid_blocks
        w0_list, s0 = _make_pou_1d(n0, k0, overlap)
        w1_list, s1 = _make_pou_1d(n1, k1, overlap)
        w2_list, s2 = _make_pou_1d(n2, k2, overlap)
        w0_list, w1_list, w2_list = ([w.to(dev) for w in axis] for axis in (w0_list, w1_list, w2_list))

        ov0 = max(2, int(round(s0 * overlap))) if k0 > 1 else 0
        ov1 = max(2, int(round(s1 * overlap))) if k1 > 1 else 0
        ov2 = max(2, int(round(s2 * overlap))) if k2 > 1 else 0

        m0 = int(np.ceil(s0 + 2 * ov0))
        m1 = int(np.ceil(s1 + 2 * ov1))
        m2 = int(np.ceil(s2 + 2 * ov2))
        M = max(m0, m1, m2) + (1 if max(k0, k1, k2) > 1 else 0)
        self.ds_block = (M * self.vox_mm) / float(self.block_res)

        w_sinc = _sinc2_precomp_1d(self.block_res, self.P)
        w3 = (w_sinc[:, None, None] * w_sinc[None, :, None] * w_sinc[None, None, :]).to(dev)

        pad_b = (self.P - self.block_res) // 2
        half_vox_mm = ((self.P // 2) - (pad_b + (self.block_res - 1) * 0.5)) * self.ds_block

        blocks0, blocks1, centers = [], [], []
        for w0 in w0_list:
            nz0 = torch.nonzero(w0 > 1e-6).squeeze(-1)
            a0, b0_idx = int(nz0[0]), int(nz0[-1]) + 1
            for w1 in w1_list:
                nz1 = torch.nonzero(w1 > 1e-6).squeeze(-1)
                a1, b1_idx = int(nz1[0]), int(nz1[-1]) + 1
                for w2 in w2_list:
                    nz2 = torch.nonzero(w2 > 1e-6).squeeze(-1)
                    a2, b2_idx = int(nz2[0]), int(nz2[-1]) + 1

                    win = w0[a0:b0_idx, None, None] * w1[None, a1:b1_idx, None] * w2[None, None, a2:b2_idx]
                    sub0 = v0[a0:b0_idx, a1:b1_idx, a2:b2_idx] * win
                    sub1 = v1[a0:b0_idx, a1:b1_idx, a2:b2_idx] * win
                    if float(sub0.abs().sum() + sub1.abs().sum()) <= energy_thresh:
                        continue

                    l0, l1, l2 = sub0.shape
                    m_0, m_1, m_2 = (M - l0) // 2, (M - l1) // 2, (M - l2) // 2
                    pad_spec = (m_2, M - l2 - m_2, m_1, M - l1 - m_1, m_0, M - l0 - m_0)
                    c0_idx = a0 + (M - 1) * 0.5 - m_0
                    c1_idx = a1 + (M - 1) * 0.5 - m_1
                    c2_idx = a2 + (M - 1) * 0.5 - m_2
                    wc0 = origin_world_mm[0] + axis_signs[0] * c0_idx * self.vox_mm + axis_signs[0] * half_vox_mm
                    wc1 = origin_world_mm[1] + axis_signs[1] * c1_idx * self.vox_mm + axis_signs[1] * half_vox_mm
                    wc2 = origin_world_mm[2] + axis_signs[2] * c2_idx * self.vox_mm + axis_signs[2] * half_vox_mm

                    for sub, target_list in ((sub0, blocks0), (sub1, blocks1)):
                        cube = F.pad(sub, pad_spec)
                        if M != self.block_res:
                            cube_r = (
                                F.interpolate(
                                    cube[None, None],
                                    size=(self.block_res, self.block_res, self.block_res),
                                    mode="trilinear",
                                    align_corners=False,
                                ).squeeze()
                                * self.ds_block
                            )
                        else:
                            cube_r = cube * self.ds_block
                        target_list.append(cube_r * w3)
                    centers.append([wc0, wc1, wc2])

        if not blocks0:
            raise ValueError("Input basis volumes contain no non-zero mass above threshold")

        self.B = len(blocks0)

        def padded(cube):
            return F.pad(cube, (pad_b, self.P - self.block_res - pad_b) * 3)

        def spectrum(x):
            dims = (-3, -2, -1)
            return torch.fft.fftshift(torch.fft.fftn(torch.fft.ifftshift(x, dim=dims), dim=dims), dim=dims)

        for name, blks in (("F_blk_ri_0", blocks0), ("F_blk_ri_1", blocks1)):
            if build_device is None:
                F_blk = spectrum(torch.stack([padded(b) for b in blks], dim=0))
                F_ri = torch.stack([F_blk.real, F_blk.imag], dim=1).to(dtype=dtype)
            else:
                F_ri = torch.empty((self.B, 2, self.P, self.P, self.P), dtype=dtype, device=dev)
                for i, b in enumerate(blks):
                    f = spectrum(padded(b))
                    F_ri[i, 0], F_ri[i, 1] = f.real, f.imag
            self.register_buffer(name, F_ri)

        self.register_buffer("centers", torch.tensor(centers, dtype=torch.float32, device=dev))
        freqs = torch.fft.fftshift(torch.fft.fftfreq(self.P, d=self.ds_block)).to(dev)
        fy, fx = torch.meshgrid(freqs, freqs, indexing="ij")
        self.register_buffer("FX_flat", fx.reshape(-1).contiguous())
        self.register_buffer("FY_flat", fy.reshape(-1).contiguous())

    @classmethod
    def from_diffdrr_subject(
        cls,
        subject,
        grid_blocks: Tuple[int, int, int] = (2, 2, 2),
        block_res: int = 64,
        pad_mult: int = 2,
        overlap: float = 0.25,
        dtype: torch.dtype = torch.float32,
        use_triton: bool = True,
        build_device: Optional[Union[str, torch.device]] = None,
    ) -> "ContrastDecomposedPoUFVR":
        """Build two-basis PoU-FVR directly from a DiffDRR Subject's HU volume."""
        vol_hu = subject.volume.data.squeeze(0).float()
        if build_device is not None:
            vol_hu = vol_hu.to(build_device)
        b0, b1, stats = decompose_hu_density_bases(vol_hu)
        aff = subject.density.affine
        flip_dims = [i for i in range(3) if float(aff[i, i]) < 0]
        b0_world = b0.flip(flip_dims) if flip_dims else b0
        b1_world = b1.flip(flip_dims) if flip_dims else b1
        shape = b0_world.shape
        sp = tuple(abs(float(aff[i, i])) for i in range(3))
        origin = tuple(
            (-(shape[i] - 1) * sp[i] + float(aff[i, 3])) if float(aff[i, i]) < 0 else float(aff[i, 3])
            for i in range(3)
        )
        return cls(
            b0_world,
            b1_world,
            stats,
            vox_mm=sp,
            origin_world_mm=origin,
            axis_signs=(1.0, 1.0, 1.0),
            grid_blocks=grid_blocks,
            block_res=block_res,
            pad_mult=pad_mult,
            overlap=overlap,
            energy_thresh=1e-4,
            dtype=dtype,
            use_triton=use_triton,
            build_device=build_device,
        )

    def to_precision(self, dtype: torch.dtype) -> "ContrastDecomposedPoUFVR":
        self.F_blk_ri_0 = self.F_blk_ri_0.to(dtype=dtype)
        self.F_blk_ri_1 = self.F_blk_ri_1.to(dtype=dtype)
        return self

    def cache_diffdrr_geometry(self, drr_mod, out_res: Union[int, Tuple[int, int]]) -> Tuple[torch.Tensor, ...]:
        """Cache SE(3)-invariant detector lattice for a DiffDRR DRR module (square or rectangular)."""
        if isinstance(out_res, (tuple, list)):
            out_h, out_w = int(out_res[0]), int(out_res[1])
        else:
            out_h = out_w = int(out_res)
        det = drr_mod.detector
        device = self.centers.device
        key = (
            float(det.sdd), out_h, out_w, int(det.height), int(det.width),
            float(det.delx), float(det.dely), float(det.x0), float(det.y0),
            bool(getattr(det, "reverse_x_axis", False)), str(device),
        )
        cached = self._diffdrr_geom_cache.get(key)
        if cached is not None:
            return cached

        from diffdrr.pose import RigidTransform

        ident = RigidTransform(torch.eye(4, device=device, dtype=torch.float32).unsqueeze(0))
        with torch.no_grad():
            src0, trg0 = det(ident, calibration=None)
            src0 = src0.squeeze(0).squeeze(0).to(device=device, dtype=torch.float32)
            trg0 = trg0.squeeze(0).view(out_h, out_w, 3).to(device=device, dtype=torch.float32)
            u0, v0, n0 = PerspectiveSlabFVR._extract_detector_basis(src0.unsqueeze(0), trg0.unsqueeze(0))
            u0s, v0s, n0s = u0.squeeze(0), v0.squeeze(0), n0.squeeze(0)
            ray_cache = PerspectiveSlabFVR._make_ray_cache(src0, trg0, u0s, v0s, n0s)
            cached = (src0, trg0, u0s, v0s, n0s, *ray_cache)
        self._diffdrr_geom_cache[key] = cached
        return cached

    def forward_from_lattice(
        self,
        pose_mats: torch.Tensor,
        lattice: Tuple[torch.Tensor, ...],
        contrast: float = 1.0,
    ) -> torch.Tensor:
        """
        Differentiably render ``(B, 1, H, W)`` DRRs at exact bone contrast multiplier ``contrast``.
        Combines the two cached Fourier bases linearly with zero 3D FFTs.
        """
        c = float(contrast)
        inv_vmax = 1.0 / self.stats.v_max(c)
        # Linear combination in Fourier space (1 O(B*P^3) elementwise op, ~0.4 ms on GPU)
        F_comb = (self.F_blk_ri_0.float() + c * self.F_blk_ri_1.float()).mul_(inv_vmax)
        if self.F_blk_ri_0.dtype != torch.float32:
            F_comb = F_comb.to(dtype=self.F_blk_ri_0.dtype)

        src0, _, u0, v0, n0 = lattice[:5]
        rx_hw, ry_hw, inv_cos_hw, rx_flat, ry_flat, ic_flat = lattice[5:11]
        R = pose_mats[:, :3, :3]
        t = pose_mats[:, :3, 3]
        srcs = torch.einsum("nij,j->ni", R, src0) + t
        u_det = torch.einsum("nij,j->ni", R, u0)
        v_det = torch.einsum("nij,j->ni", R, v0)
        n_0 = torch.einsum("nij,j->ni", R, n0)

        N_pose = u_det.shape[0]
        B_blk = self.B
        P = self.P
        vox_scale = float(P) * self.ds_block
        u_xyz = u_det.flip(-1) * vox_scale
        v_xyz = v_det.flip(-1) * vox_scale
        c_vox = float(P // 2)
        s_ri = fourier_slice_3d(
            F_comb,
            u_xyz,
            v_xyz,
            self.FX_flat,
            self.FY_flat,
            (c_vox, c_vox, c_vox),
            use_triton=self.use_triton,
        )
        if s_ri.dtype in (torch.float16, torch.bfloat16):
            s_ri = s_ri.float()
        s_ri = s_ri.view(B_blk, N_pose, 2, P, P)
        slices = torch.complex(s_ri[:, :, 0], s_ri[:, :, 1])
        imgs = torch.fft.fftshift(
            torch.fft.ifft2(torch.fft.ifftshift(slices, dim=(-2, -1)), dim=(-2, -1)),
            dim=(-2, -1),
        ).real

        diff_c = self.centers.view(B_blk, 1, 3) - srcs.view(1, N_pose, 3)
        d_b_parallel = (diff_c * n_0.view(1, N_pose, 3)).sum(dim=-1)
        cu = (diff_c * u_det.view(1, N_pose, 3)).sum(dim=-1)
        cv = (diff_c * v_det.view(1, N_pose, 3)).sum(dim=-1)

        out = pou_pinhole_warp_sum(
            imgs,
            d_b_parallel,
            cu,
            cv,
            rx_hw,
            ry_hw,
            inv_cos_hw,
            rx_flat,
            ry_flat,
            ic_flat,
            1.0 / self.ds_block,
            float(P // 2),
            use_triton=self.use_triton,
        )
        return out.unsqueeze(1)

    def forward_diffdrr(self, drr_mod, pose, out_res: int, contrast: float = 1.0) -> torch.Tensor:
        mat = pose.matrix
        if mat.ndim == 2:
            mat = mat.unsqueeze(0)
        lattice = self.cache_diffdrr_geometry(drr_mod, out_res)
        return self.forward_from_lattice(mat, lattice, contrast=contrast)


def _make_voxel_to_grid(shape: Tuple[int, ...], device: torch.device, dtype: torch.dtype):
    from diffdrr.pose import RigidTransform

    *_, D, H, W = shape
    size = torch.tensor([W, H, D], dtype=torch.float32, device=device)
    mat = torch.eye(4, dtype=dtype, device=device)
    mat[:3, :3] = torch.diag(2.0 / size)
    mat[:3, 3] = 1.0 / size - 1.0
    return RigidTransform(mat)


def render_xvr_spatial(
    drr,
    density: torch.Tensor,
    seg: Optional[torch.Tensor],
    pose,
    n_samples: int = 500,
    img_threshold: float = 0.10,
    mask_threshold: float = 0.05,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Device-agnostic reproduction of XVR's `Trainer.render_samples` (pinned commit
    e5d135ca1aa3deb8eb4989dbbbd12d8277128b6c), supporting both CPU and CUDA.
    """
    device = pose.matrix.device
    dtype = pose.matrix.dtype
    vol_perm = density.permute(2, 1, 0)
    voxel2grid = _make_voxel_to_grid(vol_perm.shape, device=device, dtype=dtype)
    world2grid = drr.affine_inverse.to(device).compose(voxel2grid)
    cam2grid = drr.detector.reorient.to(device).compose(pose).compose(world2grid)

    src = drr.detector.source.clone().to(device=device, dtype=dtype)
    tgt = drr.detector.calibration(drr.detector.target.clone()).to(device=device, dtype=dtype)
    step_size = (tgt - src).norm(dim=-1) / float(n_samples - 1)

    src_, tgt_ = cam2grid(src), cam2grid(tgt)
    t = torch.linspace(0.0, 1.0, n_samples, device=device, dtype=src_.dtype)
    pts = torch.lerp(
        src_[:, None, :, None],
        tgt_[:, None, :, None],
        t[None, :, None, None, None],
    )
    B = pts.shape[0]

    img = F.grid_sample(
        vol_perm[None, None].to(device=device, dtype=dtype).expand(B, -1, -1, -1, -1),
        pts,
        mode="bilinear",
        align_corners=False,
    )[:, 0, ..., 0]
    img = img * step_size[:, None, :]

    if seg is not None:
        seg_perm = seg.permute(2, 1, 0)
        idx = F.grid_sample(
            seg_perm[None, None].to(device=device, dtype=dtype).expand(B, -1, -1, -1, -1),
            pts,
            mode="nearest",
            align_corners=False,
        )[:, 0, ..., 0].long()
        C = int(seg.max().item() + 1)
        idx = idx.clamp(0, C - 1)
    else:
        idx = torch.zeros_like(img, dtype=torch.long)
        C = 1

    out = torch.zeros(B, C, idx.shape[-1], device=device, dtype=img.dtype)
    out.scatter_add_(1, idx, img)
    img = out.reshape(B, C, drr.detector.height, drr.detector.width)

    mask = img > 0
    img = img.sum(dim=1, keepdim=True)
    if mask.shape[1] == 1:
        keep = mask.to(img.dtype).flatten(1).mean(1) > img_threshold
    else:
        keep = mask[:, 1:].sum(dim=1, keepdim=True)
        keep = (keep > 0).to(img.dtype).flatten(1).mean(1) > mask_threshold
    return img, mask, keep


def _se3_exp_single(theta_6: torch.Tensor) -> torch.Tensor:
    """Differentiable SE(3) exponential map from (6,) [rx, ry, rz, tx, ty, tz] to (1, 4, 4)."""
    rot = theta_6[:3]
    trans = theta_6[3:6]
    zero = torch.zeros((), device=theta_6.device, dtype=theta_6.dtype)
    skew = torch.stack([
        torch.stack([zero, -rot[2], rot[1]]),
        torch.stack([rot[2], zero, -rot[0]]),
        torch.stack([-rot[1], rot[0], zero]),
    ])
    R = torch.matrix_exp(skew)
    T = torch.eye(4, device=theta_6.device, dtype=theta_6.dtype)
    T = T.clone()
    T[:3, :3] = R
    T[:3, 3] = trans
    return T.unsqueeze(0)


def verify_pose_derivatives(
    render_fn,
    base_pose_mat: torch.Tensor,
    target_img: torch.Tensor,
    loss_fn,
    eps_rot: float = 1e-3,
    eps_trans: float = 1e-1,
) -> Dict[str, object]:
    """
    Verify all 6 pose derivatives (rx, ry, rz, tx, ty, tz) of `loss_fn(render_fn(exp(theta) @ base), target)`
    against central finite differences.
    """
    theta = torch.zeros(6, device=base_pose_mat.device, dtype=torch.float32, requires_grad=True)
    pred = render_fn(_se3_exp_single(theta) @ base_pose_mat)
    loss = loss_fn(pred, target_img)
    loss.backward()
    grad_auto = theta.grad.detach().cpu().numpy().astype(np.float64)

    grad_fd = np.zeros(6, dtype=np.float64)
    with torch.no_grad():
        for i in range(6):
            eps = eps_rot if i < 3 else eps_trans
            tp = torch.zeros(6, device=base_pose_mat.device, dtype=torch.float32)
            tm = torch.zeros(6, device=base_pose_mat.device, dtype=torch.float32)
            tp[i] = eps
            tm[i] = -eps
            lp = float(loss_fn(render_fn(_se3_exp_single(tp) @ base_pose_mat), target_img).item())
            lm = float(loss_fn(render_fn(_se3_exp_single(tm) @ base_pose_mat), target_img).item())
            grad_fd[i] = (lp - lm) / (2.0 * eps)

    rel_err = np.abs(grad_auto - grad_fd) / np.maximum(np.abs(grad_fd), 1e-6)
    cos_sim = float(
        np.dot(grad_auto, grad_fd) / (np.linalg.norm(grad_auto) * np.linalg.norm(grad_fd) + 1e-12)
    )
    return {
        "grad_autograd": grad_auto.tolist(),
        "grad_finite_diff": grad_fd.tolist(),
        "relative_errors": rel_err.tolist(),
        "max_relative_error": float(rel_err.max()),
        "cosine_similarity": cos_sim,
    }


def compare_gradient_directions(
    fourier_render_fn,
    spatial_render_fn,
    base_pose_mat: torch.Tensor,
    target_img: torch.Tensor,
    loss_fn,
) -> Dict[str, object]:
    """Compare 6-DoF loss gradient direction between Fourier and exact spatial renderers."""
    grads = {}
    for name, fn in (("fourier", fourier_render_fn), ("spatial", spatial_render_fn)):
        theta = torch.zeros(6, device=base_pose_mat.device, dtype=torch.float32, requires_grad=True)
        loss = loss_fn(fn(_se3_exp_single(theta) @ base_pose_mat), target_img)
        loss.backward()
        grads[name] = theta.grad.detach().cpu().numpy().astype(np.float64)

    gf, gs = grads["fourier"], grads["spatial"]
    cos_full = float(np.dot(gf, gs) / (np.linalg.norm(gf) * np.linalg.norm(gs) + 1e-12))
    cos_rot = float(np.dot(gf[:3], gs[:3]) / (np.linalg.norm(gf[:3]) * np.linalg.norm(gs[:3]) + 1e-12))
    cos_trans = float(np.dot(gf[3:], gs[3:]) / (np.linalg.norm(gf[3:]) * np.linalg.norm(gs[3:]) + 1e-12))
    return {
        "grad_fourier": gf.tolist(),
        "grad_spatial": gs.tolist(),
        "cosine_full_6dof": cos_full,
        "cosine_rotation": cos_rot,
        "cosine_translation": cos_trans,
    }
