"""
Phase 3 Screening Arms (Geometric EDT vs 2D Spectral Shift-Marginalized FFT)
for Rigid 3D Liver-Model to 2D Laparoscopic Curve Registration.

Both screens consume identical SE(3) candidate pools and hand off top-K ranked
poses to the same `optimize_rigid_curve_baseline` refinement stage.
"""

from typing import Dict, List, Optional, Tuple
import math
import time

import numpy as np
import torch
import torch.nn.functional as F

from .endoscopy_rigid import (
    LaparoscopeIntrinsics,
    _mesh_edge_face_adjacency,
    _rasterize_polyline_mask,
    build_target_distance_fields,
    project_points,
    score_poses_geometric_edt,
    so3_exp,
)


def _estimate_ligament_centroid_shift(
    cand_poses: np.ndarray,
    ligament_3d: np.ndarray,
    target_curves_fullpx: Dict[str, np.ndarray],
    target_visibility: Optional[Dict[str, np.ndarray]],
    intrinsics: LaparoscopeIntrinsics,
) -> np.ndarray:
    """
    Shift each candidate pose's (tx, ty) to align projected 3D ligament centroid with
    observed 2D ligament centroid when >= 3 ligament points are visible (P2ILF Team NCT heuristic).
    """
    shifted = np.asarray(cand_poses, dtype=np.float32).copy()
    lig_2d_all = target_curves_fullpx.get("ligament")
    if lig_2d_all is None or len(lig_2d_all) == 0:
        return shifted
    if target_visibility is not None and "ligament" in target_visibility:
        vis = np.asarray(target_visibility["ligament"], dtype=bool)
        if int(vis.sum()) < 3:
            return shifted
        lig_2d = lig_2d_all[vis]
    else:
        lig_2d = lig_2d_all
    if len(lig_2d) < 3:
        return shifted

    target_uv = lig_2d.mean(axis=0) * float(intrinsics.scale)
    lig_t = torch.from_numpy(ligament_3d).float()
    poses_t = torch.from_numpy(shifted).float()
    with torch.no_grad():
        uv_cand, z_cand = project_points(lig_t, poses_t, intrinsics, allow_behind_camera=True)
        cand_mean_uv = uv_cand.mean(dim=1).numpy()
        cand_mean_z = z_cand.mean(dim=1).clamp_min(40.0).numpy()

    s = float(intrinsics.scale)
    du = target_uv[0] - cand_mean_uv[:, 0]
    dv = target_uv[1] - cand_mean_uv[:, 1]
    shifted[:, 3] += du * cand_mean_z / (s * intrinsics.fx)
    shifted[:, 4] += dv * cand_mean_z / (s * intrinsics.fy)
    return shifted


def screen_candidates_geometric_edt(
    candidate_poses: np.ndarray,
    vertices: np.ndarray,
    faces: np.ndarray,
    ridge_3d: np.ndarray,
    ligament_3d: np.ndarray,
    target_curves_fullpx: Dict[str, np.ndarray],
    target_visibility: Optional[Dict[str, np.ndarray]],
    target_silhouette_uv_fullpx: np.ndarray,
    intrinsics: LaparoscopeIntrinsics,
    top_k: int = 4,
    use_ligament_centroid_shift: bool = True,
    apply_distortion: bool = False,
    weights: Tuple[float, float, float] = (5.0, 1.0, 0.5),
) -> Dict[str, object]:
    """
    Arm B: Fast geometric candidate screen (optional ligament-centroid shift +
    precomputed 2D EDT lookup on projected curves and normal-culled silhouette).
    """
    cands = np.asarray(candidate_poses, dtype=np.float32)
    if cands.ndim != 2 or cands.shape[1] != 6:
        raise ValueError("candidate_poses must have shape (B, 6)")
    k = max(1, min(int(top_k), len(cands)))

    t_prep0 = time.perf_counter()
    _, fields = build_target_distance_fields(
        target_curves_fullpx, target_visibility, target_silhouette_uv_fullpx, intrinsics
    )
    prep_time_s = time.perf_counter() - t_prep0

    t_scr0 = time.perf_counter()
    aligned = (
        _estimate_ligament_centroid_shift(
            cands, ligament_3d, target_curves_fullpx, target_visibility, intrinsics
        )
        if use_ligament_centroid_shift
        else cands.copy()
    )
    scores = score_poses_geometric_edt(
        aligned,
        vertices,
        faces,
        ridge_3d,
        ligament_3d,
        fields,
        intrinsics,
        apply_distortion=apply_distortion,
        weights=weights,
        use_silhouette_edge_filter=True,
    )
    order = np.argsort(scores)
    screen_time_s = time.perf_counter() - t_scr0
    return {
        "selected_poses": aligned[order[:k]],
        "selected_indices": order[:k],
        "scores": scores[order[:k]],
        "all_scores": scores,
        "all_shifted_poses": aligned,
        "prep_time_s": float(prep_time_s),
        "screen_time_s": float(screen_time_s),
    }


def screen_candidates_geometric_grid(
    candidate_poses: np.ndarray,
    vertices: np.ndarray,
    faces: np.ndarray,
    ridge_3d: np.ndarray,
    ligament_3d: np.ndarray,
    target_curves_fullpx: Dict[str, np.ndarray],
    target_visibility: Optional[Dict[str, np.ndarray]],
    target_silhouette_uv_fullpx: np.ndarray,
    intrinsics: LaparoscopeIntrinsics,
    top_k: int = 4,
    xy_shifts_mm: Tuple[float, ...] = (-40.0, -20.0, 0.0, 20.0, 40.0),
    apply_distortion: bool = False,
    weights: Tuple[float, float, float] = (5.0, 1.0, 0.5),
) -> Dict[str, object]:
    """
    Stronger Arm B comparator (no FFT): for each candidate's (R_b, tz_b), sweeps a
    5x5 spatial (tx, ty) translation grid around optical center using fast vectorized
    2D EDT lookup (reusing the same normal-culled silhouette edges per (R_b, tz_b)).
    """
    cands = np.asarray(candidate_poses, dtype=np.float32)
    if cands.ndim != 2 or cands.shape[1] != 6:
        raise ValueError("candidate_poses must have shape (B, 6)")
    B = len(cands)
    k = max(1, min(int(top_k), B))

    t_prep0 = time.perf_counter()
    _, fields = build_target_distance_fields(
        target_curves_fullpx, target_visibility, target_silhouette_uv_fullpx, intrinsics
    )
    prep_time_s = time.perf_counter() - t_prep0

    t_scr0 = time.perf_counter()
    centered = cands.copy()
    centered[:, 3:5] = 0.0
    gx_vals, gy_vals = np.meshgrid(xy_shifts_mm, xy_shifts_mm, indexing="xy")
    offsets_xy = np.stack([gx_vals.ravel(), gy_vals.ravel()], axis=1).astype(np.float32)  # (G, 2)
    G = len(offsets_xy)

    # Expand (B, 6) -> (B*G, 6) centered + grid offsets and score in one vectorized batch.
    expanded = np.repeat(centered, G, axis=0)
    expanded[:, 3:5] = np.tile(offsets_xy, (B, 1))
    scores_all = score_poses_geometric_edt(
        expanded,
        vertices,
        faces,
        ridge_3d,
        ligament_3d,
        fields,
        intrinsics,
        apply_distortion=apply_distortion,
        weights=weights,
        use_silhouette_edge_filter=False,  # fast vectorized landmark EDT sweep across grid
    ).reshape(B, G)
    best_g = np.argmin(scores_all, axis=1)
    best_poses = centered.copy()
    best_poses[:, 3:5] = offsets_xy[best_g]
    # Re-score the B selected poses with full silhouette edge filter for exact Arm B parity.
    final_scores = score_poses_geometric_edt(
        best_poses,
        vertices,
        faces,
        ridge_3d,
        ligament_3d,
        fields,
        intrinsics,
        apply_distortion=apply_distortion,
        weights=weights,
        use_silhouette_edge_filter=True,
    )
    order = np.argsort(final_scores)
    screen_time_s = time.perf_counter() - t_scr0
    return {
        "selected_poses": best_poses[order[:k]],
        "selected_indices": order[:k],
        "scores": final_scores[order[:k]],
        "all_scores": final_scores,
        "all_shifted_poses": best_poses,
        "prep_time_s": float(prep_time_s),
        "screen_time_s": float(screen_time_s),
    }


def _densify_polyline_3d(pts: np.ndarray, n_sub: int = 3) -> np.ndarray:
    """Upsample 3D polyline vertices cleanly so coarse grid splats form connected curves."""
    if len(pts) < 2 or n_sub <= 1:
        return pts.astype(np.float32)
    segs: List[np.ndarray] = []
    for i in range(len(pts) - 1):
        ts = np.linspace(0.0, 1.0, n_sub, endpoint=(i == len(pts) - 2))[:, None]
        segs.append((1.0 - ts) * pts[i : i + 1] + ts * pts[i + 1 : i + 2])
    return np.vstack(segs).astype(np.float32)


def _splat_points_grid(uv: torch.Tensor, h: int, w: int) -> torch.Tensor:
    """Vectorized bilinear-nearest indicator splat of (B, N, 2) pixels onto (B, h, w)."""
    B, N, _ = uv.shape
    out = uv.new_zeros((B, h * w))
    if N == 0:
        return out.view(B, h, w)
    xi = torch.round(uv[..., 0]).long()
    yi = torch.round(uv[..., 1]).long()
    valid = (xi >= 0) & (xi < w) & (yi >= 0) & (yi < h)
    lin = torch.where(valid, yi.clamp(0, h - 1) * w + xi.clamp(0, w - 1), torch.zeros_like(xi))
    vals = valid.to(uv.dtype)
    # Use scatter_add and clamp binary density to <= 1.0 so overlapping samples stay weighted fairly.
    out.scatter_add_(1, lin, vals)
    return out.view(B, h, w).clamp_max(1.0)


def screen_candidates_spectral_fft(
    candidate_poses: np.ndarray,
    vertices: np.ndarray,
    faces: np.ndarray,
    ridge_3d: np.ndarray,
    ligament_3d: np.ndarray,
    target_curves_fullpx: Dict[str, np.ndarray],
    target_visibility: Optional[Dict[str, np.ndarray]],
    target_silhouette_uv_fullpx: np.ndarray,
    intrinsics: LaparoscopeIntrinsics,
    top_k: int = 4,
    sigma_px: float = 3.0,
    apply_distortion: bool = False,
    weights: Tuple[float, float, float] = (5.0, 1.0, 0.5),
) -> Dict[str, object]:
    """
    Arm C: Band-limited 2D FFT shift-marginalized cross-correlation screen.

    For each candidate's (R_b, tz_b) placed at optical center (tx=0, ty=0),
    splats ligament/ridge/silhouette curves onto a coarse (h, w) canvas, zero-pads
    to (2h, 2w) to eliminate circular wrap-around, evaluates exact Gaussian-weighted
    Parseval cross-correlation over ALL (du, dv) in-plane shifts via batched irfft2,
    converts peak (du*, dv*) to physical (tx*, ty*), and ranks candidates by
    normalized weighted peak cross-correlation.
    """
    cands = np.asarray(candidate_poses, dtype=np.float32)
    if cands.ndim != 2 or cands.shape[1] != 6:
        raise ValueError("candidate_poses must have shape (B, 6)")
    B = len(cands)
    k = max(1, min(int(top_k), B))

    h, w = intrinsics.scaled_shape()
    s = float(intrinsics.scale)
    hp, wp = 2 * h, 2 * w
    w_lig, w_ridge, w_sil = weights

    t_prep0 = time.perf_counter()
    masks_tgt, _ = build_target_distance_fields(
        target_curves_fullpx, target_visibility, target_silhouette_uv_fullpx, intrinsics
    )
    tgt_stack = torch.from_numpy(
        np.stack(
            [
                masks_tgt["ligament"].astype(np.float32),
                masks_tgt["ridge"].astype(np.float32),
                masks_tgt["silhouette"].astype(np.float32),
            ],
            axis=0,
        )
    )  # (3, h, w)

    ky = torch.fft.fftfreq(hp)[:, None]
    kx = torch.fft.rfftfreq(wp)[None, :]
    # Frequency-domain Gaussian squared envelope W_sigma^2 (matching G_sigma * A cross G_sigma * B).
    freq_r2 = (ky * ky + kx * kx)
    w_filt = torch.exp(-4.0 * (math.pi ** 2) * (float(sigma_px) ** 2) * freq_r2)

    tgt_pad = F.pad(tgt_stack, (0, wp - w, 0, hp - h))
    F_tgt = torch.fft.rfft2(tgt_pad, dim=(-2, -1))  # (3, hp, wp//2+1)

    chan_w = torch.tensor([w_lig, w_ridge, w_sil], dtype=torch.float32)
    # Zero channels where target has zero pixels so missing cues (e.g., occluded ligament) don't dilute norm.
    active = (tgt_stack.sum(dim=(-2, -1)) > 0).to(torch.float32)
    eff_w = chan_w * active
    if float(eff_w.sum()) <= 0.0:
        eff_w = chan_w

    rfft_mul = torch.full((wp // 2 + 1,), 2.0, dtype=torch.float32)
    rfft_mul[0] = 1.0
    if wp % 2 == 0:
        rfft_mul[-1] = 1.0
    tgt_energy_per_c = (
        (F_tgt.abs().square() * w_filt.unsqueeze(0) * rfft_mul.view(1, 1, -1)).sum(dim=(-2, -1))
    ) / float(hp * wp)
    tgt_norm_sq = (eff_w * tgt_energy_per_c).sum().clamp_min(1e-12)

    lig_dense = torch.from_numpy(_densify_polyline_3d(ligament_3d, n_sub=3))
    ridge_dense = torch.from_numpy(_densify_polyline_3d(ridge_3d, n_sub=3))
    edges, edge_faces = _mesh_edge_face_adjacency(faces)
    prep_time_s = time.perf_counter() - t_prep0

    t_scr0 = time.perf_counter()
    # Center every candidate at (tx=0, ty=0, tz=cand_z) so peak FFT offset solves (tx, ty) globally.
    centered = cands.copy()
    centered[:, 3:5] = 0.0
    poses_t = torch.from_numpy(centered)

    with torch.no_grad():
        uv_lig, z_lig = project_points(
            lig_dense, poses_t, intrinsics, apply_distortion=apply_distortion, allow_behind_camera=True
        )
        uv_ridge, z_ridge = project_points(
            ridge_dense, poses_t, intrinsics, apply_distortion=apply_distortion, allow_behind_camera=True
        )
        m_lig = _splat_points_grid(uv_lig, h, w)
        m_ridge = _splat_points_grid(uv_ridge, h, w)

        # Normal-only silhouette splat (matching Arm B's non-zbuffer fast check).
        R_np = so3_exp(poses_t[:, :3]).numpy()
        t_np = poses_t[:, 3:].numpy()
        sil_uv_list: List[torch.Tensor] = []
        max_sil = 0
        for b in range(B):
            vc = vertices @ R_np[b].T + t_np[b][None, :]
            v0, v1, v2 = vc[faces[:, 0]], vc[faces[:, 1]], vc[faces[:, 2]]
            fn = np.cross(v1 - v0, v2 - v0)
            fc = (v0 + v1 + v2) / 3.0
            front = np.sum(fn * fc, axis=1) < 0.0
            s_edges = edges[front[edge_faces[:, 0]] ^ front[edge_faces[:, 1]]]
            if len(s_edges) == 0:
                sil_uv_list.append(torch.zeros((0, 2), dtype=torch.float32))
            else:
                mid = 0.5 * (vertices[s_edges[:, 0]] + vertices[s_edges[:, 1]])
                sub = mid[:: max(1, len(mid) // 64)]
                uv_s, _ = project_points(
                    torch.from_numpy(sub).float(),
                    poses_t[b],
                    intrinsics,
                    apply_distortion=apply_distortion,
                    allow_behind_camera=True,
                )
                sil_uv_list.append(uv_s)
                max_sil = max(max_sil, len(uv_s))

        if max_sil > 0:
            sil_batch = torch.full((B, max_sil, 2), -10.0, dtype=torch.float32)
            for b, uv_s in enumerate(sil_uv_list):
                if len(uv_s) > 0:
                    sil_batch[b, : len(uv_s)] = uv_s
            m_sil = _splat_points_grid(sil_batch, h, w)
        else:
            m_sil = torch.zeros((B, h, w), dtype=torch.float32)

        cand_stack = torch.stack([m_lig, m_ridge, m_sil], dim=1)  # (B, 3, h, w)
        cand_pad = F.pad(cand_stack, (0, wp - w, 0, hp - h))
        F_cand = torch.fft.rfft2(cand_pad, dim=(-2, -1))  # (B, 3, hp, wp//2+1)

        cand_energy_per_c = (
            (F_cand.abs().square() * w_filt.view(1, 1, hp, wp // 2 + 1) * rfft_mul.view(1, 1, 1, -1))
            .sum(dim=(-2, -1))
            / float(hp * wp)
        )
        cand_norm_sq = (cand_energy_per_c * eff_w.view(1, 3)).sum(dim=-1).clamp_min(1e-12)

        # Cross-correlation spectrum sum_c eff_w_c * W * F_tgt * conj(F_cand).
        cross_spec = (
            F_tgt.unsqueeze(0)
            * F_cand.conj()
            * w_filt.view(1, 1, hp, wp // 2 + 1)
            * eff_w.view(1, 3, 1, 1)
        ).sum(dim=1)
        xcorr = torch.fft.irfft2(cross_spec, s=(hp, wp), dim=(-2, -1))  # (B, hp, wp)

        # Restrict valid shifts inside [-h+1, h-1] x [-w+1, w-1].
        flat_idx = xcorr.view(B, -1).argmax(dim=-1)
        iy = (flat_idx // wp).cpu().numpy()
        ix = (flat_idx % wp).cpu().numpy()
        peak_vals = xcorr.view(B, -1)[torch.arange(B), flat_idx]
        ncc_peaks = (peak_vals / torch.sqrt(tgt_norm_sq * cand_norm_sq)).cpu().numpy()

        dv = np.where(iy <= hp // 2, iy, iy - hp).astype(np.float32)
        du = np.where(ix <= wp // 2, ix, ix - wp).astype(np.float32)
        z_mean = (
            0.5 * (z_lig.mean(dim=-1) + z_ridge.mean(dim=-1))
        ).clamp_min(40.0).cpu().numpy()

    shifted = centered.copy()
    shifted[:, 3] = du * z_mean / (s * intrinsics.fx)
    shifted[:, 4] = dv * z_mean / (s * intrinsics.fy)

    losses = 1.0 - ncc_peaks
    order = np.argsort(losses)
    screen_time_s = time.perf_counter() - t_scr0

    return {
        "selected_poses": shifted[order[:k]],
        "selected_indices": order[:k],
        "scores": losses[order[:k]],
        "ncc_peaks": ncc_peaks[order[:k]],
        "all_scores": losses,
        "all_shifted_poses": shifted,
        "prep_time_s": float(prep_time_s),
        "screen_time_s": float(screen_time_s),
    }
