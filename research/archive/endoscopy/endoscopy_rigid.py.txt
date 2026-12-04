"""
Calibrated Rigid 3D Liver-Model to 2D Laparoscopic Curve/Surface Baseline.

Implements explicit OpenCV camera coordinates (+X right, +Y down, +Z forward),
exact SO(3) matrix exponential / rigid SE(3) composition, Brown-Conrady radial
distortion, first-surface triangle z-buffer visibility & occluding-silhouette
extraction, official P2ILF polyline Hausdorff reprojection error (RPE), an
independent asymmetric synthetic liver fixture, and a differentiable multi-start
curve/silhouette registration baseline.

Note: This visible-surface/curve forward model is separate from X-ray CT-to-DRR
projection-slice rendering in `torch_engine.py` / `cone_beam_fvr.py`.
"""

from typing import Dict, Iterable, List, Optional, Sequence, Tuple
import math
import time

import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.spatial.distance import cdist
import torch
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Camera intrinsics & exact SE(3) Lie algebra helpers
# ---------------------------------------------------------------------------

class LaparoscopeIntrinsics:
    """Validated monocular laparoscope intrinsics matching P2ILF metadata."""

    def __init__(
        self,
        width: int = 1920,
        height: int = 1080,
        fx: float = 952.0696760139696,
        fy: float = 952.0696760139696,
        cx: float = 884.4739234174724,
        cy: float = 553.6874872631553,
        skew: float = 0.0,
        k1: float = -0.23184898303739043,
        k2: float = 0.34051349187505525,
        k3: float = -0.23860036358921605,
        p1: float = 0.0,
        p2: float = 0.0,
        scale: float = 1.0,
    ):
        if int(width) <= 1 or int(height) <= 1:
            raise ValueError("Image width and height must exceed 1 pixel")
        vals = (fx, fy, cx, cy, skew, k1, k2, k3, p1, p2, scale)
        if any(not math.isfinite(float(v)) for v in vals):
            raise ValueError("Camera intrinsics and distortion must be finite")
        if float(fx) <= 0.0 or float(fy) <= 0.0 or float(scale) <= 0.0:
            raise ValueError("Focal lengths (fx, fy) and scale must be strictly positive")

        self.width = int(width)
        self.height = int(height)
        self.fx = float(fx)
        self.fy = float(fy)
        self.cx = float(cx)
        self.cy = float(cy)
        self.skew = float(skew)
        self.k1 = float(k1)
        self.k2 = float(k2)
        self.k3 = float(k3)
        self.p1 = float(p1)
        self.p2 = float(p2)
        self.scale = float(scale)

    @classmethod
    def p2ilf_default(cls, scale: float = 1.0) -> "LaparoscopeIntrinsics":
        """Return intrinsics from sharib-vision/P2ILF acquisition-camera-metadata.json."""
        return cls(scale=scale)

    def with_scale(self, scale: float) -> "LaparoscopeIntrinsics":
        """Return a copy scaled linearly by `scale`."""
        return LaparoscopeIntrinsics(
            width=self.width,
            height=self.height,
            fx=self.fx,
            fy=self.fy,
            cx=self.cx,
            cy=self.cy,
            skew=self.skew,
            k1=self.k1,
            k2=self.k2,
            k3=self.k3,
            p1=self.p1,
            p2=self.p2,
            scale=float(scale),
        )

    def scaled_shape(self) -> Tuple[int, int]:
        """Return (H_scaled, W_scaled) integers >= 2."""
        h = max(2, int(round(self.height * self.scale)))
        w = max(2, int(round(self.width * self.scale)))
        return h, w


def so3_exp(omega: torch.Tensor) -> torch.Tensor:
    """Exact Rodrigues exponential map from axis-angle (..., 3) rad to SO(3) (..., 3, 3)."""
    theta_sq = (omega * omega).sum(dim=-1, keepdim=True)
    theta = torch.sqrt(theta_sq.clamp_min(1e-24))

    small = theta_sq < 1e-8
    # Small-angle Taylor series avoids 0/0 singularities while preserving autodiff.
    a = torch.where(
        small,
        1.0 - theta_sq / 6.0 + (theta_sq * theta_sq) / 120.0,
        torch.sin(theta) / theta,
    )
    b = torch.where(
        small,
        0.5 - theta_sq / 24.0 + (theta_sq * theta_sq) / 720.0,
        (1.0 - torch.cos(theta)) / theta_sq.clamp_min(1e-24),
    )

    wx, wy, wz = omega.unbind(dim=-1)
    zeros = torch.zeros_like(wx)
    skew = torch.stack(
        [
            torch.stack([zeros, -wz, wy], dim=-1),
            torch.stack([wz, zeros, -wx], dim=-1),
            torch.stack([-wy, wx, zeros], dim=-1),
        ],
        dim=-2,
    )
    eye = torch.eye(3, dtype=omega.dtype, device=omega.device).expand(omega.shape[:-1] + (3, 3))
    return eye + a.unsqueeze(-1) * skew + b.unsqueeze(-1) * (skew @ skew)


def so3_log(R: torch.Tensor) -> torch.Tensor:
    """Logarithm map from SO(3) (3, 3) to axis-angle (3,) rad."""
    if R.shape != (3, 3):
        raise ValueError("Expected single (3, 3) rotation matrix")
    trace = float(torch.trace(R))
    cos_theta = max(-1.0, min(1.0, 0.5 * (trace - 1.0)))
    theta = math.acos(cos_theta)
    vee = torch.stack([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    if theta < 1e-6:
        return 0.5 * vee
    if math.pi - theta < 1e-4:
        diag = torch.diag(R)
        idx = int(torch.argmax(diag))
        axis = torch.zeros(3, dtype=R.dtype, device=R.device)
        axis[idx] = math.sqrt(max(0.0, 0.5 * (float(diag[idx]) + 1.0)))
        for j in range(3):
            if j != idx:
                axis[j] = float(R[idx, j] + R[j, idx]) / (4.0 * float(axis[idx]) + 1e-12)
        axis = axis / axis.norm().clamp_min(1e-12)
        return axis * theta
    return (theta / (2.0 * math.sin(theta))) * vee


def compose_se3(pose_b: torch.Tensor, pose_a: torch.Tensor) -> torch.Tensor:
    """Compose rigid object-to-camera transforms: (R_b, t_b) o (R_a, t_a)."""
    if pose_a.shape != (6,) or pose_b.shape != (6,):
        raise ValueError("compose_se3 expects 6-vector SE(3) poses (omega_rad, t_mm)")
    Ra = so3_exp(pose_a[:3])
    Rb = so3_exp(pose_b[:3])
    Rc = Rb @ Ra
    tc = Rb @ pose_a[3:] + pose_b[3:]
    return torch.cat([so3_log(Rc), tc], dim=0)


def project_points(
    points_obj: torch.Tensor,
    pose: torch.Tensor,
    intrinsics: LaparoscopeIntrinsics,
    apply_distortion: bool = False,
    z_min: float = 1.0,
    validate_finite: bool = True,
    allow_behind_camera: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Transform 3D mm points with SE(3) pose (omega_rad, t_mm) and project to camera px.

    Returns
    -------
    uv : (..., N, 2) projected pixel coordinates at `intrinsics.scale`
    depth : (..., N) camera Z depth in mm
    """
    if validate_finite and (not torch.isfinite(points_obj).all() or not torch.isfinite(pose).all()):
        raise ValueError("Non-finite points or pose passed to project_points")

    if pose.ndim == 1:
        R = so3_exp(pose[:3])
        t = pose[3:]
        cam = points_obj @ R.transpose(-1, -2) + t.unsqueeze(0)
    else:
        R = so3_exp(pose[:, :3])  # (B, 3, 3)
        t = pose[:, 3:]  # (B, 3)
        if points_obj.ndim == 2:
            cam = torch.einsum("bij,nj->bni", R, points_obj) + t.unsqueeze(1)
        else:
            cam = torch.einsum("bij,bnj->bni", R, points_obj) + t.unsqueeze(1)

    z = cam[..., 2]
    if not allow_behind_camera and bool((z <= z_min).any()):
        raise ValueError(f"Projected points behind camera safety plane (z <= {z_min} mm)")
    z_safe = z.clamp_min(z_min)

    xn = cam[..., 0] / z_safe
    yn = cam[..., 1] / z_safe
    if apply_distortion:
        r2 = xn * xn + yn * yn
        r4 = r2 * r2
        r6 = r4 * r2
        radial = 1.0 + intrinsics.k1 * r2 + intrinsics.k2 * r4 + intrinsics.k3 * r6
        xy2 = 2.0 * xn * yn
        xd = xn * radial + intrinsics.p1 * xy2 + intrinsics.p2 * (r2 + 2.0 * xn * xn)
        yd = yn * radial + intrinsics.p1 * (r2 + 2.0 * yn * yn) + intrinsics.p2 * xy2
    else:
        xd, yd = xn, yn

    s = intrinsics.scale
    u = s * (intrinsics.fx * xd + intrinsics.skew * yd + intrinsics.cx)
    v = s * (intrinsics.fy * yd + intrinsics.cy)
    return torch.stack([u, v], dim=-1), z


# ---------------------------------------------------------------------------
# Independent asymmetric synthetic liver mesh & anatomical curve fixture
# ---------------------------------------------------------------------------

def _ensure_outward_winding(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Flip any triangle faces whose normals point toward the mesh centroid."""
    center = vertices.mean(axis=0)
    v0 = vertices[faces[:, 0]]
    v1 = vertices[faces[:, 1]]
    v2 = vertices[faces[:, 2]]
    normals = np.cross(v1 - v0, v2 - v0)
    fc = (v0 + v1 + v2) / 3.0
    inward = np.sum(normals * (fc - center), axis=1) < 0.0
    out = faces.copy()
    out[inward] = out[inward][:, [0, 2, 1]]
    return out


def _asymmetric_liver_map(
    sx: np.ndarray,
    sy: np.ndarray,
    sz: np.ndarray,
    scale_xyz: Tuple[float, float, float] = (1.0, 1.0, 1.0),
    lobe_skew: float = 0.0,
) -> np.ndarray:
    """
    Map unit-sphere points into an asymmetric bilobed liver-like shape in mm.
    Right lobe is thick & rounded (-x side in camera-facing anterior frame), left lobe
    tapers asymmetrically (+x side), inferior border is sharpened, posterior is concave.
    """
    # Scale base spans (~180 mm width X, ~130 mm height Y, ~105 mm thickness Z).
    x = 92.0 * scale_xyz[0] * sx
    # Taper superior-inferior height strongly toward left lobe (sx > 0).
    lobe_taper = (0.65 + lobe_skew) - 0.30 * np.tanh(1.6 * sx) + 0.12 * sx * sx
    y = 64.0 * scale_xyz[1] * sy * lobe_taper
    # Anterior dome on -z (cam-facing at zero rot -> closer), concave posterior on +z.
    dome = 1.0 - 0.25 * sx + 0.18 * np.sin(2.1 * sx + 0.5 + lobe_skew)
    z = 48.0 * scale_xyz[2] * sz * dome
    # Skew Y vertically on inferior right margin and add an asymmetric diaphragmatic bulge.
    y = y + 14.0 * scale_xyz[1] * np.exp(-((sx + 0.35) ** 2) / 0.25) * (0.5 - sy)
    z = z + 11.0 * scale_xyz[2] * np.exp(-((sx - 0.15) ** 2 + (sy + 0.25) ** 2) / 0.18) * np.where(sz < 0, -1.0, 0.3)
    # Indent inferior-posterior concavity so posterior structures differ from anterior dome.
    concave = np.clip(sz - 0.1, 0.0, None) * np.exp(-(sx * sx + sy * sy) / 0.6)
    z = z - 22.0 * scale_xyz[2] * concave
    return np.stack([x, y, z], axis=-1).astype(np.float32)


def build_synthetic_liver_fixture(
    n_lat: int = 24, n_lon: int = 36, seed: int = 2026, vary_morphology: bool = False
) -> Dict[str, np.ndarray]:
    """
    Generate an independent asymmetric bilobed liver mesh (mm) with surface
    inferior ridge, falciform ligament, dorsal hidden curve, and held-out 3D TRE
    landmarks disjoint from all fitted curve points.
    """
    rng = np.random.default_rng(seed)
    if vary_morphology:
        scale_xyz = (
            float(rng.uniform(0.86, 1.14)),
            float(rng.uniform(0.88, 1.12)),
            float(rng.uniform(0.86, 1.14)),
        )
        lobe_skew = float(rng.uniform(-0.10, 0.10))
    else:
        scale_xyz = (1.0, 1.0, 1.0)
        lobe_skew = 0.0
    phis = np.linspace(0.06 * math.pi, 0.94 * math.pi, n_lat)
    thetas = np.linspace(0.0, 2.0 * math.pi, n_lon, endpoint=False)

    verts: List[np.ndarray] = []
    # Top and bottom poles (at +Y inferior / -Y superior via spherical axis swap).
    top_sphere = np.array([0.0, -1.0, 0.0])
    bot_sphere = np.array([0.0, 1.0, 0.0])
    verts.append(_asymmetric_liver_map(*top_sphere, scale_xyz=scale_xyz, lobe_skew=lobe_skew))

    for phi in phis:
        sp = math.sin(phi)
        y = -math.cos(phi)  # -1 superior to +1 inferior
        for th in thetas:
            x = sp * math.sin(th)
            z = -sp * math.cos(th)  # th=0 -> -z anterior cam-facing side
            verts.append(_asymmetric_liver_map(np.array(x), np.array(y), np.array(z), scale_xyz=scale_xyz, lobe_skew=lobe_skew))
    verts.append(_asymmetric_liver_map(*bot_sphere, scale_xyz=scale_xyz, lobe_skew=lobe_skew))
    vertices = np.stack(verts, axis=0).astype(np.float32)
    vertices = vertices - vertices.mean(axis=0, keepdims=True)

    faces: List[Tuple[int, int, int]] = []
    top_idx = 0
    bot_idx = len(vertices) - 1
    for j in range(n_lon):
        jn = (j + 1) % n_lon
        faces.append((top_idx, 1 + jn, 1 + j))
    for i in range(n_lat - 1):
        row0 = 1 + i * n_lon
        row1 = 1 + (i + 1) * n_lon
        for j in range(n_lon):
            jn = (j + 1) % n_lon
            a, b, c, d = row0 + j, row0 + jn, row1 + j, row1 + jn
            faces.append((a, b, d))
            faces.append((a, d, c))
    last_row = 1 + (n_lat - 1) * n_lon
    for j in range(n_lon):
        jn = (j + 1) % n_lon
        faces.append((bot_idx, last_row + j, last_row + jn))

    faces_arr = _ensure_outward_winding(vertices, np.array(faces, dtype=np.int64))

    # Surface-embedded Inferior Ridge polyline (anterior-inferior sweep across lobes).
    ridge_t = np.linspace(-0.82, 0.80, 32)
    ridge_sy = 0.42 + 0.14 * np.sin(2.4 * ridge_t + 0.3 + lobe_skew) - 0.12 * ridge_t
    ridge_sx = ridge_t
    ridge_sz = -np.sqrt(np.clip(1.0 - 0.72 * ridge_sx ** 2 - 0.45 * ridge_sy ** 2, 0.05, 1.0))
    norm_r = np.sqrt(ridge_sx ** 2 + ridge_sy ** 2 + ridge_sz ** 2)
    ridge_3d = _asymmetric_liver_map(
        ridge_sx / norm_r, ridge_sy / norm_r, ridge_sz / norm_r, scale_xyz=scale_xyz, lobe_skew=lobe_skew
    )

    # Surface-embedded Falciform Ligament polyline (superior-to-inferior, asymmetrically offset).
    lig_y = np.linspace(-0.72, 0.38, 18)
    lig_x = 0.16 + 0.5 * lobe_skew + 0.08 * np.sin(3.0 * lig_y + 0.4)
    lig_z = -np.sqrt(np.clip(1.0 - lig_x ** 2 - lig_y ** 2, 0.05, 1.0))
    lig_3d = _asymmetric_liver_map(lig_x, lig_y, lig_z, scale_xyz=scale_xyz, lobe_skew=lobe_skew)

    # Dorsal hidden polyline strictly on +z back surface (for occlusion culling verification).
    dor_t = np.linspace(-0.55, 0.55, 16)
    dor_y = -0.10 + 0.12 * dor_t
    dor_z = np.sqrt(np.clip(1.0 - dor_t ** 2 - dor_y ** 2, 0.1, 1.0))
    dorsal_3d = _asymmetric_liver_map(dor_t, dor_y, dor_z, scale_xyz=scale_xyz, lobe_skew=lobe_skew)

    # Held-out 3D evaluation landmarks sampled across mesh away from curve points.
    cand_indices = rng.permutation(len(vertices))
    heldout: List[np.ndarray] = []
    curve_all = np.vstack([ridge_3d, lig_3d])
    for idx in cand_indices:
        pt = vertices[idx]
        if float(np.min(np.linalg.norm(curve_all - pt[None, :], axis=1))) > 14.0:
            heldout.append(pt)
        if len(heldout) == 24:
            break
    heldout_3d = np.stack(heldout, axis=0).astype(np.float32)

    return {
        "vertices": vertices,
        "faces": faces_arr,
        "ridge_3d": ridge_3d.astype(np.float32),
        "ligament_3d": lig_3d.astype(np.float32),
        "dorsal_hidden_3d": dorsal_3d.astype(np.float32),
        "heldout_3d": heldout_3d,
    }


# ---------------------------------------------------------------------------
# Visible-surface depth buffer, analytic silhouette edges, and curve fields
# ---------------------------------------------------------------------------

def _mesh_edge_face_adjacency(faces: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Return unique undirected mesh edges (E, 2) and adjacent face indices (E, 2)."""
    f0, f1, f2 = faces[:, 0], faces[:, 1], faces[:, 2]
    edges_raw = np.concatenate(
        [
            np.stack([f0, f1], axis=1),
            np.stack([f1, f2], axis=1),
            np.stack([f2, f0], axis=1),
        ],
        axis=0,
    )
    face_ids = np.tile(np.arange(len(faces), dtype=np.int64), 3)
    lo = np.minimum(edges_raw[:, 0], edges_raw[:, 1])
    hi = np.maximum(edges_raw[:, 0], edges_raw[:, 1])
    keys = lo.astype(np.int64) * 1000003 + hi.astype(np.int64)
    order = np.argsort(keys)
    keys_s = keys[order]
    lo_s, hi_s, fid_s = lo[order], hi[order], face_ids[order]

    interior_mask = keys_s[:-1] == keys_s[1:]
    idx = np.where(interior_mask)[0]
    edges = np.stack([lo_s[idx], hi_s[idx]], axis=1)
    edge_faces = np.stack([fid_s[idx], fid_s[idx + 1]], axis=1)
    return edges, edge_faces


def _rasterize_zbuffer(
    verts_cam: np.ndarray,
    uv: np.ndarray,
    faces: np.ndarray,
    front_faces: np.ndarray,
    h: int,
    w: int,
) -> np.ndarray:
    """Rasterize front-facing triangles into an exact minimum-depth buffer (H, W) in mm."""
    zbuf = np.full((h, w), np.inf, dtype=np.float32)
    z = verts_cam[:, 2]
    tri_idx = np.where(front_faces)[0]
    for fi in tri_idx:
        i0, i1, i2 = faces[fi]
        z0, z1, z2 = float(z[i0]), float(z[i1]), float(z[i2])
        if z0 <= 1.0 or z1 <= 1.0 or z2 <= 1.0:
            continue
        x0, y0 = float(uv[i0, 0]), float(uv[i0, 1])
        x1, y1 = float(uv[i1, 0]), float(uv[i1, 1])
        x2, y2 = float(uv[i2, 0]), float(uv[i2, 1])
        denom = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
        if abs(denom) < 1e-4:
            continue

        xmin = max(0, int(math.floor(min(x0, x1, x2))))
        xmax = min(w - 1, int(math.ceil(max(x0, x1, x2))))
        ymin = max(0, int(math.floor(min(y0, y1, y2))))
        ymax = min(h - 1, int(math.ceil(max(y0, y1, y2))))
        if xmin > xmax or ymin > ymax:
            continue

        xs = np.arange(xmin, xmax + 1, dtype=np.float32)[None, :]
        ys = np.arange(ymin, ymax + 1, dtype=np.float32)[:, None]
        w0 = ((y1 - y2) * (xs - x2) + (x2 - x1) * (ys - y2)) / denom
        w1 = ((y2 - y0) * (xs - x2) + (x0 - x2) * (ys - y2)) / denom
        w2 = 1.0 - w0 - w1
        inside = (w0 >= -1e-3) & (w1 >= -1e-3) & (w2 >= -1e-3)
        if not np.any(inside):
            continue
        zp = w0 * z0 + w1 * z1 + w2 * z2
        sub = zbuf[ymin : ymax + 1, xmin : xmax + 1]
        update = inside & (zp < sub)
        sub[update] = zp[update]
    return zbuf


def _rasterize_polyline_mask(
    uv: np.ndarray, h: int, w: int, visible_mask: Optional[np.ndarray] = None, connect: bool = True
) -> np.ndarray:
    """Draw thin antialiased 1-px raster polyline/points mask at (H, W)."""
    mask = np.zeros((h, w), dtype=bool)
    if len(uv) == 0:
        return mask
    vis = np.ones(len(uv), dtype=bool) if visible_mask is None else np.asarray(visible_mask, dtype=bool)
    if connect and len(uv) >= 2:
        for i in range(len(uv) - 1):
            if not (vis[i] and vis[i + 1]):
                continue
            p0, p1 = uv[i], uv[i + 1]
            steps = max(2, int(math.ceil(np.linalg.norm(p1 - p0) * 2.0)))
            ts = np.linspace(0.0, 1.0, steps)[:, None]
            pts = (1.0 - ts) * p0[None, :] + ts * p1[None, :]
            xi = np.rint(pts[:, 0]).astype(np.int64)
            yi = np.rint(pts[:, 1]).astype(np.int64)
            ok = (xi >= 0) & (xi < w) & (yi >= 0) & (yi < h)
            mask[yi[ok], xi[ok]] = True
    else:
        xi = np.rint(uv[vis, 0]).astype(np.int64)
        yi = np.rint(uv[vis, 1]).astype(np.int64)
        ok = (xi >= 0) & (xi < w) & (yi >= 0) & (yi < h)
        mask[yi[ok], xi[ok]] = True
    return mask


def _smooth_distance_field(mask: np.ndarray) -> np.ndarray:
    """Compute C1-smooth Charbonnier distance transform field from a binary mask."""
    if not np.any(mask):
        return np.full(mask.shape, float(max(mask.shape)), dtype=np.float32)
    edt = distance_transform_edt(~mask).astype(np.float32)
    return np.sqrt(edt * edt + 1.0) - 1.0


def _point_visibility(
    uv_w: np.ndarray, z_cam: np.ndarray, zbuf: np.ndarray, z_tol_mm: float = 6.0
) -> np.ndarray:
    """Check camera-frustum bounds + first-surface depth visibility against zbuf."""
    h, w = zbuf.shape
    u0 = np.floor(uv_w[:, 0]).astype(np.int64)
    v0 = np.floor(uv_w[:, 1]).astype(np.int64)
    in_fov = (
        np.isfinite(uv_w[:, 0])
        & np.isfinite(uv_w[:, 1])
        & (z_cam > 1.0)
        & (uv_w[:, 0] >= 0.0)
        & (uv_w[:, 0] <= w - 1.0)
        & (uv_w[:, 1] >= 0.0)
        & (uv_w[:, 1] <= h - 1.0)
    )
    vis = np.zeros(len(uv_w), dtype=bool)
    idx = np.where(in_fov)[0]
    if len(idx) == 0:
        return vis
    ux = np.clip(u0[idx], 0, w - 1)
    ux1 = np.clip(ux + 1, 0, w - 1)
    vy = np.clip(v0[idx], 0, h - 1)
    vy1 = np.clip(vy + 1, 0, h - 1)
    z_local_min = np.minimum(
        np.minimum(zbuf[vy, ux], zbuf[vy, ux1]),
        np.minimum(zbuf[vy1, ux], zbuf[vy1, ux1]),
    )
    vis[idx] = z_cam[idx] <= (z_local_min + z_tol_mm)
    return vis


def render_visible_depth_and_silhouette(
    vertices: np.ndarray,
    faces: np.ndarray,
    pose: torch.Tensor,
    intrinsics: LaparoscopeIntrinsics,
    curve_points: Optional[Dict[str, np.ndarray]] = None,
    apply_distortion: bool = False,
    z_tol_mm: float = 6.5,
    crop_box_frac: Optional[Tuple[float, float, float, float]] = None,
) -> Dict[str, object]:
    """
    Compute first-surface z-buffer, visible occluding silhouette midpoints, and
    projected/distance-field curve observations at `intrinsics.scale`.
    `crop_box_frac`: optional (umin, umax, vmin, vmax) in [0, 1] for FOV occlusion tests.
    """
    h, w = intrinsics.scaled_shape()
    pose_t = pose if isinstance(pose, torch.Tensor) else torch.tensor(pose, dtype=torch.float32)
    with torch.no_grad():
        R = so3_exp(pose_t[:3].float()).cpu().numpy()
        t = pose_t[3:].float().cpu().numpy()
        verts_cam = vertices @ R.T + t[None, :]

        v0 = verts_cam[faces[:, 0]]
        v1 = verts_cam[faces[:, 1]]
        v2 = verts_cam[faces[:, 2]]
        f_normals = np.cross(v1 - v0, v2 - v0)
        f_centers = (v0 + v1 + v2) / 3.0
        front_faces = (np.sum(f_normals * f_centers, axis=1) < 0.0) & (
            np.min(np.stack([v0[:, 2], v1[:, 2], v2[:, 2]], axis=1), axis=1) > 1.0
        )

        uv_verts_w_t, _ = project_points(
            torch.from_numpy(vertices).float(),
            pose_t.float(),
            intrinsics,
            apply_distortion=apply_distortion,
            allow_behind_camera=True,
        )
        uv_verts_w = uv_verts_w_t.cpu().numpy()
        zbuf = _rasterize_zbuffer(verts_cam, uv_verts_w, faces, front_faces, h, w)

        edges, edge_faces = _mesh_edge_face_adjacency(faces)
        f_a = front_faces[edge_faces[:, 0]]
        f_b = front_faces[edge_faces[:, 1]]
        sil_edge_mask = f_a ^ f_b
        sil_edges = edges[sil_edge_mask]
        sil_mid_3d = 0.5 * (vertices[sil_edges[:, 0]] + vertices[sil_edges[:, 1]])
        if len(sil_mid_3d) > 0:
            sil_mid_cam = sil_mid_3d @ R.T + t[None, :]
            sil_mid_uv_w_t, _ = project_points(
                torch.from_numpy(sil_mid_3d).float(),
                pose_t.float(),
                intrinsics,
                apply_distortion=apply_distortion,
                allow_behind_camera=True,
            )
            sil_mid_uv_w = sil_mid_uv_w_t.cpu().numpy()
            # Grazing silhouette edge can be slightly behind immediate neighbor face (~10 mm tol).
            sil_vis = _point_visibility(sil_mid_uv_w, sil_mid_cam[:, 2], zbuf, z_tol_mm=max(z_tol_mm, 10.0))
        else:
            sil_mid_uv_w = np.zeros((0, 2), dtype=np.float32)
            sil_vis = np.zeros((0,), dtype=bool)

        if crop_box_frac is not None:
            u0f, u1f, v0f, v1f = crop_box_frac
            if len(sil_vis) > 0:
                in_crop = (
                    (sil_mid_uv_w[:, 0] >= u0f * w)
                    & (sil_mid_uv_w[:, 0] <= u1f * w)
                    & (sil_mid_uv_w[:, 1] >= v0f * h)
                    & (sil_mid_uv_w[:, 1] <= v1f * h)
                )
                sil_vis = sil_vis & in_crop

        sil_vis_mid_3d = sil_mid_3d[sil_vis] if len(sil_mid_3d) else sil_mid_3d
        sil_vis_uv_w = sil_mid_uv_w[sil_vis] if len(sil_mid_uv_w) else sil_mid_uv_w
        sil_mask = _rasterize_polyline_mask(sil_vis_uv_w, h, w, connect=False)
        dist_fields: Dict[str, np.ndarray] = {"silhouette": _smooth_distance_field(sil_mask)}
        masks: Dict[str, np.ndarray] = {"silhouette": sil_mask}

        proj_curves_full: Dict[str, np.ndarray] = {}
        curve_vis: Dict[str, np.ndarray] = {}
        if curve_points is not None:
            for name, pts3d in curve_points.items():
                pts_cam = pts3d @ R.T + t[None, :]
                uv_w_t, _ = project_points(
                    torch.from_numpy(pts3d).float(),
                    pose_t.float(),
                    intrinsics,
                    apply_distortion=apply_distortion,
                    allow_behind_camera=True,
                )
                uv_w = uv_w_t.cpu().numpy()
                vis = _point_visibility(uv_w, pts_cam[:, 2], zbuf, z_tol_mm=z_tol_mm)
                if crop_box_frac is not None:
                    u0f, u1f, v0f, v1f = crop_box_frac
                    vis = vis & (
                        (uv_w[:, 0] >= u0f * w)
                        & (uv_w[:, 0] <= u1f * w)
                        & (uv_w[:, 1] >= v0f * h)
                        & (uv_w[:, 1] <= v1f * h)
                    )
                curve_vis[name] = vis
                proj_curves_full[name] = uv_w / float(intrinsics.scale)
                cmask = _rasterize_polyline_mask(uv_w, h, w, visible_mask=vis, connect=True)
                masks[name] = cmask
                dist_fields[name] = _smooth_distance_field(cmask)

    return {
        "zbuffer": zbuf,
        "front_faces": front_faces,
        "silhouette_midpoints_3d": sil_vis_mid_3d.astype(np.float32),
        "silhouette_uv_w": sil_vis_uv_w.astype(np.float32),
        "silhouette_uv_fullpx": (sil_vis_uv_w / float(intrinsics.scale)).astype(np.float32),
        "projected_curves_fullpx": proj_curves_full,
        "curve_visibility": curve_vis,
        "masks": masks,
        "distance_fields": dist_fields,
    }


def build_target_distance_fields(
    target_curves_fullpx: Dict[str, np.ndarray],
    target_visibility: Optional[Dict[str, np.ndarray]],
    target_silhouette_uv_fullpx: np.ndarray,
    intrinsics: LaparoscopeIntrinsics,
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    """Build working-scale target semantic masks and C1 distance fields."""
    h, w = intrinsics.scaled_shape()
    s = intrinsics.scale
    masks: Dict[str, np.ndarray] = {}
    fields: Dict[str, np.ndarray] = {}
    for name, uv_full in target_curves_fullpx.items():
        vis = None if target_visibility is None else target_visibility.get(name)
        m = _rasterize_polyline_mask(uv_full * s, h, w, visible_mask=vis, connect=True)
        masks[name] = m
        fields[name] = _smooth_distance_field(m)
    sil_m = _rasterize_polyline_mask(target_silhouette_uv_fullpx * s, h, w, connect=False)
    masks["silhouette"] = sil_m
    fields["silhouette"] = _smooth_distance_field(sil_m)
    return masks, fields


# ---------------------------------------------------------------------------
# Official P2ILF Polyline Hausdorff RPE & independent 3D held-out evaluation
# ---------------------------------------------------------------------------

def _resample_polyline(pts: np.ndarray, step_px: float = 1.0) -> np.ndarray:
    """Densely sample open polyline segments so point distance approximates LineString Hausdorff."""
    if len(pts) <= 1:
        return pts
    out: List[np.ndarray] = []
    for i in range(len(pts) - 1):
        seg = pts[i + 1] - pts[i]
        dist = float(np.linalg.norm(seg))
        n = max(1, int(math.ceil(dist / max(0.25, step_px))))
        ts = np.linspace(0.0, 1.0, n, endpoint=(i == len(pts) - 2))[:, None]
        out.append((1.0 - ts) * pts[i : i + 1] + ts * pts[i + 1 : i + 2])
    return np.vstack(out)


def compute_polyline_hausdorff_px(pred_pts: np.ndarray, gt_pts: np.ndarray) -> float:
    """Symmetric Hausdorff distance (px) between two 2D curves, matching P2ILF LineString."""
    if len(pred_pts) == 0 or len(gt_pts) == 0:
        return float("inf")
    a = _resample_polyline(np.asarray(pred_pts, dtype=np.float64), step_px=1.0)
    b = _resample_polyline(np.asarray(gt_pts, dtype=np.float64), step_px=1.0)
    dmat = cdist(a, b, metric="euclidean")
    d_ab = float(np.max(np.min(dmat, axis=1)))
    d_ba = float(np.max(np.min(dmat, axis=0)))
    return max(d_ab, d_ba)


def evaluate_p2ilf_metrics(
    pose_est: np.ndarray,
    pose_gt: np.ndarray,
    heldout_points_mm: np.ndarray,
    ridge_3d: np.ndarray,
    ligament_3d: np.ndarray,
    target_curves_fullpx: Dict[str, np.ndarray],
    target_visibility: Dict[str, np.ndarray],
    intrinsics: LaparoscopeIntrinsics,
    apply_distortion: bool = False,
) -> Dict[str, float]:
    """Compute official P2ILF Hausdorff RPE (full-res px) and independent 3D TRE (mm)."""
    pose_est_t = torch.tensor(pose_est, dtype=torch.float64)
    pose_gt_t = torch.tensor(pose_gt, dtype=torch.float64)
    with torch.no_grad():
        R_est = so3_exp(pose_est_t[:3]).numpy()
        t_est = pose_est_t[3:].numpy()
        R_gt = so3_exp(pose_gt_t[:3]).numpy()
        t_gt = pose_gt_t[3:].numpy()
        pts_est = heldout_points_mm @ R_est.T + t_est[None, :]
        pts_gt = heldout_points_mm @ R_gt.T + t_gt[None, :]
        heldout_tre = float(np.mean(np.linalg.norm(pts_est - pts_gt, axis=1)))

        r_est, _ = project_points(
            torch.from_numpy(ridge_3d).double(), pose_est_t, intrinsics, apply_distortion=apply_distortion
        )
        l_est, _ = project_points(
            torch.from_numpy(ligament_3d).double(), pose_est_t, intrinsics, apply_distortion=apply_distortion
        )
        r_est_np = r_est.numpy()
        l_est_np = l_est.numpy()

    r_vis = target_visibility["ridge"]
    l_vis = target_visibility["ligament"]
    ridge_hd = (
        compute_polyline_hausdorff_px(r_est_np[r_vis], target_curves_fullpx["ridge"][r_vis])
        if int(np.sum(r_vis)) >= 2
        else float("nan")
    )
    lig_hd = (
        compute_polyline_hausdorff_px(l_est_np[l_vis], target_curves_fullpx["ligament"][l_vis])
        if int(np.sum(l_vis)) >= 2
        else float("nan")
    )
    finite_hds = [v for v in (ridge_hd, lig_hd) if math.isfinite(v)]
    mean_rpe = float(np.mean(finite_hds)) if finite_hds else float("inf")
    return {
        "ridge_hd_px": ridge_hd,
        "ligament_hd_px": lig_hd,
        "mean_rpe_px": mean_rpe,
        "heldout_tre_mm": heldout_tre,
    }


# ---------------------------------------------------------------------------
# Differentiable rigid reference baseline (Arm A / common refinement stage)
# ---------------------------------------------------------------------------

def score_poses_geometric_edt(
    candidate_poses: np.ndarray,
    vertices: np.ndarray,
    faces: np.ndarray,
    ridge_3d: np.ndarray,
    ligament_3d: np.ndarray,
    distance_fields: Dict[str, np.ndarray],
    intrinsics: LaparoscopeIntrinsics,
    apply_distortion: bool = False,
    weights: Tuple[float, float, float] = (5.0, 1.0, 0.5),
    use_silhouette_edge_filter: bool = True,
) -> np.ndarray:
    """
    Cheap geometric screening score against precomputed 2D EDT maps (no rasterization, no FFT).
    Uses fast face-normal occlusion proxy for silhouette vertices if enabled.
    """
    h, w = intrinsics.scaled_shape()
    w_lig, w_ridge, w_sil = weights
    poses_t = torch.from_numpy(np.asarray(candidate_poses, dtype=np.float32))
    lig_t = torch.from_numpy(ligament_3d).float()
    ridge_t = torch.from_numpy(ridge_3d).float()

    dt_lig = torch.from_numpy(distance_fields["ligament"]).float()[None, None]
    dt_ridge = torch.from_numpy(distance_fields["ridge"]).float()[None, None]
    dt_sil = torch.from_numpy(distance_fields["silhouette"]).float()[None, None]

    def _sample_dt(dt_map: torch.Tensor, uv: torch.Tensor) -> torch.Tensor:
        gx = 2.0 * uv[..., 0] / max(1.0, w - 1.0) - 1.0
        gy = 2.0 * uv[..., 1] / max(1.0, h - 1.0) - 1.0
        # Penalize out-of-FOV normalized coords linearly outside [-1, 1] + sampled border DT.
        oob = torch.clamp(gx.abs() - 1.0, min=0.0) * 60.0 + torch.clamp(gy.abs() - 1.0, min=0.0) * 60.0
        grid = torch.stack([gx.clamp(-1.0, 1.0), gy.clamp(-1.0, 1.0)], dim=-1).unsqueeze(1)
        B_n = dt_map.expand(len(uv), -1, -1, -1)
        sampled = F.grid_sample(B_n, grid, align_corners=True, padding_mode="border")[:, 0, 0, :]
        return (sampled + oob).mean(dim=-1)

    with torch.no_grad():
        uv_lig, _ = project_points(lig_t, poses_t, intrinsics, apply_distortion=apply_distortion)
        uv_ridge, _ = project_points(ridge_t, poses_t, intrinsics, apply_distortion=apply_distortion)
        loss = w_lig * _sample_dt(dt_lig, uv_lig) + w_ridge * _sample_dt(dt_ridge, uv_ridge)
        if w_sil > 0.0 and use_silhouette_edge_filter:
            # Sample subset of mesh vertices along approximate front-side boundary heuristically or full edges.
            edges, edge_faces = _mesh_edge_face_adjacency(faces)
            R = so3_exp(poses_t[:, :3]).numpy()
            t = poses_t[:, 3:].numpy()
            sil_losses = []
            for b in range(len(poses_t)):
                vc = vertices @ R[b].T + t[b][None, :]
                v0, v1, v2 = vc[faces[:, 0]], vc[faces[:, 1]], vc[faces[:, 2]]
                fn = np.cross(v1 - v0, v2 - v0)
                fc = (v0 + v1 + v2) / 3.0
                front = np.sum(fn * fc, axis=1) < 0.0
                s_edges = edges[front[edge_faces[:, 0]] ^ front[edge_faces[:, 1]]]
                if len(s_edges) == 0:
                    sil_losses.append(100.0)
                    continue
                mid = 0.5 * (vertices[s_edges[:, 0]] + vertices[s_edges[:, 1]])
                uv_s, _ = project_points(
                    torch.from_numpy(mid[:: max(1, len(mid) // 48)]).float(),
                    poses_t[b],
                    intrinsics,
                    apply_distortion=apply_distortion,
                )
                sil_losses.append(float(_sample_dt(dt_sil, uv_s.unsqueeze(0))[0]))
            loss = loss + w_sil * torch.tensor(sil_losses, dtype=torch.float32)
    return loss.numpy()


def optimize_rigid_curve_baseline(
    vertices: np.ndarray,
    faces: np.ndarray,
    ridge_3d: np.ndarray,
    ligament_3d: np.ndarray,
    target_curves_fullpx: Dict[str, np.ndarray],
    target_visibility: Optional[Dict[str, np.ndarray]],
    target_silhouette_uv_fullpx: np.ndarray,
    intrinsics: LaparoscopeIntrinsics,
    init_poses: np.ndarray,
    n_iters: int = 140,
    lr: float = 0.04,
    apply_distortion: bool = False,
    weights: Tuple[float, float, float] = (5.0, 1.0, 0.5),
    vis_refresh_interval: int = 20,
    seed: int = 0,
) -> Dict[str, object]:
    """
    Multi-start differentiable rigid pose optimizer matching P2ILF NCT curve weights
    (ligament=5.0, ridge=1.0, silhouette=0.5) using visibility-culled 3D->2D curves
    against smooth 2D Charbonnier distance fields.
    """
    torch.manual_seed(seed)
    t_start = time.perf_counter()
    h, w = intrinsics.scaled_shape()
    _, fields = build_target_distance_fields(
        target_curves_fullpx, target_visibility, target_silhouette_uv_fullpx, intrinsics
    )
    dt_lig = torch.from_numpy(fields["ligament"]).float()[None, None]
    dt_ridge = torch.from_numpy(fields["ridge"]).float()[None, None]
    dt_sil = torch.from_numpy(fields["silhouette"]).float()[None, None]
    lig_t = torch.from_numpy(ligament_3d).float()
    ridge_t = torch.from_numpy(ridge_3d).float()
    w_lig, w_ridge, w_sil = weights

    init_arr = np.asarray(init_poses, dtype=np.float32)
    if init_arr.ndim == 1:
        init_arr = init_arr[None, :]

    best_pose: Optional[np.ndarray] = None
    best_loss = float("inf")
    per_start_losses: List[float] = []

    def _sample_dt_grad(dt_map: torch.Tensor, uv: torch.Tensor) -> torch.Tensor:
        gx = 2.0 * uv[:, 0] / max(1.0, w - 1.0) - 1.0
        gy = 2.0 * uv[:, 1] / max(1.0, h - 1.0) - 1.0
        oob = torch.clamp(gx.abs() - 1.0, min=0.0) * 60.0 + torch.clamp(gy.abs() - 1.0, min=0.0) * 60.0
        grid = torch.stack([gx.clamp(-1.0, 1.0), gy.clamp(-1.0, 1.0)], dim=-1).view(1, 1, -1, 2)
        sampled = F.grid_sample(dt_map, grid, align_corners=True, padding_mode="border")[0, 0, 0]
        return (sampled + oob).mean()

    for b in range(len(init_arr)):
        omega = torch.tensor(init_arr[b, :3], dtype=torch.float32, requires_grad=True)
        trans_xy = torch.tensor(init_arr[b, 3:5], dtype=torch.float32, requires_grad=True)
        trans_z = torch.tensor(init_arr[b, 5:6], dtype=torch.float32, requires_grad=True)

        opt = torch.optim.Adam(
            [
                {"params": [omega], "lr": lr},
                {"params": [trans_xy], "lr": lr * 28.0},
                {"params": [trans_z], "lr": lr * 40.0},
            ]
        )
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, n_iters), eta_min=lr * 0.05)

        cur_sil_pts = torch.zeros((0, 3), dtype=torch.float32)
        cur_lig_mask = np.ones(len(ligament_3d), dtype=bool)
        cur_ridge_mask = np.ones(len(ridge_3d), dtype=bool)

        local_best_loss = float("inf")
        local_best_pose = init_arr[b].copy()

        for step in range(n_iters):
            pose_det = torch.cat([omega.detach(), trans_xy.detach(), trans_z.detach()], dim=0)
            if step % max(1, vis_refresh_interval) == 0:
                vis = render_visible_depth_and_silhouette(
                    vertices,
                    faces,
                    pose_det,
                    intrinsics,
                    curve_points={"ligament": ligament_3d, "ridge": ridge_3d},
                    apply_distortion=apply_distortion,
                )
                cur_sil_pts = torch.from_numpy(vis["silhouette_midpoints_3d"]).float()
                # Fall back to all curve points if initial pose severely misses FOV, to stay steerable.
                lm = vis["curve_visibility"]["ligament"]
                rm = vis["curve_visibility"]["ridge"]
                cur_lig_mask = lm if int(lm.sum()) >= 3 else np.ones(len(ligament_3d), dtype=bool)
                cur_ridge_mask = rm if int(rm.sum()) >= 5 else np.ones(len(ridge_3d), dtype=bool)

            opt.zero_grad()
            pose = torch.cat([omega, trans_xy, trans_z], dim=0)
            # Clamp depth above safe pinhole minimum smoothly.
            if float(trans_z.item()) < 40.0:
                with torch.no_grad():
                    trans_z.clamp_(min=40.0)
                pose = torch.cat([omega, trans_xy, trans_z], dim=0)

            uv_lig, _ = project_points(
                lig_t[cur_lig_mask], pose, intrinsics, apply_distortion=apply_distortion, allow_behind_camera=True
            )
            uv_ridge, _ = project_points(
                ridge_t[cur_ridge_mask], pose, intrinsics, apply_distortion=apply_distortion, allow_behind_camera=True
            )
            loss = w_lig * _sample_dt_grad(dt_lig, uv_lig) + w_ridge * _sample_dt_grad(dt_ridge, uv_ridge)
            if w_sil > 0.0 and len(cur_sil_pts) > 0:
                uv_sil, _ = project_points(
                    cur_sil_pts, pose, intrinsics, apply_distortion=apply_distortion, allow_behind_camera=True
                )
                loss = loss + w_sil * _sample_dt_grad(dt_sil, uv_sil)

            loss_val = float(loss.detach())
            if loss_val < local_best_loss:
                local_best_loss = loss_val
                local_best_pose = pose.detach().cpu().numpy().copy()

            loss.backward()
            torch.nn.utils.clip_grad_norm_([omega, trans_xy, trans_z], max_norm=5.0)
            opt.step()
            sched.step()

        # Re-evaluate final pose at step end.
        with torch.no_grad():
            pose = torch.cat([omega, trans_xy, trans_z], dim=0)
            uv_lig, _ = project_points(
                lig_t[cur_lig_mask], pose, intrinsics, apply_distortion=apply_distortion, allow_behind_camera=True
            )
            uv_ridge, _ = project_points(
                ridge_t[cur_ridge_mask], pose, intrinsics, apply_distortion=apply_distortion, allow_behind_camera=True
            )
            end_loss = w_lig * _sample_dt_grad(dt_lig, uv_lig) + w_ridge * _sample_dt_grad(dt_ridge, uv_ridge)
            if w_sil > 0.0 and len(cur_sil_pts) > 0:
                uv_sil, _ = project_points(
                    cur_sil_pts, pose, intrinsics, apply_distortion=apply_distortion, allow_behind_camera=True
                )
                end_loss = end_loss + w_sil * _sample_dt_grad(dt_sil, uv_sil)
            end_val = float(end_loss)
            if end_val < local_best_loss:
                local_best_loss = end_val
                local_best_pose = pose.detach().cpu().numpy().copy()

        per_start_losses.append(local_best_loss)
        if local_best_loss < best_loss:
            best_loss = local_best_loss
            best_pose = local_best_pose

    return {
        "best_pose": best_pose,
        "best_loss": best_loss,
        "per_start_losses": per_start_losses,
        "wall_time_s": time.perf_counter() - t_start,
    }
