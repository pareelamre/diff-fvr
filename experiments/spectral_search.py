"""Spectral decoupled search (SDS): structured pose hypotheses for the Fourier registration pipeline.

A random multistart cloud has to land a candidate near the answer in all six
degrees of freedom at once. SDS splits them by how they act on the image:

  * rotations about the isocentre (and, in single view, depth) change the
    projected shape, so they are gridded and rendered forward-only in batches
    (PoU-FVR makes this cheap);
  * lateral translation only moves the projection, so for every rendered
    hypothesis it is solved for all shifts at once by gradient correlation
    (the FFT of the complex Sobel gradient, Penney et al.'s similarity measure
    evaluated over every image shift), and mapped back to millimetres through
    the image Jacobian measured by central differences with the same renderer.
    With two views the stacked Jacobians triangulate depth as well.

Each hypothesis keeps its strongest correlation peaks; every peak becomes a
candidate theta = (omega, t) relative to the start pose (the convention of
``_se3_exp``: literal translation, left multiplication), scored by the caller's
registration loss on the shifted renders, deduplicated in score order, and
handed to the existing gradient screen in place of the random cloud.
The module is renderer-agnostic: ``render(theta) -> tuple of (B,1,h,w)`` views.
"""
from dataclasses import dataclass
import itertools
import math

import torch
import torch.nn.functional as F

from src.fvr.cone_beam_fvr import _get_sobel_kernels


@dataclass
class Pool:
    theta: torch.Tensor      # (K, 6) candidates relative to the start pose, best score first
    score: torch.Tensor      # (K,) caller's loss on the shifted renders (lower is better)
    renders: int             # forward renders spent (hypotheses + Jacobian probes)
    jacobians: torch.Tensor  # (depths, 2*views, 3) pixels per mm at each depth level
    axis: torch.Tensor       # (3,) least observable translation direction (the depth grid axis)


def rotation_grid(max_deg, step_deg, device=None):
    """Cartesian grid of axis-angle vectors (radians), -max..max per component; contains zero."""
    if step_deg <= 0 or max_deg < 0:
        raise ValueError('rotation grid needs step > 0 and max >= 0')
    n = round(max_deg / step_deg)
    if abs(n * step_deg - max_deg) > 1e-9:
        raise ValueError('max_deg must be a whole number of steps so the grid is symmetric and contains zero')
    axis = torch.arange(-n, n + 1, dtype=torch.float32, device=device) * math.radians(step_deg)
    return torch.cartesian_prod(axis, axis, axis).reshape(-1, 3)


def edge_field(images):
    """Hann-windowed complex Sobel gradient gx + i*gy of (B,1,h,w) images -> (B,h,w) complex.
    Replicate padding: the image frame must not become an edge that pins the correlation at zero shift."""
    images = F.pad(images.float(), (1, 1, 1, 1), mode='replicate')
    kx, ky = _get_sobel_kernels(images.device, images.dtype)
    gx, gy = F.conv2d(images, kx)[:, 0], F.conv2d(images, ky)[:, 0]
    h, w = gx.shape[-2:]
    window = torch.outer(torch.hann_window(h, periodic=False, device=images.device),
                         torch.hann_window(w, periodic=False, device=images.device))
    return torch.complex(gx * window, gy * window)


def _surface(target, moving):
    """Normalised gradient correlation of every circular shift: (B,h,w) real."""
    corr = torch.fft.ifft2(torch.fft.fft2(target) * torch.conj(torch.fft.fft2(moving))).real
    norm = target.abs().pow(2).sum((-2, -1)).sqrt() * moving.abs().pow(2).sum((-2, -1)).sqrt()
    return corr / norm.clamp(min=1e-12)[..., None, None]


def _signed_peak(corr, r, c):
    """Signed (row, col) shift of integer peak (r, c) refined by a parabola through its neighbours."""
    B, h, w = corr.shape
    b = torch.arange(B, device=corr.device)

    def offset(minus, centre, plus):
        denom = minus - 2 * centre + plus
        return torch.where(denom < 0, 0.5 * (minus - plus) / denom.clamp(max=-1e-12), torch.zeros_like(denom)).clamp(-0.5, 0.5)
    dr = offset(corr[b, (r - 1) % h, c], corr[b, r, c], corr[b, (r + 1) % h, c])
    dc = offset(corr[b, r, (c - 1) % w], corr[b, r, c], corr[b, r, (c + 1) % w])
    return torch.stack([torch.where(r >= (h + 1) // 2, r - h, r).float() + dr,
                        torch.where(c >= (w + 1) // 2, c - w, c).float() + dc], dim=-1)


def _near(index, size, centre, radius):
    """(B,size) mask of positions within ``radius`` (circularly) of ``centre`` (B,)."""
    return ((index[None] - centre[:, None] + size // 2) % size - size // 2).abs() <= radius


def local_shift(target, moving, radius):
    """Residual (B,2) shift within ``radius`` pixels of zero: the best local alignment of ``moving``
    images (B,1,h,w) to the ``target`` edge field (1 or B, h, w)."""
    B, _, h, w = moving.shape
    corr = _surface(target, edge_field(moving)).expand(B, h, w)
    zero = torch.zeros(B, dtype=torch.long, device=corr.device)
    rows, cols = torch.arange(h, device=corr.device), torch.arange(w, device=corr.device)
    local = _near(rows, h, zero, radius)[:, :, None] & _near(cols, w, zero, radius)[:, None, :]
    index = corr.masked_fill(~local, float('-inf')).flatten(1).argmax(1)
    return _signed_peak(corr, index // w, index % w)


def correlation_peaks(target, moving, peaks, radius=None):
    """Gradient correlation of every shift via FFT.

    ``target`` is an edge field (1 or B, h, w); ``moving`` are images (B,1,h,w). Returns shifts
    (B, peaks, 2) as (row, col) pixels such that ``moving`` shifted by them best matches the
    target, with normalised first-pass heights (B, peaks), best first. Each peak is refined once
    within ``radius`` by re-correlating the shifted image (windowing biases a large shift towards
    zero, a near-zero residual not); later peaks exclude 2*radius+2 around earlier ones, so a
    refinement can never merge two peaks.
    """
    if peaks < 1:
        raise ValueError('peaks must be >= 1')
    B, _, h, w = moving.shape
    radius = max(2, h // 32) if radius is None else radius
    exclude = 2 * radius + 2
    corr = _surface(target, edge_field(moving)).expand(B, h, w)
    work = corr.clone()
    rows, cols = torch.arange(h, device=corr.device), torch.arange(w, device=corr.device)
    shifts, heights = [], []
    for _ in range(peaks):
        value, index = work.flatten(1).max(1)
        r, c = index // w, index % w
        shifts.append(_signed_peak(corr, r, c))
        heights.append(value)
        work = work.masked_fill(_near(rows, h, r, exclude)[:, :, None] & _near(cols, w, c, exclude)[:, None, :], float('-inf'))
    shifts = torch.stack(shifts, 1)
    moved = shift_images(moving.repeat_interleave(peaks, 0), shifts.reshape(-1, 2))
    tgt = target if len(target) == 1 else target.repeat_interleave(peaks, 0)
    return shifts + local_shift(tgt, moved, radius).reshape(B, peaks, 2), torch.stack(heights, 1)


def shift_images(images, shifts):
    """Translate (B,1,h,w) images by (B,2) (row, col) pixels: out(u) = in(u - shift); edges replicate
    (zero fill would draw a new edge where the frame moved in)."""
    B, _, h, w = images.shape
    ys = (torch.arange(h, device=images.device, dtype=torch.float32) + 0.5) * 2 / h - 1
    xs = (torch.arange(w, device=images.device, dtype=torch.float32) + 0.5) * 2 / w - 1
    gy, gx = torch.meshgrid(ys, xs, indexing='ij')
    grid = torch.stack([gx[None] - 2 * shifts[:, 1, None, None] / w, gy[None] - 2 * shifts[:, 0, None, None] / h], dim=-1)
    return F.grid_sample(images.float(), grid, mode='bilinear', padding_mode='border', align_corners=False)


def measure_jacobian(render, base_theta, delta_mm):
    """Image shift per mm of world translation at ``base_theta``, by central differences: (2*views, 3)."""
    probes = []
    for k in range(3):
        for sign in (1.0, -1.0):
            theta = base_theta.clone()
            theta[3 + k] += sign * delta_mm
            probes.append(theta)
    with torch.no_grad():
        views = render(torch.stack(probes))
    columns = []
    for k in range(3):
        rows = []
        for image in views:
            shift, _ = correlation_peaks(edge_field(image[2 * k:2 * k + 1]), image[2 * k + 1:2 * k + 2], peaks=1)
            rows.append(shift[0, 0] / (2 * delta_mm))
        columns.append(torch.cat(rows))
    return torch.stack(columns, dim=1)


def suppress_duplicates(theta, score, rot_tol, trans_tol_mm, keep):
    """Indices of up to ``keep`` candidates in score order, skipping any within rot_tol (max-abs radians)
    and trans_tol_mm (Euclidean) of an already kept one."""
    kept = []
    for i in torch.argsort(score, stable=True).tolist():
        if kept:
            other = theta[kept]
            close = ((other[:, :3] - theta[i, :3]).abs().amax(1) <= rot_tol) & ((other[:, 3:] - theta[i, 3:]).norm(dim=1) <= trans_tol_mm)
            if bool(close.any()):
                continue
        kept.append(i)
        if len(kept) == keep:
            break
    return torch.tensor(kept, dtype=torch.long, device=theta.device)


def spectral_pool(render, targets, score, rotations, depths, *, peaks, keep, chunk, delta_mm, rot_tol, trans_tol_mm,
                  translation_iters=1):
    """Structured hypotheses: rotation grid x depth grid, lateral translation solved by gradient correlation.

    ``render(theta (B,6))`` returns a tuple of V views (B,1,h,w) at the search resolution and
    ``targets`` the V observed images (1,1,h,w) at that resolution. ``score(views)`` maps a tuple of
    (N,1,h,w) renders to an (N,) loss. Every (rotation, depth) hypothesis is rendered once; its
    ``peaks`` strongest correlations per view (all combinations across views) give translations by
    least squares through the stacked Jacobians, scored on the shifted renders. The best ``keep``
    distinct candidates then get ``translation_iters`` Gauss-Newton steps (re-render at the solved
    pose, local re-correlation, J^+ update) and are scored exactly on their own renders.
    """
    if peaks < 1 or keep < 1 or chunk < 1 or not len(depths) or delta_mm <= 0 or translation_iters < 0:
        raise ValueError('spectral_pool needs peaks, keep, chunk >= 1, at least one depth, delta_mm > 0, translation_iters >= 0')
    device = rotations.device
    spent = [0]

    def counted(theta):
        spent[0] += len(theta)
        with torch.no_grad():
            return render(theta)
    target_fields = [edge_field(t) for t in targets]
    radius = max(2, targets[0].shape[-2] // 32)
    zero = torch.zeros(6, device=device)
    J0 = measure_jacobian(counted, zero, delta_mm)
    axis = torch.linalg.svd(J0).Vh[-1]
    jacobians, all_theta, all_score, all_level = [], [], [], []
    for level, depth in enumerate(depths):
        base = zero.clone()
        base[3:] = float(depth) * axis
        J = J0 if float(depth) == 0.0 else measure_jacobian(counted, base, delta_mm)
        jacobians.append(J)
        J_pinv = torch.linalg.pinv(J)
        for start in range(0, len(rotations), chunk):
            omega = rotations[start:start + chunk]
            theta = torch.cat([omega, base[3:].expand(len(omega), 3)], dim=1)
            views = counted(theta)
            found = [correlation_peaks(tf, v, peaks, radius)[0] for tf, v in zip(target_fields, views)]  # V x (b, P, 2)
            combos = torch.tensor(list(itertools.product(range(peaks), repeat=len(views))), device=device)  # (C, V)
            d = torch.cat([found[v][:, combos[:, v]] for v in range(len(views))], dim=-1)  # (b, C, 2V)
            t_lat = d @ J_pinv.T  # (b, C, 3) least-squares rigid translation
            consistent = t_lat @ J.T  # per-view shifts that translation implies
            n_c = combos.shape[0]
            shifted = tuple(shift_images(v.repeat_interleave(n_c, 0), consistent[:, :, 2 * i:2 * i + 2].reshape(-1, 2))
                            for i, v in enumerate(views))
            with torch.no_grad():
                all_score.append(score(shifted).float())
            cand = theta.repeat_interleave(n_c, 0)
            cand[:, 3:] = cand[:, 3:] + t_lat.reshape(-1, 3)
            all_theta.append(cand)
            all_level.append(torch.full((len(cand),), level, device=device))
    theta, approx, level = torch.cat(all_theta), torch.cat(all_score), torch.cat(all_level)
    idx = suppress_duplicates(theta, approx, rot_tol, trans_tol_mm, keep)
    theta, level = theta[idx].clone(), level[idx]
    pinvs = torch.stack([torch.linalg.pinv(J) for J in jacobians])  # (depths, 3, 2V)
    exact = []
    for start in range(0, len(theta), chunk):
        part = theta[start:start + chunk]
        for _ in range(translation_iters):
            views = counted(part)
            d = torch.cat([local_shift(tf, v, radius) for tf, v in zip(target_fields, views)], dim=-1)  # (b, 2V)
            part[:, 3:] = part[:, 3:] + (pinvs[level[start:start + chunk]] @ d[..., None])[..., 0]
        with torch.no_grad():
            exact.append(score(counted(part)).float())
    exact = torch.cat(exact)
    order = suppress_duplicates(theta, exact, rot_tol, trans_tol_mm, keep)
    return Pool(theta=theta[order], score=exact[order], renders=spent[0], jacobians=torch.stack(jacobians), axis=axis)
