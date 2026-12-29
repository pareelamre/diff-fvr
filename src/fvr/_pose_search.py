"""The search and refinement steps of `register_two_views`, as the paper's experiments run them.

Copied from the repository's experiment scripts (spectral_search, success_search, refinement_policies,
exp32 and exp33) so that the installed package does not depend on them; tests/test_registration_api.py
checks that both give the same numbers. Needs torch; calibration also needs DiffDRR and NanoDRR.

A pose update ``theta`` is (B, 6): axis-angle rotation in radians, then translation in mm. A ``render``
callable returns one image per view, each (B, 1, h, w).
"""
import itertools
import math

import torch
import torch.nn.functional as F

from .cone_beam_fvr import _get_sobel_kernels, edge_dominant_ncc

# NanoDRR camera axes -> DiffDRR camera axes for an AP subject
C_CAM_NANO_TO_DIFF = torch.tensor([[-1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, -1.0, 0.0]], dtype=torch.float32)


def se3_exp(theta):
    """(B, 6) -> (B, 4, 4): matrix exponential of the rotation, translation taken as it is."""
    rot, trans = theta[:, :3], theta[:, 3:6]
    B = theta.shape[0]
    skew = torch.zeros((B, 3, 3), device=theta.device, dtype=theta.dtype)
    skew[:, 0, 1], skew[:, 1, 0] = -rot[:, 2], rot[:, 2]
    skew[:, 0, 2], skew[:, 2, 0] = rot[:, 1], -rot[:, 1]
    skew[:, 1, 2], skew[:, 2, 1] = -rot[:, 0], rot[:, 0]
    T = torch.eye(4, device=theta.device, dtype=theta.dtype).unsqueeze(0).repeat(B, 1, 1)
    T[:, :3, :3] = torch.matrix_exp(skew)
    T[:, :3, 3] = trans
    return T


def biplanar_edge_loss(imA, imB, refA, refB):
    """(B,) one minus the mean edge-dominant gradient NCC of the two views."""
    lA = edge_dominant_ncc(imA.float(), refA.float(), reduction='none')
    lB = edge_dominant_ncc(imB.float(), refB.float(), reduction='none')
    return 1.0 - 0.5 * (lA + lB)


def pose_to_nano_rt(pose_mats, iso):
    """DiffDRR poses (B, 4, 4) -> NanoDRR camera-to-world matrices about the isocentre ``iso``."""
    C_cam = C_CAM_NANO_TO_DIFF.to(device=pose_mats.device, dtype=pose_mats.dtype)
    rt = torch.zeros_like(pose_mats)
    rt[:, :3, :3] = pose_mats[:, :3, :3] @ C_cam.unsqueeze(0)
    rt[:, :3, 3] = pose_mats[:, :3, 3] + iso.unsqueeze(0)
    rt[:, 3, 3] = 1.0
    return rt


# ------------------------------------------------------------------------------------ spectral candidate search

def rotation_grid(max_deg, step_deg, device=None):
    """Cartesian grid of axis-angle vectors (radians), -max..max per component; contains zero."""
    n = round(max_deg / step_deg)
    axis = torch.arange(-n, n + 1, dtype=torch.float32, device=device) * math.radians(step_deg)
    return torch.cartesian_prod(axis, axis, axis).reshape(-1, 3)


def edge_field(images):
    """Hann-windowed complex Sobel gradient gx + i*gy of (B,1,h,w) images -> (B,h,w) complex."""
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
    """Residual (B,2) shift within ``radius`` pixels of zero that best aligns ``moving`` to the ``target`` edge field."""
    B, _, h, w = moving.shape
    corr = _surface(target, edge_field(moving)).expand(B, h, w)
    zero = torch.zeros(B, dtype=torch.long, device=corr.device)
    rows, cols = torch.arange(h, device=corr.device), torch.arange(w, device=corr.device)
    local = _near(rows, h, zero, radius)[:, :, None] & _near(cols, w, zero, radius)[:, None, :]
    index = corr.masked_fill(~local, float('-inf')).flatten(1).argmax(1)
    return _signed_peak(corr, index // w, index % w)


def correlation_peaks(target, moving, peaks, radius=None):
    """The ``peaks`` best shifts (B, peaks, 2) as (row, col) pixels, and their correlation heights, best first."""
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
    """Translate (B,1,h,w) images by (B,2) (row, col) pixels; edges replicate."""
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
    """Indices of up to ``keep`` distinct candidates in score order."""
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


class Pool:
    def __init__(self, theta, score, renders):
        self.theta, self.score, self.renders = theta, score, renders  # best score first


def spectral_pool(render, targets, score, rotations, depths, *, peaks, keep, chunk, delta_mm, rot_tol, trans_tol_mm,
                  translation_iters=1):
    """Candidate poses from a rotation grid, with each translation solved by gradient correlation.

    Every (rotation, depth) is rendered once; the ``peaks`` best shifts per view give translations by
    least squares through the measured Jacobians; the best ``keep`` distinct candidates are then
    corrected ``translation_iters`` times and scored on their own renders.
    """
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
    axis = torch.linalg.svd(J0).Vh[-1]  # least observable translation direction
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
    return Pool(theta[order], exact[order], spent[0])


# ------------------------------------------------------------------------------------ screen

def optimize_topk(render_pair, theta_init, xrayA, xrayB, steps, top_k=1, lr_rot=0.015, lr_trans=1.5):
    """Adam with cosine annealing on every candidate at once; the ``top_k`` lowest-loss (theta, loss).
    ``render_pair`` takes (B, 4, 4) pose updates."""
    B = int(theta_init.shape[0])
    rot_p = theta_init[:, :3].clone().detach().requires_grad_(True)
    trans_p = theta_init[:, 3:6].clone().detach().requires_grad_(True)
    opt = torch.optim.Adam([{'params': [rot_p], 'lr': lr_rot}, {'params': [trans_p], 'lr': lr_trans}], betas=(0.8, 0.99))
    t_max = max(1, steps)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lr_lambda=lambda s: 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(s, t_max) / t_max)))
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        imA, imB = render_pair(se3_exp(torch.cat([rot_p, trans_p], dim=-1)))
        biplanar_edge_loss(imA, imB, xrayA, xrayB).sum().backward()
        if rot_p.grad is not None:
            rot_p.grad.clamp_(-0.25, 0.25)
        if trans_p.grad is not None:
            trans_p.grad.clamp_(-2.5, 2.5)
        opt.step()
        sched.step()
    with torch.no_grad():
        theta_final = torch.cat([rot_p, trans_p], dim=-1)
        imA, imB = render_pair(se3_exp(theta_final))
        losses = biplanar_edge_loss(imA, imB, xrayA, xrayB)
        values, index = torch.topk(losses, k=min(max(1, top_k), B), largest=False)
    return theta_final[index].detach(), values.detach()


def screen_chunked(optimize, seeds, top_k, chunk):
    """``optimize(chunk_seeds, k)`` per chunk; the ``top_k`` best of all chunks."""
    thetas, losses = [], []
    for start in range(0, len(seeds), chunk):
        part = seeds[start:start + chunk]
        theta, loss = optimize(part, min(top_k, len(part)))
        thetas.append(theta)
        losses.append(loss)
    theta, loss = torch.cat(thetas), torch.cat(losses)
    order = torch.argsort(loss, stable=True)[:top_k]
    return theta[order], loss[order]


# ------------------------------------------------------------------------------------ refinement

def budgeted_polish(render_pair, theta_init, xrayA, xrayB, schedule, lr_rot, lr_trans):
    """Successive halving: ``schedule`` is [(survivors, updates), ...]. Adam (.8/.99) written out by hand so
    that the moments follow each survivor; one cosine schedule over all rounds. Returns (theta, losses), best first."""
    if not schedule or schedule[0][0] != len(theta_init):
        raise ValueError(f'the first refinement round needs {schedule[0][0] if schedule else 0} candidates, got {len(theta_init)}')
    beta1, beta2 = 0.8, 0.99
    horizon = max(1, sum(s for _, s in schedule))
    theta = theta_init.detach().clone()
    exp_avg, exp_avg_sq = torch.zeros_like(theta), torch.zeros_like(theta)
    base_lr = torch.tensor([lr_rot] * 3 + [lr_trans] * 3, dtype=theta.dtype, device=theta.device)
    previous, step = None, 0
    for keep, steps in schedule:
        if keep < len(theta):
            order = torch.argsort(previous, stable=True)[:keep]
            theta, exp_avg, exp_avg_sq = theta[order], exp_avg[order], exp_avg_sq[order]
        for _ in range(steps):
            params = theta.clone().requires_grad_(True)
            biplanar_edge_loss(*render_pair(se3_exp(params)), xrayA, xrayB).sum().backward()
            grad = params.grad.detach()
            grad = torch.cat([grad[:, :3].clamp(-0.25, 0.25), grad[:, 3:].clamp(-2.5, 2.5)], 1)
            lr = base_lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(step, horizon) / horizon)))
            step += 1
            exp_avg = exp_avg.lerp(grad, 1 - beta1)
            exp_avg_sq = exp_avg_sq * beta2 + (1 - beta2) * grad * grad
            denom = exp_avg_sq.sqrt() / math.sqrt(1 - beta2 ** step) + 1e-8
            theta = theta - (lr / (1 - beta1 ** step)) * exp_avg / denom
        with torch.no_grad():
            previous = biplanar_edge_loss(*render_pair(se3_exp(theta)), xrayA, xrayB)
    order = torch.argsort(previous, stable=True)
    return theta[order].detach(), previous[order].detach()


# ------------------------------------------------------------------------------------ NanoDRR calibration

def _ncc_2d(a, b):
    a0 = a.float().flatten()
    b0 = b.float().flatten()
    a0 = a0 - a0.mean()
    b0 = b0 - b0.mean()
    return float((a0 * b0).sum() / (a0.norm() * b0.norm() + 1e-8))


def calibrate_nanodrr_pair(ct, drrA, poseA, intrA, drrB, poseB, intrB, min_ncc):
    """Match NanoDRR to DiffDRR's detector frame: principal-point signs and half-voxel isocentre offsets.

    ``ct`` is a NanoDRR Subject on the working device, ``drr*`` DiffDRR modules, ``pose*`` two fixed
    RigidTransforms and ``intr*`` dicts (sdd, delx, x0, y0, H). Returns (nanoA, nanoB, isocentre, ncc)
    and raises when the best mean NCC of the two views is below ``min_ncc``.
    """
    from nanodrr.camera import make_k_inv
    from nanodrr.drr import DRR as NanoDRR

    iso = ct.isocenter.to(dtype=torch.float32)
    device = iso.device
    C_cam = C_CAM_NANO_TO_DIFF.to(device)
    vox_sp = getattr(ct, 'spacing', torch.ones(3, device=device))
    vox_sp = torch.as_tensor(vox_sp, device=device, dtype=torch.float32).flatten()[:3]
    H = int(intrA['H'])
    backend = 'torch' if device.type != 'cuda' else 'auto'
    offsets = torch.tensor([[ix, iy, iz] for ix in (-0.5, 0.0, 0.5) for iy in (-0.5, 0.0, 0.5) for iz in (-0.5, 0.0, 0.5)],
                           device=device, dtype=torch.float32) * vox_sp.unsqueeze(0)
    iso_batch = iso.unsqueeze(0) + offsets
    with torch.no_grad():
        refs = drrA(poseA), drrB(poseB)
        best_ncc, best = -1.0, None
        for x_sign, y_sign in itertools.product((1.0, -1.0), repeat=2):
            renderers, images = [], []
            for pose, intr in ((poseA, intrA), (poseB, intrB)):
                k_inv = make_k_inv(sdd=float(intr['sdd']), delx=float(intr['delx']), dely=float(intr['delx']),
                                   x0=x_sign * float(intr['x0']), y0=y_sign * float(intr['y0']), height=H, width=H).to(device)
                nano = NanoDRR(k_inv=k_inv, sdd=torch.tensor([float(intr['sdd'])], device=device), height=H, width=H)
                rt = torch.eye(4, device=device, dtype=torch.float32).unsqueeze(0).repeat(len(iso_batch), 1, 1)
                rt[:, :3, :3] = pose.matrix[0][:3, :3] @ C_cam
                rt[:, :3, 3] = pose.matrix[0][:3, 3].unsqueeze(0) + iso_batch
                renderers.append(nano)
                # three offsets at a time: all 27 at once needs more than 10 GB at 256 pixels
                images.append(torch.cat([nano(ct, part, n_samples=500, backend=backend) for part in rt.split(3)]))
            for m in range(len(iso_batch)):
                value = 0.5 * (_ncc_2d(images[0][m:m + 1], refs[0]) + _ncc_2d(images[1][m:m + 1], refs[1]))
                if value > best_ncc:
                    best_ncc, best = value, (*renderers, iso_batch[m].clone())
    if best is None or best_ncc < min_ncc:
        raise RuntimeError(f'NanoDRR calibration against DiffDRR failed: best NCC {best_ncc:.4f} < {min_ncc}')
    return (*best, best_ncc)
