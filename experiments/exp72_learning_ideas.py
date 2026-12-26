"""Experiment 72: three small tests of Fourier rendering with a learned initializer (docs/plans/2026-12-26-exp72-learning-ideas.md).

  1. short training: XVR networks with 0 to 500 updates, then the Fourier-first two-view search
  2. the search teaches the network: 200 updates with a few X-rays labelled by the search
  3. learned frequency weights in the coarse search, for starts far outside its rotation grid

The registration is exp66's worker. Its tiers, rotation grid and edge images are replaced from outside (`customise`), in the process
that runs it, so exp54's hashed sources stay as they are.

  run        one task of a kernel: a whole patient (ideas 1 and 2), the learned weights, or one pair of idea 3
  aggregate  the plan's rules
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
import time
import zipfile

from experiments import exp67_capture_studies as exp67

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = 'DFVR-EXP72-LEARNING-IDEAS-1'
PLAN = 'docs/plans/2026-12-26-exp72-learning-ideas.md'
ARCHIVE = 'docs/evidence/2026-12-20-exp67-summary.json'
INVENTORY = 'outputs/coverage-20261130/acquisition-v4/roster.json'
SEED = 20261226
SUCCESS_MM = 2.0
PATIENTS = tuple([('deepfluoro', f'subject0{i}') for i in range(2, 7)] + [('femur', f'subject0{i}') for i in range(2, 6)])
BORDERLINE = ('femur', 'subject04')  # ends close to 2 mm from every start (exp71)
BUDGETS, SMOKE_BUDGETS = (0, 50, 100, 200, 500), (0, 50)
ADAPT_UPDATES, BATCH = 200, 16
VARIANTS = ('plain', 'flat', 'learned')
WIDE_DEG, TIERS = 35.0, ('far-45', 'far-60')
KNOTS, STARTS_PER_PAIR, NEGATIVES, FIT_STEPS = 12, 6, 160, 300
# The plan's rules.
SHORT, LOST, RATIO, PATIENTS_BETTER, GAIN = 200, 3, 0.75, 6, 5


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as f:
        json.dump(value, f, indent=1, allow_nan=False)


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


# ------------------------------------------------------------------------------------------ pairs and starts

def first_views(axes):
    """The X-rays the search labels: four, or two of five. The first of the sequence, then always the one whose viewing direction
    ({view: optical axis}) is farthest from those already chosen. Only camera metadata decide."""
    views = sorted(axes)
    chosen = views[:1]
    while len(chosen) < min(4, len(views) // 2):
        chosen.append(max((v for v in views if v not in chosen), key=lambda v: min(exp67.separation(axes[v], axes[c]) for c in chosen)))
    return sorted(chosen)


def excluded_views(dataset, subject):
    entry = next(i for i in read_json(ROOT / INVENTORY)['inventory'] if (i['dataset'], i['subject']) == (dataset, subject))
    return set(entry.get('excluded_views') or ())


def rosters(patient, budgets, base, excluded=(), seed=None):
    """Two exp67 rosters of one patient: every archived pair with one start per training length, and the first X-rays paired
    among themselves with the start of the longest training. ``budgets``: {updates: {view: dict(pose, mtre_mm)}}."""
    if seed is None:
        from experiments.coverage import case_seed as seed
    dataset, subject = patient

    def start(updates, view):
        p = budgets[updates][view]
        return dict(view=view, initial_pose=p['pose'], init_mtre_mm=p['mtre_mm'], checkpoint_sha256=None, xvr_single_view_mtre_mm=None, reference_update=None)
    pairs = [c for c in base['cases'] if (c['dataset'], c['subject']) == patient]
    lengths = [dict({k: v for k, v in c.items() if k != 'starts'}, starts={f'b{b}': start(b, c['views'][0]) for b in sorted(budgets)}) for c in pairs]
    axes = {v: base['axes'][f'{dataset}/{subject}'][v] for v in (c['views'][0] for c in pairs) if v not in excluded}
    first = first_views(axes)
    axes = {v: axes[v] for v in first}
    taught = []
    for view in first:
        second, angle, rule = exp67.partner(view, axes, dataset)
        taught.append(dict(id=f'{dataset}_{subject}_{view}-{second}', dataset=dataset, subject=subject, views=[view, second], angle_deg=angle, rule=rule,
                           seed=seed(dataset, subject, [view, second]), starts={f'b{max(budgets)}': start(max(budgets), view)}))
    return dict(schema='DFVR-EXP72-ROSTER-1', cases=lengths), dict(schema='DFVR-EXP72-ROSTER-1', cases=taught)


def customise(P, tiers=None, wide=False, label=''):
    """exp66's running protocol with other tiers (one start each), or with idea 3's tiers and rotation grid."""
    P = dict(P)
    if tiers:
        _, _, _, deg, mm = P['tiers'][0]
        P['tiers'] = [(name, 0.0, 0.0, deg, mm) for name in tiers]
    if wide:
        P['exp67'] = dict(P['exp67'], arm_tiers={exp67.HYBRID: TIERS})
        P['sds'] = dict(P['sds'], rotation_deg=WIDE_DEG)
    P['sha256'] = hashlib.sha256(json.dumps([P['sha256'], P['tiers'], P['sds'], label]).encode()).hexdigest()
    return P


# ------------------------------------------------------------------------------------------ idea 3: frequency weights

def gain(log_weights, shape):
    """Radial gain on the FFT grid: exp of the piecewise-linear function through the knots, from zero to the Nyquist frequency."""
    import torch
    fy, fx = (torch.fft.fftfreq(n, device=log_weights.device) for n in shape)
    r = ((fy[:, None] ** 2 + fx[None] ** 2).sqrt() / 0.5).clamp(max=1) * (len(log_weights) - 1)
    low = r.floor().long().clamp(max=len(log_weights) - 2)
    return torch.exp(torch.lerp(log_weights[low], log_weights[low + 1], r - low))


def weighted_field(field, log_weights):
    """The search's edge images with sqrt(gain) on their spectrum, so that a correlation of two of them carries the gain."""
    import torch

    def weighted(images):
        f = field(images)
        return torch.fft.ifft2(torch.fft.fft2(f) * gain(log_weights.to(f.device), f.shape[-2:]).sqrt())
    return weighted


def edge_score(field, targets):
    """One minus the mean normalized correlation of the edge images at zero shift."""
    references = [field(t) for t in targets]

    def score(views):
        total = 0.
        for reference, image in zip(references, views, strict=True):
            moving = field(image)
            norm = reference.abs().square().sum((-2, -1)).sqrt() * moving.abs().square().sum((-2, -1)).sqrt()
            total = total + (reference.conj() * moving).real.sum((-2, -1)) / norm.clamp(min=1e-12)
        return 1 - total / len(references)
    return score


def install_weights(module, log_weights):
    """Make spectral_search use weighted edge images for its shifts and its score."""
    pool, field = module.spectral_pool, weighted_field(module.edge_field, log_weights)

    def weighted_pool(render, targets, score, *args, **kwargs):
        return pool(render, targets, edge_score(field, targets), *args, **kwargs)
    module.edge_field, module.spectral_pool = field, weighted_pool


def hypothesis_scores(g, target, moving):
    """Best normalized correlation over all shifts, averaged over the views. Spectra: target (V,h,w), moving (N,V,h,w)."""
    import torch
    area = target.shape[-2] * target.shape[-1]
    peak = torch.fft.ifft2(g * target * moving.conj()).real.flatten(-2).amax(-1)
    norm = ((g * target.abs().square()).sum((-2, -1)) * (g * moving.abs().square()).sum((-2, -1))).sqrt() / area
    return (peak / norm.clamp(min=1e-12)).mean(-1)


def fit(samples, steps=FIT_STEPS, batch=8, lr=0.05, seed=SEED):
    """Log weights that rank the right rotations of ``samples`` [(target, moving, right)] above the others."""
    import torch
    device = samples[0][0].device
    weights = torch.zeros(KNOTS, device=device, requires_grad=True)
    log_scale = torch.tensor(math.log(20.0), device=device, requires_grad=True)
    optimizer, generator = torch.optim.Adam([weights, log_scale], lr=lr), torch.Generator().manual_seed(seed)
    for _ in range(steps):
        g, loss = gain(weights, samples[0][0].shape[-2:]), 1e-3 * weights.square().sum()
        for i in torch.randperm(len(samples), generator=generator)[:batch].tolist():
            target, moving, right = samples[i]
            logits = hypothesis_scores(g, target, moving) * log_scale.exp()
            loss = loss + (logits.logsumexp(0) - logits[right].logsumexp(0)) / min(batch, len(samples))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return (weights - weights.mean()).detach()


def top_right(samples, log_weights):
    """Share of samples whose best-scored rotation is a right one."""
    g = gain(log_weights, samples[0][0].shape[-2:])
    return sum(bool(right[hypothesis_scores(g, t, m).argmax()]) for t, m, right in samples) / len(samples)


def rotation_samples(case, P, folder, linear, device):
    """Spectra of the edge images for random starts of one pair: the two X-rays, and renderings at right and wrong rotations."""
    import numpy as np
    import torch
    from diffdrr.data import read
    from diffdrr.pose import convert
    from experiments.exp32_reviewer_rebuttal_gpu import _load_deepfluoro_view, _se3_exp
    from experiments.spectral_search import edge_field, rotation_grid
    from src.fvr.cone_beam_fvr import PerspectiveSlabFVR
    p, H = P['parameters'], P['height'] // P['sds']['height_div']
    subject = read(str(folder / 'volume.nii.gz'), orientation='AP')
    views = [_load_deepfluoro_view(subject, str(folder), v, H=H, device=device, already_linearized=linear) for v in case['views']]
    pou = PerspectiveSlabFVR.from_diffdrr_subject(subject, grid_blocks=tuple(p['screen_grid']), block_res=p['block_res'], pad_mult=p['padding'],
                                                  use_triton=True).to(device)
    pou.to_precision(torch.bfloat16)
    lattices = [pou.cache_diffdrr_geometry(v[2], H) for v in views]
    reference, relative = views[0][0].matrix, views[0][0].matrix.inverse() @ views[1][0].matrix
    target = torch.stack([torch.fft.fft2(edge_field(v[1]))[0] for v in views])
    grid = rotation_grid(WIDE_DEG, P['sds']['step_deg'], device=device)
    theta = torch.cat([grid, torch.zeros_like(grid)], 1)
    rotations = _se3_exp(theta)[:, :3, :3]
    rng, samples = np.random.default_rng([SEED, case['seed']]), []
    while len(samples) < STARTS_PER_PAIR:
        move = torch.tensor(np.r_[rng.uniform(-0.6, 0.6, 3), rng.uniform(-60, 60, 3)][None], device=device, dtype=torch.float32)
        start = convert(move[:, :3], move[:, 3:], parameterization='euler_angles', convention='ZYX').matrix @ reference
        needed = (reference @ start.inverse())[0, :3, :3]
        angle = torch.rad2deg((((rotations * needed).sum((-2, -1)) - 1) / 2).clamp(-1, 1).acos())
        right = angle <= P['sds']['step_deg']
        if not right.any():
            continue  # outside the grid: no rotation of the search could be the right one
        wrong = torch.nonzero(angle > 2 * P['sds']['step_deg'])[:, 0].cpu().numpy()
        chosen = torch.cat([torch.nonzero(right)[:, 0], torch.tensor(rng.choice(wrong, NEGATIVES, replace=False), device=device)])
        spectra = []
        with torch.no_grad():
            for part in theta[chosen].split(64):
                moved = _se3_exp(part) @ start
                images = (pou._forward_from_lattice(moved, lattices[0]), pou._forward_from_lattice(moved @ relative, lattices[1]))
                spectra.append(torch.stack([torch.fft.fft2(edge_field(i)) for i in images], 1))
        samples.append((target, torch.cat(spectra), right[chosen]))
    return samples


def learn(args):
    """Leave-one-patient-out weights for the 11 pairs."""
    import torch
    from experiments.exp52_refinement_budget import load_case
    from experiments.exp66_bone_pipeline import cases, exp54_protocol
    from experiments.learning_protocol import verify_development_inputs
    P, device, samples, begun = exp54_protocol(), torch.device('cuda:0'), {}, time.perf_counter()
    for case_id in cases():
        dataset = case_id.split('_', 1)[0]
        case = load_case(dataset, case_id)
        verify_development_inputs(args.data_root, dataset, case['subject'], case['views'])
        samples[dataset, case['subject']] = rotation_samples(case, P, args.data_root / dataset / case['subject'], (dataset, case['subject']) == BORDERLINE, device)
        torch.cuda.empty_cache()
        print('SAMPLES', case_id, round(time.perf_counter() - begun), flush=True)
    if len(samples) != 11:
        raise ValueError('The pairs must come from 11 patients')
    out = {}
    for patient, mine in samples.items():
        weights = fit([s for other, group in samples.items() if other != patient for s in group], FIT_STEPS)
        out['-'.join(patient)] = dict(log_weights=weights.tolist(), top_right_flat=top_right(mine, torch.zeros_like(weights)), top_right_learned=top_right(mine, weights))
        print('WEIGHTS', patient, out['-'.join(patient)], round(time.perf_counter() - begun), flush=True)
    write(args.output / 'weights.json', dict(schema=SCHEMA, patients=out, seconds=time.perf_counter() - begun))


def search(args):
    """exp66's Fourier-first worker for one pair, with the starts of a roster or the weights of one variant."""
    from experiments import exp66_bone_pipeline as exp66, spectral_search
    protocol = exp66.exp54_protocol
    if args.roster:
        os.environ.update(DFVR_EXP67='views', DFVR_EXP67_ROSTER=str(args.roster.resolve()))
        tiers = list(next(c for c in read_json(args.roster)['cases'] if c['id'] == args.case_id)['starts'])
        exp66.exp54_protocol = lambda: customise(protocol(), tiers=tiers)
    else:
        os.environ['DFVR_EXP67'] = 'range'
        exp66.exp54_protocol = lambda: customise(protocol(), wide=True, label=args.variant)
        if args.variant != 'plain':
            import torch
            learned = read_json(args.weights)['patients']['-'.join(args.case_id.split('_')[:2])]['log_weights']
            install_weights(spectral_search, torch.tensor(learned if args.variant == 'learned' else [0.0] * KNOTS))
    exp66.worker(argparse.Namespace(case_id=args.case_id, arm=exp67.HYBRID, data_root=args.data_root, output=args.output, smoke=args.smoke))


# ------------------------------------------------------------------------------------------ ideas 1 and 2: networks

class Patient:
    """XVR's trainer, the Fourier training images and the acquired X-rays of one patient."""

    def __init__(self, args):
        import torch
        from diffdrr.data import read
        from experiments.exp36_xvr_learning import PROFILES
        from experiments.learning_protocol import safe_foundation_checkpoint, use_upstream
        use_upstream(args.shared / 'xvr')
        import xvr.model.trainer as module
        self.module, self.dataset, self.subject = module, *args.case_id.split('-')
        self.folder = args.data_root / self.dataset / self.subject
        self.views = self.checked_views(args.data_root)
        args.private.mkdir(parents=True, exist_ok=True)
        self.foundation, self.output, self.profile = args.private / 'foundation.pt', args.output, PROFILES[self.dataset]
        if not self.foundation.exists():
            safe_foundation_checkpoint(args.shared / 'foundation.pth', self.foundation)
        self.volume, self.inputs, self.contrast = read(str(self.folder / 'volume.nii.gz'), orientation='AP'), None, [None]
        self.fiducials = torch.load(self.folder / 'fiducials.pt', weights_only=True, map_location='cpu').float().cuda()

    def checked_views(self, data_root):
        """The acquired X-rays, once every input is the pinned one."""
        from experiments.learning_protocol import subject_identity, verify_development_inputs, verify_warp
        views = subject_identity(self.dataset, self.subject)['views']
        verify_development_inputs(data_root, self.dataset, self.subject, views)
        verify_warp(self.folder / 'warp.txt', self.dataset, self.subject)
        return views

    def trainer(self, updates, state=None):
        """exp50's pose-only recipe with a schedule of ``updates``; the images come from PoU-FVR."""
        from experiments.training_inputs import make_inputs
        keys = ('alphamin', 'alphamax', 'betamin', 'betamax', 'gammamin', 'gammamax', 'txmin', 'txmax', 'tymin', 'tymax', 'tzmin', 'tzmax', 'sdd', 'height', 'delx')
        t = self.module.Trainer(
            volpath=str(self.folder / 'volume.nii.gz'), maskpath=None, outpath=str(self.output), model_name='resnet34', pretrained=False, norm_layer='groupnorm',
            orientation='AP', reverse_x_axis=False, lr=.001, batch_size=BATCH, n_total_itrs=max(updates, 1), n_warmup_itrs=10, n_grad_accum_itrs=1, n_samples=500,
            num_workers=0, ckptpath=str(self.foundation), warp=str(self.folder / 'warp.txt'), weight_ncc=0., weight_geo=.01, weight_dice=0., weight_haus=0.,
            p_augmentation=.333, geodesic_only=True, **{k: self.profile[k] for k in keys})
        t.lossfn = getattr(t.lossfn, '_orig_mod', t.lossfn)
        if state is not None:
            t.model.load_state_dict(state)
        self.inputs = self.inputs or make_inputs('pose-fourier', self.volume, t.drr, t.img_threshold)
        t.render_samples = lambda tmp, seg, world2grid, pose: self.inputs(tmp, pose.matrix, self.contrast[0])
        return t

    def density(self, volume, contrast):
        self.contrast[0] = float(contrast)
        return volume  # PoU-FVR's two cached volumes give the exact contrast

    def xray(self, view):
        from xvr.io import read_xray
        from experiments.validation_protocol import read_network_xray
        return read_network_xray(read_xray, self.folder / 'xrays' / f'{view}.dcm', self.dataset, self.subject, self.profile['crop'])

    def error(self, matrix, view):
        import torch
        from diffdrr.pose import RigidTransform
        from experiments.exp36_xvr_learning import compute_mtre_batch
        reference = torch.load(self.folder / 'xrays' / f'{view}.pt', weights_only=True, map_location='cpu')['pose'].float().cuda().reshape(1, 4, 4)
        return float(compute_mtre_batch(RigidTransform(matrix.reshape(1, 4, 4)), RigidTransform(reference), self.fiducials).item())

    def predict(self, trainer, views):
        from xvr.model.inference import _correct_pose, predict_pose
        trainer.model.eval()
        out = {}
        for view in views:
            image, intrinsics = self.xray(view)
            pose = _correct_pose(predict_pose(trainer.model, trainer.config, image.cpu(), **intrinsics), str(self.folder / 'warp.txt'), str(self.folder / 'volume.nii.gz'), invert=False)
            out[view] = dict(pose=pose.matrix.detach().cpu().reshape(4, 4).tolist(), mtre_mm=self.error(pose.matrix.detach(), view))
        trainer.model.train()
        return out


def seed_all(seed=SEED):
    import random
    import numpy as np
    import torch
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)


def networks(args):
    """One network per training length, and its predictions on every acquired X-ray."""
    import torch
    from experiments.native_density_cache import density_patch
    begun, patient = time.perf_counter(), Patient(args)
    budgets, out = SMOKE_BUDGETS if args.smoke else BUDGETS, {}
    with density_patch(patient.module, patient.density):
        for updates in budgets:
            seed_all()
            trainer = patient.trainer(updates)
            torch.cuda.synchronize()
            start, losses = time.perf_counter(), []
            for step in range(updates):
                losses.append(trainer.step(step, None)[0]['dgeo'])
            torch.cuda.synchronize()
            seconds = time.perf_counter() - start
            if not all(map(math.isfinite, losses)):
                raise ValueError(f'{updates} updates: nonfinite training')
            views = patient.predict(trainer, patient.views)
            out[str(updates)] = dict(training_s=seconds, views=views, last_dgeo_mm=median(losses[-20:]) if losses else None)
            print('NETWORK', args.case_id, updates, round(seconds, 1), round(median(v['mtre_mm'] for v in views.values()), 1), flush=True)
            if updates == max(budgets):
                torch.save(trainer.model.state_dict(), args.private / 'longest.pt')
            elif updates == 0:  # first-use compilation happens here, not in a timed run
                for step in range(2):
                    trainer.step(step, None)
            del trainer
            torch.cuda.empty_cache()
    write(args.output / 'networks.json', dict(schema=SCHEMA, patient=args.case_id, budgets=out, gpu=torch.cuda.get_device_name(0), seconds=time.perf_counter() - begun))


def labelled_images(patient, labels, trainer):
    """The labelled X-rays as XVR's network gets them, before augmentation: (K,1,h,h) images and (K,4,4) poses."""
    import torch
    from torchvision.transforms.functional import center_crop, resize
    from xvr.model.inference import _resample_xray
    from xvr.utils import Standardize
    images, height = [], trainer.config['height']
    for view in labels:
        image, intrinsics = patient.xray(view)
        image, h, w = _resample_xray(image.cpu(), *(intrinsics[k] for k in ('sdd', 'delx', 'dely', 'x0', 'y0')), trainer.config)
        images.append(resize(Standardize()(center_crop(image, (min(h, w),) * 2)), [height, height], antialias=True))
    return torch.cat(images).float().cuda(), torch.tensor([labels[v]['pose'] for v in labels], dtype=torch.float32, device='cuda')


def check_starts(trainer, images, labels, tolerance=0.1):
    """The prepared X-rays and the training frame must reproduce the predictions the labels were found from."""
    import torch
    trainer.model.eval()
    with torch.no_grad():
        again = trainer.model(trainer.transforms.transforms[-1](images)).compose(trainer.reframe).matrix.cpu()
    trainer.model.train()
    difference = float((again - torch.tensor([v['start'] for v in labels.values()])).abs().max())
    if not difference <= tolerance:
        raise ValueError(f'Labelled X-rays reproduce their predictions only to {difference:.3f}')
    return difference


def adapt_step(trainer, patient, real):
    """XVR's pose-only step; with ``real`` = (images, poses) those replace the last images of the batch. XVR scales
    intensities per call, so every X-ray is prepared on its own, as at inference. The X-rays draw their random changes from a
    copy of the random state: the synthetic images stay those of the control."""
    import torch
    from diffdrr.pose import RigidTransform
    m = patient.module
    volume, _, world2grid, offset = trainer.load(None, torch.float32, torch.device('cuda'))
    pose = m.get_random_pose(**trainer.pose_distribution).cuda().compose(offset)
    density = patient.density(volume, trainer.contrast_distribution.sample().item())
    with torch.no_grad():
        images, _, keep = trainer.render_samples(density, None, world2grid, pose)
    matrices, count = pose.matrix, len(real[0]) if real else 0
    x = trainer.transforms(trainer.augmentations(images))
    if real:
        with torch.random.fork_rng():
            x = torch.cat([x[:BATCH - count], *(trainer.transforms(trainer.augmentations(i[None])) for i in real[0])])
        matrices, keep = torch.cat([matrices[:BATCH - count], real[1]]), torch.cat([keep[:BATCH - count], keep.new_ones(count)])
    predicted = trainer.model(x).compose(trainer.reframe)
    distance = trainer.lossfn.geodesic(RigidTransform(matrices), predicted)[2]
    loss = (trainer.lossfn.weight_geo * distance * keep).sum() / keep.sum().clamp(min=1)
    loss.backward()
    m.adaptive_clip_grad_(trainer.model.parameters())
    trainer.optimizer.step()
    trainer.scheduler.step()
    trainer.optimizer.zero_grad()
    return loss.item()


def adapt(args):
    """Continue the longest-trained network with and without the X-rays that the search has registered."""
    import torch
    labels = read_json(args.labels)
    patient = Patient(args)
    state = torch.load(args.private / 'longest.pt', weights_only=True, map_location='cuda')
    updates, out = 20 if args.smoke else ADAPT_UPDATES, {}
    for arm in ('control', 'adapted'):
        seed_all()
        trainer = patient.trainer(updates, state)
        real = labelled_images(patient, labels, trainer) if arm == 'adapted' else None
        difference = check_starts(trainer, real[0], labels) if real else None
        start = time.perf_counter()
        losses = [adapt_step(trainer, patient, real) for _ in range(updates)]
        torch.cuda.synchronize()
        if not all(map(math.isfinite, losses)):
            raise ValueError(f'{arm}: nonfinite training')
        out[arm] = dict(training_s=time.perf_counter() - start, views=patient.predict(trainer, patient.views), last_loss=median(losses[-20:]), start_difference=difference)
        print('ADAPT', args.case_id, arm, round(median(v['mtre_mm'] for k, v in out[arm]['views'].items() if k not in labels), 1), flush=True)
        del trainer
        torch.cuda.empty_cache()
    write(args.output / 'adapt.json', dict(schema=SCHEMA, patient=args.case_id, labels=labels, arms=out))


# ------------------------------------------------------------------------------------------ one task of a kernel

def fetch_shared(folder):
    """XVR's pinned source and its public foundation network, once per session."""
    from huggingface_hub import hf_hub_download
    from experiments.learning_protocol import FOUNDATION_REVISION, XVR_REVISION
    folder.mkdir(parents=True)
    subprocess.run(['git', 'clone', '-q', '--filter=blob:none', '--no-checkout', 'https://github.com/eigenvivek/xvr.git', str(folder / 'xvr')], check=True)
    subprocess.run(['git', 'checkout', '-q', XVR_REVISION], cwd=folder / 'xvr', check=True)
    (folder / 'foundation.pth').write_bytes(Path(hf_hub_download('eigenvivek/xvr', 'wbct/model.pth', revision=FOUNDATION_REVISION, token=False)).read_bytes())


def child(args, command, output, *extra, module='experiments.exp72_learning_ideas'):
    """A step in its own process; its log lies beside its output. Returns the exit code."""
    cmd = [sys.executable, '-u', '-m', module, command, '--data-root', str(args.data_root), '--output', str(output), *map(str, extra)]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(args.gpu_index), WANDB_MODE='disabled')
    from experiments.allocator_training_protocol import CACHES
    for key in CACHES:
        (args.cache_root / key).mkdir(parents=True, exist_ok=True)
        env[key] = str(args.cache_root / key)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.with_name(output.name + '.log').open('x') as log:
        code = subprocess.call(cmd + (['--smoke'] if args.smoke else []), env=env, stdout=log, stderr=subprocess.STDOUT)
    if code:
        print(output.with_name(output.name + '.log').read_text()[-1500:], flush=True)
    return code


def run_patient(args, folder):
    shared, private = args.data_root.parent / 'exp72-shared', args.data_root.parent / 'exp72-private' / f"{'smoke' if args.smoke else 'full'}-{args.case_id}"
    if args.smoke:
        fetch_shared(shared)
    model = ['--case-id', args.case_id, '--shared', shared, '--private', private]
    codes = dict(networks=child(args, 'networks', folder / 'networks', *model))
    if codes['networks']:
        return codes
    patient = tuple(args.case_id.split('-'))
    trained = {int(k): v['views'] for k, v in read_json(folder / 'networks' / 'networks.json')['budgets'].items()}
    lengths, taught = rosters(patient, trained, read_json(ROOT / exp67.ROSTER), excluded_views(*patient))
    write(folder / 'lengths.json', lengths)
    write(folder / 'taught.json', taught)
    labels = {}
    for name, roster in (('taught', taught), ('lengths', lengths)):
        for case in roster['cases'][:1] if args.smoke and name == 'lengths' else roster['cases']:
            out = folder / name / case['id']
            codes[f"{name}/{case['id']}"] = child(args, 'search', out, '--case-id', case['id'], '--roster', folder / f'{name}.json')
            if name == 'taught' and not codes[f"{name}/{case['id']}"]:
                row = read_json(out / 'result.json')['rows'][0]
                if row['status'] == 'complete':
                    labels[case['views'][0]] = dict(pose=row['final_pose'], mtre_mm=row['final_mtre_mm'], start=case['starts'][row['tier']]['initial_pose'])
        if name == 'taught' and labels:
            write(folder / 'labels.json', labels)
            codes['adapt'] = child(args, 'adapt', folder / 'adapt', *model, '--labels', folder / 'labels.json')
    return codes


def run(args):
    folder = args.output / args.study / args.case_id
    folder.mkdir(parents=True, exist_ok=False)
    weights = args.output.parent / 'smoke' / 'weights' / 'all' / 'learn' / 'weights.json'
    if args.study == 'patient':
        codes = run_patient(args, folder)
    elif args.study == 'weights':
        codes = dict(learn=child(args, 'learn', folder / 'learn'))
        if not codes['learn']:
            codes['search'] = child(args, 'search', folder / 'search', '--case-id', 'femur_subject02_06-17', '--variant', 'learned', '--weights', weights)
    else:
        codes = dict(search=child(args, 'search', folder / 'search', '--case-id', args.case_id, '--variant', args.study.removeprefix('range-'), '--weights', weights))
    write(folder / 'complete.json', dict(schema=SCHEMA, study=args.study, case_id=args.case_id, smoke=args.smoke, codes=codes))
    print('EXP72_TASK', args.study, args.case_id, {k: v for k, v in codes.items() if v} or 'ok', flush=True)
    if any(codes.values()) or (args.study == 'patient' and 'adapt' not in codes):
        raise SystemExit(f'{args.case_id}: a step failed; logs retained')


# ------------------------------------------------------------------------------------------ analysis

def ok(row):
    return row is not None and row.get('status') == 'complete' and row['final_mtre_mm'] < SUCCESS_MM


def fixed_correction(labels):
    """The mean rigid correction label @ start^-1 in the CT frame: mean rotation (nearest orthogonal), median translation."""
    import numpy as np
    moves = [np.array(v['pose'], float).reshape(4, 4) @ np.linalg.inv(np.array(v['start'], float).reshape(4, 4)) for v in labels.values()]
    U, _, W = np.linalg.svd(np.mean([m[:3, :3] for m in moves], 0))
    out = np.eye(4)
    out[:3, :3], out[:3, 3] = U @ np.diag([1, 1, np.linalg.det(U @ W)]) @ W, np.median([m[:3, 3] for m in moves], 0)
    return out


def mtre(pose, reference, fiducials):
    import numpy as np
    moved = np.c_[fiducials, np.ones(len(fiducials))] @ (np.array(pose, float).reshape(4, 4) @ np.linalg.inv(np.array(reference, float).reshape(4, 4))).T
    return float(np.linalg.norm(moved[:, :3] - fiducials, axis=1).mean())


def judge_lengths(rows, references):
    """``rows``: {(patient, view): {updates: row or None}}; ``references``: {name: {(patient, view): success}}."""
    if set(rows) != set(next(iter(references.values()))) or len(rows) != 91:
        raise ValueError('Idea 1 must cover the 91 archived pairs')
    clear = [k for k in rows if k[0] != BORDERLINE]
    out = {str(b): dict(success=sum(ok(rows[k][b]) for k in clear), n=len(clear), borderline=sum(ok(rows[k][b]) for k in rows if k not in clear),
                        start_mm=median(rows[k][b]['init_mtre_mm'] for k in clear if rows[k][b])) for b in BUDGETS}
    passing = [b for b in BUDGETS if b <= SHORT and out[str(b)]['success'] >= len(clear) - LOST]
    return dict(passed=bool(passing), shortest=min(passing, default=None), lengths=out, reference={n: sum(r[k] for k in clear) for n, r in references.items()})


def judge_taught(errors):
    """``errors``: {patient: {arm: [mTRE on the other X-rays]}}."""
    if set(errors) != set(PATIENTS):
        raise ValueError('Idea 2 must cover the nine patients')
    arms = ('before', 'fixed', 'control', 'control_fixed', 'adapted')
    pooled = {a: median(x for e in errors.values() for x in e[a]) for a in arms}
    better = sum(median(e['adapted']) < median(e['control']) for e in errors.values())
    return dict(passed=pooled['adapted'] <= RATIO * pooled['control'] and pooled['adapted'] < min(pooled['fixed'], pooled['control_fixed']) and better >= PATIENTS_BETTER,
                median_mm=pooled, patients_better=better, n=sum(len(e['before']) for e in errors.values()),
                per_patient={'/'.join(p): {a: median(e[a]) for a in arms} for p, e in errors.items()})


def judge_weights(success):
    """``success``: {variant: {(case, tier, start): bool}}, with the archived narrow search as `archived`."""
    if len({frozenset(s) for s in success.values()}) != 1 or len(success['learned']) != 88:
        raise ValueError('Idea 3 must cover the same 88 starts in every arm')
    tiers = sorted({(k[0].split('_')[0], k[1]) for k in success['learned']})
    net = {v: sum(success['learned'].values()) - sum(success[v].values()) for v in ('plain', 'flat')}
    return dict(passed=min(net.values()) >= GAIN, net_gain=net, success={v: sum(s.values()) for v, s in success.items()},
                by_tier={v: {' '.join(t): sum(x for k, x in s.items() if (k[0].split('_')[0], k[1]) == t) for t in tiers} for v, s in success.items()})


def aggregate(args):
    import numpy as np
    import torch
    out = dict(schema=SCHEMA, plan=PLAN)
    if args.starts:
        z = zipfile.ZipFile(args.starts)
        roster = read_json(ROOT / exp67.ROSTER)
        archived = {(tuple(r['case_id'].split('_')[:2]), r['case_id'].split('_')[2].split('-')[0], r['tier']): r['arms'][exp67.HYBRID]['success'] for r in read_json(args.archived)['rows'] if r['study'] == 'views'}
        rows, errors = {}, {}
        for patient in PATIENTS:
            base = f"full/patient/{'-'.join(patient)}/"
            found = {n.split('/')[-2]: json.loads(z.read(n))['rows'] for n in z.namelist() if n.startswith(base + 'lengths/') and n.endswith('/result.json')}
            for case in (c for c in roster['cases'] if (c['dataset'], c['subject']) == patient):
                mine = {r['tier']: r for r in found.get(case['id'], [])}
                rows[patient, case['views'][0]] = {b: mine.get(f'b{b}') for b in BUDGETS}
            a, trained = json.loads(z.read(base + 'adapt/adapt.json')), json.loads(z.read(base + 'networks/networks.json'))['budgets'][str(max(BUDGETS))]['views']
            folder, control = args.camera_root / '/'.join(patient), a['arms']['control']['views']
            fixes = [fixed_correction(a['labels']), fixed_correction({v: dict(pose=x['pose'], start=control[v]['pose']) for v, x in a['labels'].items()})]
            fiducials = torch.load(folder / 'fiducials.pt', weights_only=True).double().reshape(-1, 3).numpy()
            first = {c['views'][0] for c in json.loads(z.read(base + 'taught.json'))['cases']}  # also those without a label
            others = [v for v in trained if v not in first]
            reference = {v: torch.load(folder / 'xrays' / f'{v}.pt', weights_only=True)['pose'].double().reshape(4, 4).numpy() for v in others}
            errors[patient] = dict(before=[trained[v]['mtre_mm'] for v in others], **{
                name: [mtre(fix @ np.array(views[v]['pose'], float).reshape(4, 4), reference[v], fiducials) for v in others]
                for name, fix, views in (('fixed', fixes[0], trained), ('control_fixed', fixes[1], control))},
                                   **{arm: [a['arms'][arm]['views'][v]['mtre_mm'] for v in others] for arm in ('control', 'adapted')})
        out['idea1'] = judge_lengths(rows, {name: {k: archived[(*k, name)] for k in rows} for name in ('native', 'fourier')})
        out['idea2'] = judge_taught(errors)
    if args.weights:
        z, success = zipfile.ZipFile(args.weights), {}
        for variant in VARIANTS:
            success[variant] = {(r['case_id'], r['tier'], r['init_idx']): ok(r) for n in z.namelist() if n.startswith(f'full/range-{variant}/') and n.endswith('/result.json')
                                for r in json.loads(z.read(n))['rows']}
        success['archived'] = {(r['case_id'], r['tier'], r['init_idx']): r['arms'][exp67.HYBRID]['success'] for r in read_json(args.archived)['rows'] if r['study'] == 'range' and r['tier'] in TIERS}
        out['idea3'] = dict(judge_weights(success), weights=json.loads(z.read('smoke/weights/all/learn/weights.json'))['patients'])
    write(args.out, out)
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)
    commands = dict(run=run, networks=networks, adapt=adapt, learn=learn, search=search)
    for name in commands:
        c = sub.add_parser(name)
        c.add_argument('--data-root', type=Path, required=True)
        c.add_argument('--output', type=Path, required=True)
        c.add_argument('--case-id')
        c.add_argument('--smoke', action='store_true')
        for option in ('shared', 'private', 'labels', 'roster', 'weights', 'cache-root'):
            c.add_argument(f'--{option}', type=Path)
        c.add_argument('--study')
        c.add_argument('--variant', choices=VARIANTS)
        c.add_argument('--gpu-index', type=int)
    g = sub.add_parser('aggregate')
    g.add_argument('--starts', type=Path)
    g.add_argument('--weights', type=Path)
    g.add_argument('--archived', type=Path, default=ROOT / ARCHIVE, help="exp67's summary (its femur subject04 rows are not used)")
    g.add_argument('--camera-root', type=Path)
    g.add_argument('--out', type=Path, required=True)
    args = p.parse_args(argv)
    if args.command == 'aggregate':
        print(json.dumps({k: v['passed'] for k, v in aggregate(args).items() if isinstance(v, dict)}))
    else:
        commands[args.command](args)


if __name__ == '__main__':
    main()
