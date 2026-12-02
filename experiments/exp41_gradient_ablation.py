"""Experiment 41: why does two-basis PoU-FVR fail the native XVR training-loss gate?

Diagnostic ablation of the DFVR-QUALIFIED-PIPELINE-2 qualification (exp39). Probe poses,
seed, contrasts, perturbations, pinned native XVR loss, finite-difference steps and
pass thresholds follow exp39; make_embc2027_numbers verifies seed, XVR commit and per-probe
parity of the overlapping cells against the recorded native500 gate before any table is
written. The renderer varies in block count and per-block resolution, FP32 only
(exp39 also ran BF16):

  * block-count series at fixed effective resolution (2^3@128, 4^3@64, 8^3@32: 256 samples/axis),
  * resolution series at fixed block count (4^3@32 vs 4^3@64; 2^3@64 vs 2^3@128),
  * exp39 cells 2^3@64 and 4^3@64 re-run as a cross-device consistency check,
  * a spatial-vs-spatial noise floor: identical trilinear renderer at 250 vs 500 samples,
    scored by the same gate, to show what a faithful approximate renderer achieves.

Every probe also records image NCC between the Fourier and spatial renders. Diagnostic
only: no training, no registration, no change to the frozen native500 verdict.
"""
import argparse
import json
import math
import statistics
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ((2, 64), (2, 128), (4, 32), (4, 64), (8, 32))


def parse_configs(text):
    """'2x64,8x32' -> ((2, 64), (8, 32)); only pre-declared ablation cells are allowed."""
    out = []
    for item in text.split(','):
        blocks, res = (int(v) for v in item.lower().split('x'))
        if (blocks, res) not in CONFIGS:
            raise ValueError(f'Undeclared ablation cell {item}')
        out.append((blocks, res))
    if not out or len(set(out)) != len(out):
        raise ValueError('Configs must be unique and non-empty')
    return tuple(out)


def summarize(rows):
    from experiments.learning_protocol import qualifies
    rot = [r['rotation_cosine'] for r in rows]
    tr = [r['translation_cosine'] for r in rows]
    ncc = [r['image_ncc'] for r in rows if 'image_ncc' in r]  # empty-target probes carry no image
    return dict(qualified=qualifies(rows), n=len(rows),
                median_rotation_cosine=statistics.median(rot), median_translation_cosine=statistics.median(tr),
                both_positive_fraction=sum(a > 0 and b > 0 for a, b in zip(rot, tr)) / len(rows),
                self_fd_pass=sum(bool(r.get('self_fd_pass')) for r in rows),
                median_image_ncc=statistics.median(ncc) if ncc else None, image_ncc_probes=len(ncc))


def run(args):
    import torch
    from diffdrr.data import read, transform_hu_to_density
    from diffdrr.pose import RigidTransform, convert
    from experiments.exp36_xvr_learning import PROFILES, sample_xvr_poses, make_offset
    from experiments.learning_protocol import (make_training_drr, native_image_loss, use_upstream, json_safe,
                                               write_new, verify_development_inputs, DEVELOPMENT_VIEWS)
    from src.fvr.xvr_learning import (ContrastDecomposedPoUFVR, render_xvr_spatial, compare_gradient_directions,
                                      verify_pose_derivatives)
    upstream = use_upstream(args.upstream)
    from xvr.register.losses import GradientMultiscaleNormalizedCrossCorrelation2d
    from xvr.utils import XrayTransforms

    device = torch.device(args.device)
    profile = PROFILES[args.dataset]
    folder = args.data_root / args.dataset / 'subject01'
    verify_development_inputs(args.data_root, args.dataset, 'subject01', DEVELOPMENT_VIEWS[args.dataset])
    subject = read(str(folder / 'volume.nii.gz'), orientation='AP')
    metric = GradientMultiscaleNormalizedCrossCorrelation2d().to(device)
    transforms = XrayTransforms(profile['height'])

    def loss(pred, target):
        return native_image_loss(metric, transforms, pred, target)

    def ncc(a, b):
        a = a.flatten() - a.mean(); b = b.flatten() - b.mean()
        return float((a @ b) / (a.norm() * b.norm() + 1e-12))

    # Identical probe construction to exp39.qualify().
    qdrr = make_training_drr(subject, profile).to(device)
    hu = subject.volume.data.squeeze(0).to(device)
    gen = torch.Generator().manual_seed(args.seed + 77777)
    gt = sample_xvr_poses(profile, 3, gen).to(device).compose(make_offset(subject, device))
    perturbations = [([.0698, -.0524, .0349], [10., -15., 8.]),
                     ([.3, -.25, .17], [40., -50., 20.]), ([1.05, -.8, .5], [100., -150., 80.])]
    probes = []
    # One density volume per contrast, shared by the three poses (memory only; values identical).
    densities = {c: transform_hu_to_density(hu, c) for c in (1., 5., 10.)}
    del hu
    for i, (angles, translation) in enumerate(perturbations):
        perturb = convert(torch.tensor([angles], device=device), torch.tensor([translation], device=device),
                          parameterization='euler_angles', convention='ZXY')
        pose = RigidTransform(gt.matrix[i:i + 1])
        for contrast in (1., 5., 10.):
            density = densities[contrast]
            with torch.no_grad():
                target, _, keep = render_xvr_spatial(qdrr, density, None, pose, n_samples=500)
            probes.append(dict(pose_index=i, contrast=contrast, base=perturb.matrix @ pose.matrix,
                               density=density, target=target, keep=bool(keep.all())))

    def probe_rows(forward, label):
        rows = []
        for p in probes:
            if not p['keep']:
                rows.append(dict(pose_index=p['pose_index'], contrast=p['contrast'], rotation_cosine=0.,
                                 translation_cosine=0., finite=False, reason='empty target'))
                continue
            ff = lambda m, p=p: forward(m, p)
            sf = lambda m, p=p: render_xvr_spatial(qdrr, p['density'], None, RigidTransform(m), n_samples=500)[0]
            cmp = compare_gradient_directions(ff, sf, p['base'], p['target'], loss)
            fd = verify_pose_derivatives(ff, p['base'], p['target'], loss, eps_rot=.002, eps_trans=.2)
            with torch.no_grad():
                image_ncc = ncc(ff(p['base']).float(), sf(p['base']).float())
            numeric = all(math.isfinite(x) for x in cmp['grad_fourier'] + cmp['grad_spatial'])
            fd_pass = fd['cosine_similarity'] >= .99 and fd['max_relative_error'] <= .25
            rows.append(dict(pose_index=p['pose_index'], contrast=p['contrast'],
                             rotation_cosine=cmp['cosine_rotation'], translation_cosine=cmp['cosine_translation'],
                             finite=numeric and fd_pass, numerically_finite=numeric, self_fd_pass=fd_pass,
                             image_ncc=image_ncc, alignment=cmp, finite_difference=fd))
            print(f'[{args.dataset}] {label} pose{p["pose_index"]} c={p["contrast"]:.0f} '
                  f'rot={cmp["cosine_rotation"]:+.3f} trans={cmp["cosine_translation"]:+.3f} '
                  f'ncc={image_ncc:.4f} fd={fd_pass}', flush=True)
        return rows

    results = dict(schema='DFVR-GRADIENT-ABLATION-1', dataset=args.dataset, subject='subject01',
                   split='adapter_development', seed=args.seed, device=str(device),
                   gpu=torch.cuda.get_device_name(0) if device.type == 'cuda' else None,
                   upstream_commit=upstream['commit'], configs=[], controls=[])
    for blocks, res in args.configs:
        t0 = time.perf_counter()
        q = ContrastDecomposedPoUFVR.from_diffdrr_subject(subject, grid_blocks=(blocks,) * 3, block_res=res,
                                                          use_triton=device.type == 'cuda').to(device)
        q.to_precision(torch.float32)
        lattice = q.cache_diffdrr_geometry(qdrr, profile['height'])
        setup_s = time.perf_counter() - t0
        rows = probe_rows(lambda m, p: q.forward_from_lattice(m, lattice, contrast=p['contrast']),
                          f'{blocks}^3@{res}')
        results['configs'].append(dict(blocks=blocks, block_res=res, effective_samples_per_axis=blocks * res,
                                       precision='float32', setup_s=setup_s, wall_s=time.perf_counter() - t0,
                                       summary=summarize(rows), rows=rows))
        del q, lattice
        if device.type == 'cuda':
            torch.cuda.empty_cache()
    if not args.skip_noise_floor:
        t0 = time.perf_counter()
        rows = probe_rows(lambda m, p: render_xvr_spatial(qdrr, p['density'], None, RigidTransform(m),
                                                          n_samples=250)[0], 'spatial@250')
        results['controls'].append(dict(name='spatial_trilinear_250_vs_500', wall_s=time.perf_counter() - t0,
                                        summary=summarize(rows), rows=rows))
    write_new(args.output, json_safe(results))
    for c in results['configs']:
        print('SUMMARY', args.dataset, f"{c['blocks']}^3@{c['block_res']}", json.dumps(c['summary']), flush=True)
    for c in results['controls']:
        print('SUMMARY', args.dataset, c['name'], json.dumps(c['summary']), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--dataset', choices=('deepfluoro', 'femur'), required=True)
    p.add_argument('--data-root', type=Path, required=True)
    p.add_argument('--upstream', type=Path, required=True, help='clean XVR checkout at the pinned revision')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--device', default='cuda')
    p.add_argument('--configs', type=parse_configs, default=CONFIGS)
    p.add_argument('--seed', type=int, default=20261202)
    p.add_argument('--skip-noise-floor', action='store_true')
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    run(args)


if __name__ == '__main__':
    main()
