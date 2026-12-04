"""Re-run one acquired DeepFluoro start on CPU and save every stage for the EMBC Fig. 1 overview.

Case deepfluoro_subject01_009-069 (DFVR-COVERAGE-1 roster), wide start 1: the same roster
seed, perturbation, 64-candidate cloud, PoU-FVR screen (2^3 slabs, 64^3, 35 steps), top-4
survivors and nanoDRR polish (20 steps) as the GPU coverage worker (exp34/exp35). Differences:
CPU, FP32 spectra (the GPU run stored BF16) and the nanoDRR torch backend, so the numbers are
an illustrative re-run; the paper's counts come from the GPU evidence. Also renders the
two-basis contrast series from this CT. DeepFluoro is CC BY-NC 4.0 (Grupp et al. 2020).

Output: outputs/embc2027-fig1-example/{stages.npz, stages.json}
"""
import json
import hashlib
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
CASE_ID = 'deepfluoro_subject01_009-069'
TIER_INDEX, INIT_INDEX = 1, 0          # wide tier, first start
OUT = ROOT / 'outputs/embc2027-fig1-example'


def main():
    if OUT.exists():
        raise FileExistsError('Refusing to overwrite an existing private illustration')
    from diffdrr.data import read
    from diffdrr.pose import RigidTransform, convert
    from experiments.exp32_reviewer_rebuttal_gpu import (_load_deepfluoro_view, _compute_mtre, _sample_multistart_theta,
                                                         _diff_pose_to_nano_rt, _se3_exp, _biplanar_edge_loss)
    from experiments.exp33_softspot_fixes_gpu import _calibrate_nanodrr_pair, _optimize_multistart_topk
    from experiments.exp35_coverage import coverage_protocol
    from experiments.coverage import random_survivors
    from src.fvr.cone_beam_fvr import PerspectiveSlabFVR
    from src.fvr.xvr_learning import ContrastDecomposedPoUFVR, decompose_hu_density_bases

    torch.set_num_threads(max(1, torch.get_num_threads()))
    t0 = time.perf_counter()
    roster = json.loads((ROOT / 'outputs/coverage-20261130/acquisition-v4/roster.json').read_text())
    case = next(c for c in roster['cases'] if c['id'] == CASE_ID)
    protocol = coverage_protocol(case, diagnostic=False)
    params, steps = protocol['parameters'], protocol['steps']
    device = torch.device('cpu')
    subj_dir = ROOT / 'data/coverage-20261130' / case['dataset'] / case['subject']
    subject = read(str(subj_dir / 'volume.nii.gz'), orientation='AP')
    fids = torch.load(subj_dir / 'fiducials.pt', weights_only=True, map_location='cpu').float()
    vA, vB = case['views']
    H = protocol['height']
    poseA, xA, dA, intrA = _load_deepfluoro_view(subject, str(subj_dir), vA, H=H, device=device)
    poseB, xB, dB, intrB = _load_deepfluoro_view(subject, str(subj_dir), vB, H=H, device=device)
    relative = poseA.matrix.inverse() @ poseB.matrix

    pou = PerspectiveSlabFVR.from_diffdrr_subject(subject, grid_blocks=tuple(params['screen_grid']),
                                                  block_res=params['block_res'], pad_mult=params['padding'],
                                                  use_triton=False)
    latA, latB = pou.cache_diffdrr_geometry(dA, H), pou.cache_diffdrr_geometry(dB, H)
    fixed = torch.tensor(protocol['canonical_poses'], dtype=torch.float32)
    canonical = convert(fixed[:, :3], fixed[:, 3:], parameterization='euler_angles', convention='ZYX')
    nano_subject, _, nanoA, nanoB, iso, cal_ncc = _calibrate_nanodrr_pair(
        str(subj_dir / 'volume.nii.gz'), dA, RigidTransform(canonical.matrix[:1]), intrA,
        dB, RigidTransform(canonical.matrix[1:]), intrB, device, min_ncc=params['calibration_min_ncc'])
    print(f'setup {time.perf_counter() - t0:.0f}s, nanodrr calibration NCC {float(cal_ncc):.4f}', flush=True)

    index = int(case['subject'].removeprefix('subject'))
    tier, rlim, tlim, sr, st = protocol['tiers'][TIER_INDEX]
    seed = protocol['seed']
    rng = np.random.default_rng(seed + index * 100 + TIER_INDEX * 20 + INIT_INDEX)
    perturb = torch.tensor(np.concatenate([rng.uniform(-rlim, rlim, (1, 3)), rng.uniform(-tlim, tlim, (1, 3))], axis=1),
                           dtype=torch.float32)
    initial = convert(perturb[:, :3], perturb[:, 3:], parameterization='euler_angles', convention='ZYX').matrix @ poseA.matrix
    initialB = initial @ relative
    seeds = _sample_multistart_theta(protocol['candidates'], device, seed + 3000 + index * 100 + TIER_INDEX * 20 + INIT_INDEX,
                                     sr, st, keep_zero=tier == 'bounded')

    def spectral(dT):
        return pou._forward_from_lattice(dT @ initial, latA), pou._forward_from_lattice(dT @ initialB, latB)

    def nano(dT):
        return (nanoA(nano_subject, _diff_pose_to_nano_rt(dT @ initial, iso), n_samples=protocol['nano_samples'], backend='torch'),
                nanoB(nano_subject, _diff_pose_to_nano_rt(dT @ initialB, iso), n_samples=protocol['nano_samples'], backend='torch'))

    def mtre(theta):
        return float(_compute_mtre(RigidTransform(_se3_exp(theta) @ initial), poseA, fids))

    lr = dict(lr_rot=params['lr_rotation'], lr_trans=params['lr_translation'])
    polish_lr = dict(lr_rot=params['polish_lr_rotation'], lr_trans=params['polish_lr_translation'])
    t1 = time.perf_counter()
    screened, screen_loss = _optimize_multistart_topk(spectral, seeds, xA, xB, steps['screen'],
                                                      top_k=protocol['candidates'], **lr)  # all 64, sorted by loss
    print(f'screen {time.perf_counter() - t1:.0f}s', flush=True)
    t1 = time.perf_counter()
    final, final_loss = _optimize_multistart_topk(nano, screened[:protocol['survivors']], xA, xB, steps['polish'], **polish_lr)
    print(f'polish {time.perf_counter() - t1:.0f}s', flush=True)
    random_seeds, random_idx = random_survivors(seeds, protocol['survivors'],
                                                seed + 9000 + index * 100 + TIER_INDEX * 20 + INIT_INDEX)
    random_final, _ = _optimize_multistart_topk(nano, random_seeds, xA, xB, steps['polish'], **polish_lr)

    with torch.no_grad():
        zero = torch.zeros(1, 6)
        def nano_a(theta):
            return nanoA(nano_subject, _diff_pose_to_nano_rt(_se3_exp(theta) @ initial, iso),
                         n_samples=protocol['nano_samples'], backend='torch')[0, 0].numpy()
        stages = dict(xray=xA[0, 0].numpy(), drr_initial=nano_a(zero), drr_screened=nano_a(screened[:1]),
                      drr_final=nano_a(final[:1]), drr_random=nano_a(random_final[:1]),
                      drr_reference=nanoA(nano_subject, _diff_pose_to_nano_rt(poseA.matrix, iso),
                                          n_samples=protocol['nano_samples'], backend='torch')[0, 0].numpy())
        thumbs = pou._forward_from_lattice(_se3_exp(screened) @ initial, latA)[:, 0].numpy()
        two = ContrastDecomposedPoUFVR.from_diffdrr_subject(subject, grid_blocks=(2, 2, 2), block_res=64, use_triton=False)
        lat2 = two.cache_diffdrr_geometry(dA, H)
        contrast = np.stack([two.forward_from_lattice(poseA.matrix, lat2, contrast=c)[0, 0].numpy() for c in (1., 5., 10.)])
        hu = subject.volume.data.squeeze(0)
        b0, b1, _ = decompose_hu_density_bases(hu)
        mid = hu.shape[1] // 2
        slices = np.stack([hu[:, mid].numpy(), b0[:, mid].numpy(), b1[:, mid].numpy()])

    meta = dict(case=CASE_ID, views=[vA, vB], tier=tier, init_idx=INIT_INDEX + 1, seed=seed, device='cpu',
                spectral_dtype='float32', note='illustrative CPU re-run; paper counts come from GPU evidence',
                calibration_ncc=float(cal_ncc), mtre_initial=mtre(zero), mtre_screened_best=mtre(screened[:1]),
                mtre_final=mtre(final[:1]), mtre_random_final=mtre(random_final[:1]),
                screen_losses=screen_loss.tolist(), final_loss=float(final_loss[0]), random_indices=list(map(int, random_idx)),
                candidate_mtre_after_screen=[mtre(screened[i:i + 1]) for i in range(screened.shape[0])],
                wall_s=time.perf_counter() - t0)
    identities = [ROOT / 'outputs/coverage-20261130/acquisition-v4/roster.json',
                  Path(__file__), ROOT / 'experiments/exp35_coverage.py',
                  ROOT / 'experiments/exp34_journal_replication.py']
    meta['source_sha256'] = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                             for p in identities}
    meta['protocol'] = protocol
    meta['private_preview_only'] = True
    OUT.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(OUT / 'stages.npz', thumbs=thumbs.astype(np.float32), contrast=contrast.astype(np.float32),
                        slices=slices.astype(np.float32), **{k: v.astype(np.float32) for k, v in stages.items()})
    meta['stages_npz_sha256'] = hashlib.sha256((OUT / 'stages.npz').read_bytes()).hexdigest()
    (OUT / 'stages.json').write_text(json.dumps(meta, indent=2), encoding='utf-8', newline='\n')
    print(json.dumps({k: v for k, v in meta.items() if not isinstance(v, list)}, indent=1), flush=True)


if __name__ == '__main__':
    main()
