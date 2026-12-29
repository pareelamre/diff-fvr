"""Experiment 76: is femur subject04's shift in the reference pose or in our registration? (docs/plans/2026-12-29-exp76-reference-check.md)

All archived registrations of this specimen end at about the same 2 mm shift from its reference poses.

  archived   test 1 on the archived poses, and the corrected poses for test 3 (needs no images and no GPU)
  run        one task of the job: a pair registered on simulated X-rays (test 2), or the X-rays of a specimen compared with
             DiffDRR images at the archived and at the corrected pose (test 3)
  aggregate  the plan's rules
"""
import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
from statistics import median
from typing import NamedTuple
import zipfile

import numpy as np

from experiments import exp67_capture_studies as exp67, exp72_learning_ideas as exp72

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = 'DFVR-EXP76-REFERENCE-CHECK-1'
PLAN = 'docs/plans/2026-12-29-exp76-reference-check.md'
CORRECTIONS = 'docs/plans/2026-12-29-exp76-corrections.json'
REPEAT_ROSTER = 'docs/plans/2026-12-25-exp71-roster.json'
MODULE = 'experiments.exp76_reference_check'
SPECIMEN = 'femur-subject04'
START, RANDOM_SHIFTS, SEED = 'native', 40, 20261229
KINDS = ('clean', 'altered')
CONTRAST, BLUR_PIXELS, CURVE, NOISE = 2.5, 1.0, 0.7, 0.02
BINS = 32


# ------------------------------------------------------------------------------------------ poses: camera to CT coordinates

class Pair(NamedTuple):
    dataset: str
    subject: str
    id: str
    views: tuple
    reference: np.ndarray  # archived pose of the first X-ray
    estimates: list        # one pose per start


def moved(T, points):
    return points @ T[:3, :3].T + T[:3, 3]


def rigid(source, target):
    """The rigid transform that maps ``source`` closest to ``target`` (least squares)."""
    a, b = source.mean(0), target.mean(0)
    U, _, Vt = np.linalg.svd((target - b).T @ (source - a))
    T = np.eye(4)
    T[:3, :3] = U @ np.diag([1, 1, np.linalg.det(U @ Vt)]) @ Vt
    T[:3, 3] = b - T[:3, :3] @ a
    return T


def displaced(pair, landmarks):
    """Where the estimate puts the landmarks, relative to the archived pose, in CT coordinates. The starts of a pair are averaged."""
    back = np.linalg.inv(pair.reference)
    return np.mean([moved(T @ back, landmarks) for T in pair.estimates], 0)


def estimate(pair, landmarks):
    return rigid(landmarks, displaced(pair, landmarks)) @ pair.reference


def common_ct(pairs, landmarks):
    """M of the plan: estimate = M reference for every pair."""
    return rigid(np.tile(landmarks, (len(pairs), 1)), np.vstack([displaced(p, landmarks) for p in pairs]))


def common_camera(pairs, landmarks):
    """C of the plan: estimate = reference C for every pair."""
    seen = [[moved(np.linalg.inv(T), landmarks) for T in (estimate(p, landmarks), p.reference)] for p in pairs]
    return rigid(np.vstack([s[0] for s in seen]), np.vstack([s[1] for s in seen]))


def length(T, landmarks):
    return float(np.linalg.norm(moved(T, landmarks) - landmarks, axis=1).mean())


def apart(pairs, views):
    """The pairs that share no X-ray with ``views``."""
    return [p for p in pairs if not set(p.views) & set(views)]


def residuals(pairs, landmarks, fit):
    """Per pair: how far its estimate is from the one predicted by the pairs that share no X-ray with it."""
    out = {}
    for p in pairs:
        others = apart(pairs, p.views)
        if others:
            common = fit(others, landmarks)
            predicted = common @ p.reference if fit is common_ct else p.reference @ common
            out[p.id] = length(estimate(p, landmarks) @ np.linalg.inv(predicted), landmarks)
    return out


def named_side(ct, camera):
    return 'CT side' if ct <= camera / 2 else 'camera side' if camera <= ct / 2 else 'undecided'


def side(pairs, landmarks):
    """Test 1. None if every pair shares an X-ray with every other one."""
    ct, camera = (list(residuals(pairs, landmarks, fit).values()) for fit in (common_ct, common_camera))
    if not ct:
        return None
    return dict(pairs=len(ct), archived_mm=median(length(estimate(p, landmarks) @ np.linalg.inv(p.reference), landmarks) for p in pairs if apart(pairs, p.views)),
                ct_mm=median(ct), ct_max_mm=max(ct), camera_mm=median(camera), camera_max_mm=max(camera), side=named_side(median(ct), median(camera)))


def shift(pairs, landmarks):
    """The displacement of the landmarks that the pairs have in common, and how far the single pairs are from it."""
    each = np.array([displaced(p, landmarks) - landmarks for p in pairs])
    common = each.mean(0)
    return dict(pairs=len(pairs), mm=float(np.linalg.norm(common, axis=1).mean()), direction=common.mean(0).tolist(),
                scatter_mm=float(np.median(np.linalg.norm(each - common, axis=2).mean(1))))


def random_shifts(size):
    """The yardstick of test 3: shifts of ``size`` mm in the same random directions for every X-ray."""
    directions = np.random.default_rng(SEED).normal(size=(RANDOM_SHIFTS, 3))
    return directions / np.linalg.norm(directions, axis=1, keepdims=True) * size


def corrections(pairs, landmarks):
    """For test 3, per X-ray: M from the pairs without this X-ray, and its size."""
    out = {}
    for view in sorted({v for p in pairs for v in p.views}):
        others = apart(pairs, (view,))
        if others:
            M = common_ct(others, landmarks)
            out[view] = dict(pairs=len(others), mm=length(M, landmarks), corrected=M.tolist())
    return out


# ------------------------------------------------------------------------------------------ the archived registrations

def roster_of(case):
    return REPEAT_ROSTER if (case['dataset'], case['subject']) == ('femur', 'subject04') else exp67.ROSTER


def planned():
    """exp67's 91 pairs, with exp71's repeat for femur subject04."""
    return {c['id']: c for name in (exp67.ROSTER, REPEAT_ROSTER) for c in exp72.read_json(ROOT / name)['cases'] if roster_of(c) == name}


def kinds(case_id):
    return KINDS if planned()[case_id]['dataset'] == 'femur' else KINDS[:1]


def specimens():
    return sorted({f"{c['dataset']}-{c['subject']}" for c in planned().values()}, key=lambda s: (s != SPECIMEN, s))


def cameras(camera_root):
    """The archived poses and landmarks: small files without any image."""
    import torch

    def load(path):
        return torch.load(camera_root / path, weights_only=True, map_location='cpu')
    poses = {(c['dataset'], c['subject'], c['views'][0]): None for c in planned().values()}
    poses = {k: np.asarray(load(f'{k[0]}/{k[1]}/xrays/{k[2]}.pt')['pose'], float).reshape(4, 4) for k in poses}
    return poses, {s: np.asarray(load(f"{s.replace('-', '/')}/fiducials.pt"), float).reshape(-1, 3) for s in specimens()}


def paired(rows, poses, landmarks):
    """Pairs per specimen from ``{case_id: [(final pose, recorded error), ...]}``. The recorded errors must follow from the poses."""
    out = defaultdict(list)
    for i, found in rows.items():
        c = planned()[i]
        name, reference = f"{c['dataset']}-{c['subject']}", poses[c['dataset'], c['subject'], c['views'][0]]
        for T, error in found:
            if abs(length(T @ np.linalg.inv(reference), landmarks[name]) - error) > max(.01, 1e-3 * error):
                raise ValueError(f'{i}: the recorded error does not belong to this pose and reference')
        out[name].append(Pair(c['dataset'], c['subject'], i, tuple(c['views']), reference, [T for T, _ in found]))
    return out


def archived_rows(archives):
    """Every start of the Fourier-first search in the archives of exp67 and of exp71's repeat."""
    out = {}
    for path, roster in archives:
        with zipfile.ZipFile(path) as z:
            for i, c in planned().items():
                if roster_of(c) != roster:
                    continue
                result = json.loads(z.read(f'full/views/{i}/{exp67.HYBRID}/result.json'))
                if result['case'] != {k: v for k, v in c.items() if k != 'starts'} or any(r['status'] != 'complete' for r in result['rows']) or len(result['rows']) != 2:
                    raise ValueError(f'{i}: not the archived registration')
                out[i] = [(np.array(r['final_pose'], float), r['final_mtre_mm']) for r in result['rows']]
    if set(out) != set(planned()):
        raise ValueError('An archived pair is missing')
    return out


def archived(args):
    """Test 1 and the shift of the archived registrations; the frozen corrected poses must follow from the same archives."""
    poses, landmarks = cameras(args.camera_root)
    pairs = paired(archived_rows([(args.views, exp67.ROSTER), (args.repeat, REPEAT_ROSTER)]), poses, landmarks)
    fixed = {s: corrections(pairs[s], landmarks[s]) for s in specimens()}
    out = dict(schema=SCHEMA, plan=PLAN, specimens={s: dict(shift=shift(pairs[s], landmarks[s]), test1=side(pairs[s], landmarks[s])) for s in specimens()})
    if args.corrections:
        with args.corrections.open('x', encoding='utf-8', newline='\n') as f:  # one X-ray per line
            f.write('{' + ',\n'.join(f'"{s}": {{\n' + ',\n'.join(f' "{v}": {json.dumps(c)}' for v, c in found.items()) + '}' for s, found in fixed.items()) + '}\n')
    elif fixed != exp72.read_json(ROOT / CORRECTIONS):
        raise ValueError('The frozen corrected poses do not follow from the archives')
    exp72.write(args.out, out)
    return out


# ------------------------------------------------------------------------------------------ test 2: simulated X-rays

def simulated(load, kind, seen):
    """exp66's loader of an X-ray with the image replaced by DiffDRR's at the archived pose. Pose, camera and intrinsics stay.
    Every replaced image is noted in ``seen``."""
    if kind not in KINDS:
        raise ValueError(f'Unknown kind of image {kind!r}')

    def view(subject, folder, name, H, device, already_linearized=False):
        import torch
        from diffdrr.data import transform_hu_to_density
        from torchvision.transforms.functional import gaussian_blur
        pose, acquired, camera, intrinsics = load(subject, folder, name, H=H, device=device, already_linearized=already_linearized)
        density = camera.density
        if not torch.allclose(transform_hu_to_density(subject.volume.data, 1.0).squeeze(), density.cpu()):
            raise ValueError('The camera does not hold the density of this CT')
        with torch.no_grad():
            if kind == 'altered':
                camera.density = transform_hu_to_density(subject.volume.data, CONTRAST).squeeze().to(density)
            image = camera(pose)
            camera.density = density
            if kind == 'altered':
                image = gaussian_blur(image / image.max(), 7, BLUR_PIXELS).clamp(min=0) ** CURVE
                noise = torch.randn(image.shape, generator=torch.Generator().manual_seed(SEED + 1000 * H + int(name)))
                image = image + NOISE * noise.to(image)
        seen.append(dict(kind=kind, view=name, size=H, correlation_with_acquired=float(torch.corrcoef(torch.stack([image.flatten(), acquired.flatten()]))[0, 1])))
        return pose, image, camera, intrinsics
    return view


def one_start(P, kind):
    return exp72.customise(P, tiers=[START], label=f'exp76 {kind}')


def search(args):
    from experiments import exp32_reviewer_rebuttal_gpu as exp32, exp66_bone_pipeline as exp66
    protocol, seen = exp66.exp54_protocol, []
    os.environ.update(DFVR_EXP67='views', DFVR_EXP67_ROSTER=roster_of(planned()[args.case_id]))
    exp66.exp54_protocol = lambda: one_start(protocol(), args.kind)
    exp32._load_deepfluoro_view = simulated(exp32._load_deepfluoro_view, args.kind, seen)
    exp66.worker(argparse.Namespace(case_id=args.case_id, arm=exp67.HYBRID, data_root=args.data_root, output=args.output, smoke=False))
    exp72.write(args.output / 'simulated.json', seen)


def expected_protocol(kind):
    """What the worker must record, apart from the digest of the list of starts."""
    from experiments import exp66_bone_pipeline as exp66, exp73_short_training as exp73
    with exp67.use_study('views'):
        return exp73.comparable(one_start(exp66.exp54_protocol(), kind))


# ------------------------------------------------------------------------------------------ test 3: images at both poses

def measures(image, target):
    """Normalized mutual information, correlation of the intensities, and the search's own edge measure, without a border of 1/8."""
    import torch
    from src.fvr.cone_beam_fvr import edge_dominant_ncc
    crop = max(4, image.shape[-1] // 8)
    a, b = (v[..., crop:-crop, crop:-crop].flatten().double() for v in (image, target))

    def binned(v):
        low, high = torch.quantile(v, v.new_tensor([.005, .995]))
        return ((v - low) / (high - low).clamp(min=1e-12) * BINS).long().clamp(0, BINS - 1)

    def entropy(p):
        p = p[p > 0] / p.sum()
        return float(-(p * p.log()).sum())
    joint = torch.bincount(binned(a) * BINS + binned(b), minlength=BINS ** 2).double().reshape(BINS, BINS)
    a, b = a - a.mean(), b - b.mean()
    out = dict(nmi=(entropy(joint.sum(0)) + entropy(joint.sum(1))) / max(entropy(joint), 1e-12), ncc=float((a * b).sum() / (a.norm() * b.norm())),
               edges=float(edge_dominant_ncc(image.float(), target.float())))
    if not np.isfinite(list(out.values())).all():
        raise ValueError('An image has no score')
    return out


def images(args):
    import torch
    from diffdrr.data import read
    from diffdrr.pose import RigidTransform
    from experiments.exp32_reviewer_rebuttal_gpu import _load_deepfluoro_view
    from experiments.learning_protocol import verify_development_inputs
    dataset, name = args.case_id.split('-')
    folder, found = args.data_root / dataset / name, exp72.read_json(ROOT / CORRECTIONS)[args.case_id]
    verify_development_inputs(args.data_root, dataset, name, sorted(found))
    subject, out = read(str(folder / 'volume.nii.gz'), orientation='AP'), {}
    for view, c in found.items():
        pose, xray, camera, _ = _load_deepfluoro_view(subject, str(folder), view, H=256, device=torch.device('cuda'), already_linearized=args.case_id == SPECIMEN)
        shifts = np.tile(np.eye(4), (RANDOM_SHIFTS, 1, 1))
        shifts[:, :3, 3] = random_shifts(c['mm'])

        def score(T):
            with torch.no_grad():
                return measures(camera(RigidTransform(torch.as_tensor(np.asarray(T), dtype=torch.float32, device='cuda')[None] @ pose.matrix)), xray)
        out[view] = dict(archived=score(np.eye(4)), corrected=score(c['corrected']), random=[score(T) for T in shifts])
        print('IMAGES', args.case_id, view, flush=True)
    exp72.write(args.output / 'measures.json', dict(schema=SCHEMA, specimen=args.case_id, source_archive_sha256=os.environ.get('DFVR_SOURCE_SHA256'), views=out))


# ------------------------------------------------------------------------------------------ one task of the job, and the rules

def run(args):
    folder = args.output / args.study / args.case_id
    folder.mkdir(parents=True, exist_ok=False)
    if args.study == 'images':
        codes = dict(images=exp72.child(args, 'images', folder / 'images', '--case-id', args.case_id, module=MODULE))
    else:
        codes = {k: exp72.child(args, 'search', folder / k, '--case-id', args.case_id, '--kind', k, module=MODULE) for k in kinds(args.case_id)}
    exp72.write(folder / 'complete.json', dict(schema=SCHEMA, study=args.study, case_id=args.case_id, codes=codes))
    if any(codes.values()):
        raise SystemExit(f'{args.case_id}: a step failed; logs retained')


def judge_registration(found, simulated_shifts):
    """Test 2 for one specimen. ``found``: the shift of the archived registrations."""
    if set(simulated_shifts) != set(KINDS) or {len(r['errors_mm']) for r in simulated_shifts.values()} != {found['pairs']}:
        raise ValueError('Test 2 needs every pair with both kinds of images')
    def cosine(a, b):
        return float(np.dot(a, b) / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-12))
    runs = simulated_shifts.values()
    if any(r['shift']['mm'] >= 1.1 and cosine(r['shift']['direction'], found['direction']) >= .7 for r in runs):
        return 'responsible'
    return 'cleared' if all(r['shift']['mm'] <= .5 and sum(e < 1 for e in r['errors_mm']) >= len(r['errors_mm']) - 1 for r in runs) else 'undecided'


def judge_images(views, x_rays):
    """Test 3 for one specimen with this number of X-rays."""
    if len(views) != x_rays:
        raise ValueError('Test 3 needs every X-ray')

    def better(name, sign=1):
        return sum(sign * v['corrected'][name] > sign * v['archived'][name] for v in views.values())

    def mean(pick):
        return float(np.mean([pick(v) for v in views.values()]))
    beaten = sum(mean(lambda v: v['corrected']['nmi']) > mean(lambda v: v['random'][k]['nmi']) for k in range(RANDOM_SHIFTS))
    counts, n = {m: better(m) for m in ('nmi', 'ncc', 'edges')}, len(views)
    answer = 'undecided' if better('ncc', -1) >= n - 1 else 'passed' if counts['nmi'] >= n - 1 and beaten >= 38 else 'not passed'
    return dict(answer=answer, x_rays=n, better=counts, random_shifts_beaten=beaten,
                means={p: {m: mean(lambda v: v[p][m]) for m in counts} for p in ('archived', 'corrected')})


def verdict(test1, test2, test3):
    if test2 == 'responsible':
        return 'registration'
    return 'reference' if (test1, test2, test3) == ('CT side', 'cleared', 'passed') else 'open'


def simulated_rows(z, kind, source_sha256):
    from experiments.exp73_short_training import comparable
    out, protocol = {}, expected_protocol(kind)
    for i, c in planned().items():
        if kind not in kinds(i):
            continue
        result = json.loads(z.read(f'full/pair/{i}/{kind}/result.json'))
        if (result['case'] != {k: v for k, v in c.items() if k != 'starts'} or comparable(result['protocol']) != protocol or result['smoke']
                or result['source_archive_sha256'] != source_sha256 or [r['tier'] for r in result['rows']] != [START]):
            raise ValueError(f'{i} {kind}: not the planned run')
        images = json.loads(z.read(f'full/pair/{i}/{kind}/simulated.json'))
        if (len(images) != 4 or len({(s['view'], s['size']) for s in images}) != 4 or {s['view'] for s in images} != set(c['views'])
                or any(s['kind'] != kind or s['correlation_with_acquired'] > .999 for s in images)):
            raise ValueError(f'{i} {kind}: the search did not get the simulated images')
        row, = result['rows']
        if row['status'] != 'complete':
            raise ValueError(f'{i} {kind}: the search failed')
        out[i] = [(np.array(row['final_pose'], float), row['final_mtre_mm'])]
    return out


def aggregate(args):
    first, (poses, landmarks) = archived(argparse.Namespace(**{**vars(args), 'corrections': None, 'out': args.out.with_name('test1.json')})), cameras(args.camera_root)
    tests = {s: dict(first['specimens'][s], test2={}) for s in specimens()}
    with zipfile.ZipFile(args.results) as z:
        for kind in KINDS:
            for s, pairs in paired(simulated_rows(z, kind, args.source_sha256), poses, landmarks).items():
                errors = [length(p.estimates[0] @ np.linalg.inv(p.reference), landmarks[s]) for p in pairs]
                tests[s]['test2'][kind] = dict(shift=shift(pairs, landmarks[s]), errors_mm=errors)
        for s, fixed in exp72.read_json(ROOT / CORRECTIONS).items():
            found = json.loads(z.read(f'full/images/{s}/images/measures.json'))
            if found['source_archive_sha256'] != args.source_sha256 or set(found['views']) != set(fixed):
                raise ValueError(f'{s}: not the planned images')
            tests[s]['test3'] = judge_images(found['views'], 9 if s == SPECIMEN else len(fixed))  # one X-ray of a pelvis is in every pair
    t = tests[SPECIMEN]
    answers = dict(test1=t['test1']['side'], test2=judge_registration(t['shift'], t['test2']), test3=t['test3']['answer'])
    out = dict(schema=SCHEMA, plan=PLAN, specimen=SPECIMEN, **answers, verdict=verdict(*answers.values()), source_archive_sha256=args.source_sha256, specimens=tests)
    exp72.write(args.out, out)
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)
    commands = dict(run=run, search=search, images=images)
    for name in commands:
        c = sub.add_parser(name)
        for option in ('data-root', 'output'):
            c.add_argument(f'--{option}', type=Path, required=True)
        c.add_argument('--cache-root', type=Path)
        c.add_argument('--case-id', required=True)
        c.add_argument('--study', choices=('pair', 'images'))
        c.add_argument('--kind', choices=KINDS)
        c.add_argument('--smoke', action='store_true')
        c.add_argument('--gpu-index', type=int)
    c = sub.add_parser('archived')
    for option in ('camera-root', 'views', 'repeat', 'out'):
        c.add_argument(f'--{option}', type=Path, required=True)
    c.add_argument('--corrections', type=Path, help='write the corrected poses for test 3 instead of comparing them with the frozen ones')
    c = sub.add_parser('aggregate')
    for option in ('camera-root', 'views', 'repeat', 'results', 'out'):
        c.add_argument(f'--{option}', type=Path, required=True)
    c.add_argument('--source-sha256', required=True, help='archive_sha256 of the source receipt')
    args = p.parse_args(argv)
    if args.command in commands:
        commands[args.command](args)
    else:
        print(json.dumps(dict(archived=archived, aggregate=aggregate)[args.command](args), indent=1))


if __name__ == '__main__':
    main()
