"""Experiment 81: does registration from a network's prediction still work with instruments in the X-ray? (docs/plans/2026-12-31-exp81-instruments.md)

Simulated wires and larger tools are drawn into copies of real X-rays, each as one solid that both X-rays of a pair see. The patient's network
and the paper's Fourier-first search then get the copies, and neither step is told what was drawn. Study `pair` changes nothing of the method; the
other `pair-` studies try the plan's remedies (exp81_remedies).

  draw       the list of drawings, from pair names, cameras and landmarks only
  run        one task of the job: the check of a drawing, a patient's X-rays and network, or one pair
  aggregate  the plan's rule

Copies of X-rays are written beside the data folder on the machine of the job. Results contain numbers only.
"""
import argparse
from functools import lru_cache
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import median
import time
import zipfile

import numpy as np

from experiments import exp67_capture_studies as exp67, exp72_learning_ideas as exp72, exp73_short_training as exp73

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = 'DFVR-EXP81-INSTRUMENTS-1'
DRAWINGS = 'docs/plans/2027-01-01-exp81-drawings.json'
CATALOG = 'outputs/coverage-20261130/acquisition-v4/catalog.json'
MODULE = 'experiments.exp81_instruments'
SEED, UPDATES, TRIAL_UPDATES = 20261227, 2000, 20
START = 'trained'
VERSIONS = ('none', 'wires', 'tools')
RUNS = {**{v: (v, exp67.HYBRID) for v in VERSIONS}, 'tools-spatial': ('tools', 'spatial-C64')}
# Study of a pair: the study of its network, and whether the search leaves metal out. 'taught' is the network trained with random instruments.
METHODS = {'pair': ('network', False), 'pair-mask': ('network', True), 'pair-taught': ('taught', False), 'pair-both': ('taught', True)}
ENDS_EARLY = ('pair-mask', 'pair-taught')  # no further pair once a limit is out of reach; the count with both remedies is wanted in full
# Instruments: size in mm and attenuation per mm at 60 keV. Cylinders have a radius, the blade a width and a thickness.
STEEL, TITANIUM, SCATTER = 0.95, 0.35, 0.05
PARTS = dict(wire=dict(length=150, radius=1.25, mu=STEEL), screw=dict(length=80, radius=3.65, mu=TITANIUM), drill=dict(length=120, radius=10, mu=STEEL),
             blade=dict(length=100, width=30, thickness=2, mu=STEEL))
WIRES, OTHERS = ('wire', 'wire'), ('screw', 'drill', 'blade')
SHARE = dict(wires=(0.005, 0.03), tools=(0.08, 0.15))  # of each X-ray, covered by instruments
COVERED = 0.1  # a pixel is covered where the instruments take more than this (attenuation x length)
SPREAD_MM, TRIES, SETS, GRID = 25.0, 300, 3, 192
# The plan's rule: percent of the pairs that must end below 2 mm.
LIMIT = dict(deepfluoro=95, femur=90)
UNCHANGED = dict(deepfluoro=23, femur=28)  # solved without instruments in the practice run of 1 January 2027: a remedy may not solve fewer
SHIFT_PX, FIT = 1, 0.9  # the check of the drawing


# ------------------------------------------------------------------------------------------ solids and their shadows

def _between(origin, slope, half):
    """Where rays enter and leave the slab |x| <= half, for x = origin + t slope."""
    slope = np.where(np.abs(slope) < 1e-12, 1e-12, slope)
    a, b = (-half - origin) / slope, (half - origin) / slope
    return np.minimum(a, b), np.maximum(a, b)


def _frame(item):
    long, wide = np.array(item['long'], float), np.array(item['wide'], float)
    return PARTS[item['part']], np.array(item['centre'], float), long, wide, np.cross(long, wide)


def lengths(item, origin, directions):
    """Millimetres that each ray (unit ``directions``, shape (..., 3)) runs inside one solid."""
    part, centre, long, wide, thick = _frame(item)
    o = origin - centre
    enter, leave = _between(o @ long, directions @ long, part['length'] / 2)
    if 'radius' in part:
        d1, d2, o1, o2 = directions @ wide, directions @ thick, o @ wide, o @ thick
        a, b, c = np.maximum(d1 * d1 + d2 * d2, 1e-18), d1 * o1 + d2 * o2, o1 * o1 + o2 * o2 - part['radius'] ** 2
        root = b * b - a * c
        half = np.sqrt(np.maximum(root, 0)) / a
        found = np.minimum(leave, -b / a + half) - np.maximum(enter, -b / a - half)
        return np.where(root > 0, np.maximum(found, 0), 0.0)
    for axis, size in ((wide, part['width']), (thick, part['thickness'])):
        near, far = _between(o @ axis, directions @ axis, size / 2)
        enter, leave = np.maximum(enter, near), np.minimum(leave, far)
    return np.maximum(leave - enter, 0)


def inside(item, points):
    part, centre, long, wide, thick = _frame(item)
    p = points - centre
    along = np.abs(p @ long) <= part['length'] / 2
    if 'radius' in part:
        return along & ((p @ wide) ** 2 + (p @ thick) ** 2 <= part['radius'] ** 2)
    return along & (np.abs(p @ wide) <= part['width'] / 2) & (np.abs(p @ thick) <= part['thickness'] / 2)


def rays(camera, rows, columns=None):
    """Source and unit ray directions in the CT frame. ``rows`` and ``columns``: stored pixels of the X-ray, counted from the middle of the image.

    The stored image has its columns in the opposite order of the image that the registration compares (``_load_deepfluoro_view`` flips it)."""
    k, pose = camera['intrinsics'], np.array(camera['pose'], float).reshape(4, 4)
    columns = rows if columns is None else columns
    x, y = k['delx'] * columns + k['x0'], -k['dely'] * rows + k['y0']
    d = np.stack(np.broadcast_arrays(x[None], -k['sdd'], y[:, None]), -1)  # DiffDRR's AP frame: (x, y, depth) becomes (x, -depth, y)
    d /= np.linalg.norm(d, axis=-1, keepdims=True)
    return pose[:3, 3], d @ pose[:3, :3].T


def project(camera, points):
    """(row, column) of points of the CT frame, in the pixels of ``rays``."""
    k, pose = camera['intrinsics'], np.array(camera['pose'], float).reshape(4, 4)
    x, depth, y = ((np.asarray(points, float) - pose[:3, 3]) @ pose[:3, :3]).T
    scale = k['sdd'] / -depth
    return np.stack([(k['y0'] - y * scale) / k['dely'], (x * scale - k['x0']) / k['delx']], -1)


def absorbed(solids, camera, positions):
    """Attenuation x length of all solids together."""
    origin, directions = rays(camera, positions)
    return sum((PARTS[s['part']]['mu'] * lengths(s, origin, directions) for s in solids), np.zeros(directions.shape[:2]))


def light(solids, camera, stored):
    """The factor for every pixel of a stored X-ray of ``stored`` x ``stored`` pixels, and the covered share of its calibrated middle."""
    from scipy.ndimage import gaussian_filter
    size = int(camera['intrinsics']['height'])
    edge = (stored - size) // 2  # as _load_deepfluoro_view and XVR cut it
    taken = absorbed(solids, camera, np.arange(stored) + 0.5 - edge - size / 2)
    share = float((taken[edge:edge + size, edge:edge + size] > COVERED).mean())
    return gaussian_filter(SCATTER + (1 - SCATTER) * np.exp(-taken), 1.0, mode='nearest', truncate=4.0), share


# ------------------------------------------------------------------------------------------ the list of drawings

def aims(cameras, landmarks):
    """What each X-ray shows in its middle, at the depth of the bone: the point of its central ray nearest to the mean landmark.
    The two can lie far apart: some pelvic pairs show different sides, and then the central rays meet outside the patient."""
    bone, points = np.asarray(landmarks, float).mean(0), []
    for origin, d in (rays(c, np.zeros(1)) for c in cameras):
        points.append(origin + ((bone - origin) @ d[0, 0]) * d[0, 0])
    return points


def drawing(name, cameras, landmarks):
    """The instruments of one pair, each around a random point between the two aims and in a random direction, redrawn until both X-rays are covered as planned.
    If that fails with one set of the larger instruments, because the two X-rays show different parts, a second (third) set is added."""
    rng = np.random.default_rng(int.from_bytes(hashlib.sha256(f'exp81/{name}'.encode()).digest()[:8], 'big'))
    first, second = aims(cameras, landmarks)

    def place(part):
        long, wide = rng.normal(size=(2, 3))
        long /= np.linalg.norm(long)
        wide -= (wide @ long) * long
        wide /= np.linalg.norm(wide)
        centre = first + rng.uniform() * (second - first)
        return dict(part=part, centre=(centre + rng.normal(size=3) * SPREAD_MM).round(3).tolist(), long=long.round(7).tolist(), wide=wide.round(7).tolist())
    solids, share, tries, grids = [], {}, {}, [(np.arange(GRID) + 0.5) * s / GRID - s / 2 for s in (c['intrinsics']['height'] for c in cameras)]
    for version, choices in (('wires', [WIRES]), ('tools', [OTHERS * k for k in range(1, SETS + 1)])):
        (low, high), taken, attempt = SHARE[version], [absorbed(solids, c, g) for c, g in zip(cameras, grids, strict=True)], 0
        for parts in (p for p in choices for _ in range(TRIES)):
            new, attempt = [place(p) for p in parts], attempt + 1
            shares = [float((before + absorbed(new, c, g) > COVERED).mean()) for before, c, g in zip(taken, cameras, grids, strict=True)]
            if all(low <= s <= high for s in shares):
                break
        else:
            raise ValueError(f'{name}: no drawing of {version} within {SHARE[version]} in {attempt} tries')
        solids, share[version], tries[version] = solids + new, [round(s, 5) for s in shares], attempt
    return dict(solids=solids, share=share, tries=tries)


def content(case, version):
    return case['solids'][:dict(none=0, wires=len(WIRES), tools=None)[version]]


def draw(args):
    """Writes the list for the practice and the test pairs. Only pair names, cameras and landmarks are read, never an X-ray."""
    import torch
    from experiments.coverage import case_seed, load_camera
    pairs, out = exp72.read_json(args.pairs), {}
    for phase in ('practice', 'test'):
        out[phase] = []
        for c in pairs[phase]:
            folder = args.camera_root / c['dataset'] / c['subject']
            if (c['dataset'], c['subject']) == ('femur', 'subject04'):
                raise ValueError('The X-rays of Femur04 are stored as attenuation: a shadow cannot be multiplied into them')
            cameras = [load_camera(folder / 'xrays' / f'{v}.pt') for v in c['views']]
            landmarks = torch.load(folder / 'fiducials.pt', weights_only=True, map_location='cpu').double().reshape(-1, 3).numpy()
            out[phase].append(dict(c, seed=case_seed(c['dataset'], c['subject'], c['views']), **drawing(c['id'], cameras, landmarks)))
    head = dict(schema='DFVR-EXP81-DRAWINGS-1', pairs_sha256=exp67.text_digest(args.pairs), parts=PARTS)
    with args.out.open('x', encoding='utf-8', newline='\n') as f:  # one pair per line
        f.write(json.dumps(head)[:-1] + ''.join(f', "{p}": [\n' + ',\n'.join(map(json.dumps, cases)) + '\n]' for p, cases in out.items()) + '}\n')


@lru_cache(maxsize=1)
def frozen():
    return exp72.read_json(ROOT / DRAWINGS)


def planned(phase):
    return {c['id']: c for c in frozen()[phase]}


def every():
    return {**planned('practice'), **planned('test')}


def bare(case):
    """The pair as exp66's worker reads and records it."""
    return {k: case[k] for k in ('id', 'dataset', 'subject', 'views', 'angle_deg', 'seed')}


def patient_cases(patient, smoke=False):
    cases = [c for c in every().values() if f"{c['dataset']}-{c['subject']}" == patient]
    if not cases:
        raise ValueError(f'{patient}: no pair in the plan')
    return cases[:1] if smoke else cases


def run_names(case_id):
    return tuple(RUNS) if case_id in planned('test') else VERSIONS


# ------------------------------------------------------------------------------------------ copies of the X-rays

def alter(source, target, solids, camera):
    """A copy of one X-ray file whose pixels are multiplied with the light that the instruments let through. Everything else stays."""
    import pydicom
    ds = pydicom.dcmread(source)
    if ds.file_meta.TransferSyntaxUID.is_compressed:
        ds.decompress()
    pixels = ds.pixel_array
    if ds.PhotometricInterpretation != 'MONOCHROME2' or pixels.ndim != 2 or pixels.shape[0] != pixels.shape[1] or pixels.dtype.kind not in 'iu' or pixels.min() < 0:
        raise ValueError(f'{source}: not a square X-ray whose pixels grow with the light')
    if list(ds.get('PatientOrientation') or ()) == ['P', 'F']:
        raise ValueError(f'{source}: XVR may mirror this X-ray, the search would not')
    factor, share = light(solids, camera, len(pixels))
    changed = np.rint(pixels * factor).astype(pixels.dtype)
    ds.PixelData = changed.tobytes()
    ds.save_as(target)
    if not np.array_equal(pydicom.dcmread(target).pixel_array, changed):
        raise ValueError(f'{target}: the written pixels differ')
    return dict(sha256=file_digest(target), share=share)


def file_digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def place_of(images, data_root, version, case):
    """The data folder that holds this version of the pair."""
    return data_root if version == 'none' else images / version / case['id']


def make_copy(data_root, images, version, case):
    """The pair's data folder with altered X-rays. All other files are links to the original ones."""
    from experiments.coverage import load_camera
    source, target = (r / case['dataset'] / case['subject'] for r in (data_root, place_of(images, data_root, version, case)))
    (target / 'xrays').mkdir(parents=True)
    for name in ('volume.nii.gz', 'fiducials.pt', 'warp.txt', *(f'xrays/{v}.pt' for v in case['views'])):
        os.link(source / name, target / name)
    return {v: alter(source / 'xrays' / f'{v}.dcm', target / 'xrays' / f'{v}.dcm', content(case, version), load_camera(source / 'xrays' / f'{v}.pt')) for v in case['views']}


def check_copy(data_root, record, root, dataset, subject, views):
    """Refuses a data folder whose X-rays are not the recorded ones or whose other files are not the original ones."""
    source, target = data_root / dataset / subject, root / dataset / subject
    for name in ('volume.nii.gz', 'fiducials.pt', 'warp.txt', *(f'xrays/{v}.pt' for v in views)):
        if not os.path.samefile(source / name, target / name):
            raise ValueError(f'{target / name}: not the original file')
    for v in views:
        if file_digest(target / 'xrays' / f'{v}.dcm') != record[v]['sha256']:
            raise ValueError(f'{target}: X-ray {v} is not the recorded one')


def images(args):
    from experiments.learning_protocol import verify_development_inputs
    record, begun = {v: {} for v in VERSIONS[1:]}, time.perf_counter()
    for case in patient_cases(args.case_id, args.smoke):
        verify_development_inputs(args.data_root, case['dataset'], case['subject'], case['views'])
        for version in record:
            record[version][case['id']] = make_copy(args.data_root, args.images, version, case)
    exp72.write(args.output / 'images.json', dict(schema=SCHEMA, patient=args.case_id, images=record))
    print('IMAGES', args.case_id, len(record['tools']), 'pairs', round(time.perf_counter() - begun), 's', flush=True)


# ------------------------------------------------------------------------------------------ check of the drawing

def voxels(solids, size=1.0, margin=5.0):
    """(attenuation per voxel, affine) of a volume that holds nothing but the solids. Larger than the CT where they stick out of it."""
    reach = np.array([np.linalg.norm([p['length'] / 2, *([p['radius']] * 2 if 'radius' in p else [p['width'] / 2, p['thickness'] / 2])]) + margin for p in (PARTS[s['part']] for s in solids)])[:, None]
    centres = np.array([s['centre'] for s in solids])
    corner = (centres - reach).min(0)
    filled = np.zeros(np.ceil(((centres + reach).max(0) - corner) / size).astype(int) + 1, np.float32)
    for s, centre, r in zip(solids, centres, reach, strict=True):
        box = tuple(slice(int(a), int(b) + 2) for a, b in zip((centre - r - corner) // size, (centre + r - corner) // size, strict=True))
        points = np.stack(np.meshgrid(*[np.arange(filled.shape[k])[b] for k, b in enumerate(box)], indexing='ij'), -1) * size + corner
        filled[box] = np.maximum(filled[box], inside(s, points) * PARTS[s['part']]['mu'])
    affine = np.diag([size, size, size, 1.0])
    affine[:3, 3] = corner
    return filled, affine


def offset(drawn, rendered, reach=5):
    """(rows, columns, correlation) of the shift of ``drawn`` against ``rendered`` at which both agree best."""
    def fit(r, c):
        a, b = (x[reach:-reach, reach:-reach] for x in (np.roll(drawn, (-r, -c), (0, 1)), rendered))
        return float(np.corrcoef(a.ravel(), b.ravel())[0, 1])
    best = max(((fit(r, c), -abs(r) - abs(c), r, c) for r in range(-reach, reach + 1) for c in range(-reach, reach + 1)))
    return best[2], best[3], best[0]


def agrees(found):
    return max(map(abs, found['shift'])) <= SHIFT_PX and found['fit'] >= FIT and found['mirrored_fit'] < FIT


def check(args):
    """The same solids in an empty volume, rendered by NanoDRR as the search renders the CT, against the shadows in the X-rays as the search loads them."""
    import torch
    from diffdrr.data import read
    from diffdrr.pose import RigidTransform, convert
    from nanodrr.data import Subject
    from torchio import ScalarImage
    from experiments.exp32_reviewer_rebuttal_gpu import _diff_pose_to_nano_rt, _load_deepfluoro_view
    from experiments.exp33_softspot_fixes_gpu import _calibrate_nanodrr_pair
    from experiments.exp66_bone_pipeline import exp54_protocol
    from experiments.learning_protocol import verify_development_inputs
    case, P, device = every()[args.case_id], exp54_protocol(), torch.device('cuda:0')
    verify_development_inputs(args.data_root, case['dataset'], case['subject'], case['views'])
    record = make_copy(args.data_root, args.images, 'tools', case)
    folder, copy = (r / case['dataset'] / case['subject'] for r in (args.data_root, place_of(args.images, args.data_root, 'tools', case)))
    volume = str(folder / 'volume.nii.gz')
    subject, views = read(volume, orientation='AP'), []
    for v in case['views']:
        pose, before, drr, intrinsics = _load_deepfluoro_view(subject, str(folder), v, H=P['height'], device=device)
        _, after, _, _ = _load_deepfluoro_view(subject, str(copy), v, H=P['height'], device=device)
        views.append((v, pose, before, after, drr, intrinsics))
    fixed = torch.tensor(P['canonical_poses'], device=device, dtype=torch.float32)
    canonical = convert(fixed[:, :3], fixed[:, 3:], parameterization='euler_angles', convention='ZYX').matrix
    (_, _, _, _, dA, iA), (_, _, _, _, dB, iB) = views
    _, _, nanoA, nanoB, iso, _ = _calibrate_nanodrr_pair(volume, dA, RigidTransform(canonical[:1]), iA, dB, RigidTransform(canonical[1:]), iB, device, min_ncc=P['parameters']['calibration_min_ncc'])
    filled, to_world = voxels(content(case, 'tools'))
    to_world[:3, 3] += ScalarImage(volume).get_center()  # poses and solids are given in the centred CT, NanoDRR's world is the file's
    solids = Subject.from_images(ScalarImage(tensor=torch.from_numpy(filled)[None], affine=to_world), convert_to_mu=False).to(dtype=torch.float32, device=device)
    found = {}
    for (v, pose, before, after, _, _), nano in zip(views, (nanoA, nanoB), strict=True):
        with torch.no_grad():
            taken = nano(solids, _diff_pose_to_nano_rt(pose.matrix, iso), n_samples=P['nano_samples'], backend='auto')[0, 0].double().cpu().numpy()
        rendered, drawn = 1 - np.exp(-taken), ((before - after) / before.clamp(max=-1))[0, 0].double().cpu().numpy()  # the loader returns minus the stored brightness
        r, c, fit = offset(drawn, rendered)
        found[v] = dict(shift=[r, c], fit=fit, mirrored_fit=offset(drawn[:, ::-1], rendered)[2], rendered_share=float((taken > COVERED).mean()), drawn_share=record[v]['share'])
        found[v]['agrees'] = agrees(found[v])
        print('CHECK', case['id'], v, found[v], flush=True)
    exp72.write(args.output / 'check.json', dict(schema=SCHEMA, case_id=case['id'], views=found))
    if not all(f['agrees'] for f in found.values()):
        raise SystemExit(f"{case['id']}: the drawn shadows are not where the renderer sees the instruments")


# ------------------------------------------------------------------------------------------ network and starts

class Operated(exp72.Patient):
    """exp72's patient with the X-rays of this experiment's pairs (of one pair in the small run)."""

    def __init__(self, args):
        self.cases, self.taught = patient_cases(args.case_id, args.smoke), args.study == 'taught'
        super().__init__(args)

    def trainer(self, updates, state=None):
        trainer = super().trainer(updates, state)
        if self.taught:
            from experiments import exp81_remedies
            exp81_remedies.teach(trainer, SEED)
        return trainer

    def checked_views(self, data_root):
        from experiments import learning_protocol
        views = sorted({v for c in self.cases for v in c['views']})
        learning_protocol.verify_development_inputs(data_root, self.dataset, self.subject, views)
        learning_protocol.verify_warp(self.folder / 'warp.txt', self.dataset, self.subject)
        return views


def network(args):
    """One training on the patient's CT without X-rays, then the prediction for the first X-ray of every pair in every version."""
    from experiments.native_density_cache import density_patch
    patient, record = Operated(args), exp72.read_json(args.record)['images']
    home, updates, rosters = patient.folder, TRIAL_UPDATES if args.smoke else UPDATES, {v: [] for v in VERSIONS}
    with density_patch(patient.module, patient.density):
        exp72.seed_all(SEED)
        trainer, begun = patient.trainer(updates), time.perf_counter()
        losses = [float(trainer.step(step, None)[0]['dgeo']) for step in range(updates)]
        if not all(map(math.isfinite, losses)):
            raise ValueError(f'{args.case_id}: nonfinite training')
        spent = time.perf_counter() - begun
        for version, cases in rosters.items():
            for case in patient_cases(args.case_id, args.smoke):
                root, where = place_of(args.images, args.data_root, version, case), (case['dataset'], case['subject'])
                if version != 'none':
                    check_copy(args.data_root, record[version][case['id']], root, *where, case['views'])
                patient.folder = home if version == 'none' else root / where[0] / where[1]
                found = {START: patient.predict(trainer, case['views'][:1])}
                exp73.add_updates(patient, found)
                cases += exp73.roster([bare(case)], found, (START,))['cases']
    for version, cases in rosters.items():
        exp72.write(args.output / f'roster-{version}.json', dict(schema=SCHEMA, version=version, cases=cases))
    starts = {v: round(median(c['starts'][START]['init_mtre_mm'] for c in cases), 1) for v, cases in rosters.items()}
    exp72.write(args.output / 'network.json', dict(schema=SCHEMA, study=args.study, patient=args.case_id, seed=SEED, updates=updates, training_s=spent, last_dgeo_mm=median(losses[-20:]), median_start_mm=starts))
    print('NETWORK', args.study, args.case_id, round(spent), 's', 'median start error', starts, flush=True)


# ------------------------------------------------------------------------------------------ search and one task of the job

def one_start(P):
    """exp66's running protocol with the network's prediction as its only start."""
    return exp72.customise(P, tiers=(START,), label='exp81')


def search(args):
    """exp66's worker on one version of a pair. It hashes its inputs against the pinned catalog, which cannot know the altered X-rays: for
    those the originals are checked against the catalog, and the altered ones against the record of the step that made them."""
    from experiments import exp66_bone_pipeline as exp66, learning_protocol
    (version, arm), case = RUNS[args.run], every()[args.case_id]
    protocol, verify, root = exp66.exp54_protocol, learning_protocol.verify_development_inputs, place_of(args.images, args.data_root, version, case)
    os.environ.update(DFVR_EXP67='views', DFVR_EXP67_ROSTER=str(args.roster.resolve()))
    exp66.exp54_protocol = lambda: one_start(protocol())
    if version != 'none':
        record = exp72.read_json(args.record)['images'][version][case['id']]

        def verify_both(data_root, dataset, subject, views):
            verify(args.data_root, dataset, subject, views)
            check_copy(args.data_root, record, data_root, dataset, subject, views)
        learning_protocol.verify_development_inputs = verify_both
    work = argparse.Namespace(case_id=args.case_id, arm=arm, data_root=root, output=args.output, smoke=False)
    try:
        if METHODS[args.study][1]:
            from experiments import exp81_remedies as remedies
            with remedies.metal_left_out() as used:
                exp66.worker(work)
            exp72.write(args.output / 'metal.json', dict(schema=SCHEMA, x_rays=used()))
            remedies.check_use(used(), spectral=arm == exp67.HYBRID)
        else:
            exp66.worker(work)
    finally:
        learning_protocol.verify_development_inputs = verify


def searched(output, study):
    """The pairs of a study that were searched so far, {pair: {run: solved}}. A process that stopped twice is unsolved."""
    found = {}
    for path in sorted((output / study).glob('*/complete.json')):
        attempts = exp72.read_json(path)['attempts']
        if attempts:
            last = path.parent / 'again' if len(attempts) > 1 else path.parent
            found[path.parent.name] = {r: not code and exp72.ok(exp72.read_json(last / r / 'result.json')['rows'][0]) for r, code in attempts[-1].items()}
    return found


def out_of_reach(output, study):
    """Whether a remedy can no longer reach its limits on the practice pairs, however the remaining pairs end."""
    cases, lost = planned('practice'), {}
    for i, runs in searched(output, study).items():
        for version in VERSIONS:
            key = version, cases[i]['dataset']
            lost[key] = lost.get(key, 0) + (not runs[version])
    return any(n - lost.get(key, 0) < least for key, (n, least) in limits(cases, study).items())


def run(args):
    """One task. A pair of which a process stops with an error runs once more in all versions. The network trained with instruments needs the X-rays
    of the study `network`, and every pair its network."""
    folder, home = args.output / args.study / args.case_id, args.data_root.parent
    folder.mkdir(parents=True, exist_ok=False)
    pictures, case = home / 'exp81-images' / args.output.name, ('--case-id', args.case_id)

    def child(command, output, *extra):
        return exp72.child(args, command, output, *case, '--study', args.study, *extra, module=MODULE)
    if args.study == 'check':
        attempts = [dict(check=child('check', folder / 'check', '--images', home / 'exp81-images' / 'check'))]
    elif args.study in ('network', 'taught'):
        shared, record = home / 'exp81-shared', args.output / 'network' / args.case_id / 'images' / 'images.json'
        if not shared.exists():
            exp72.fetch_shared(shared)
        attempts = [dict(images=child('images', folder / 'images', '--images', pictures)) if args.study == 'network' else {}]
        if not any(attempts[0].values()):
            attempts[0]['network'] = child('network', folder / 'network', '--images', pictures, '--record', record, '--shared', shared,
                                           '--private', home / 'exp81-private' / f'{args.output.name}-{args.case_id}')
    elif args.study in ENDS_EARLY and out_of_reach(args.output, args.study):
        attempts = []
    else:
        pair = every()[args.case_id]
        patient = f"{pair['dataset']}-{pair['subject']}"
        rosters, record = args.output / METHODS[args.study][0] / patient / 'network', args.output / 'network' / patient / 'images' / 'images.json'

        def searches(into):
            return {r: child('search', into / r, '--run', r, '--roster', rosters / f'roster-{RUNS[r][0]}.json', '--record', record, '--images', pictures) for r in run_names(args.case_id)}
        attempts = [searches(folder)]
        if any(attempts[0].values()):
            attempts.append(searches(folder / 'again'))
    exp72.write(folder / 'complete.json', dict(schema=SCHEMA, study=args.study, case_id=args.case_id, smoke=args.smoke, attempts=attempts))
    print('EXP81_TASK', args.study, args.case_id, 'not searched, a limit is out of reach' if not attempts else attempts if any(attempts[0].values()) else 'ok', flush=True)
    if attempts and any(attempts[-1].values()):
        raise SystemExit(f'{args.case_id}: a step failed; logs retained')


# ------------------------------------------------------------------------------------------ analysis

def needed(dataset, n):
    return -(-LIMIT[dataset] * n // 100)


def limits(cases, study):
    """{(version, data set): (pairs, pairs that must be solved)}. In practice a remedy may not solve fewer pairs without instruments than the unchanged method."""
    size = {d: sum(c['dataset'] == d for c in cases.values()) for d in {c['dataset'] for c in cases.values()}}
    floor = UNCHANGED if study != 'pair' and cases.keys() == planned('practice').keys() else {}
    return {(v, d): (n, max(needed(d, n), floor.get(d, 0) if v == 'none' else 0)) for v in VERSIONS for d, n in size.items()}


def sign_test(a, b):
    """Exact two-sided sign test for ``a`` against ``b`` pairs that only one of two searches solved."""
    n = a + b
    return min(1.0, 2 * sum(math.comb(n, k) for k in range(min(a, b) + 1)) / 2 ** n)


def judge(results, cases, study='pair'):
    """``results``: {run: {pair: row}}, every planned search exactly once. ``passed`` is None if the pairs are too hard even without instruments.
    A remedy that ended early has fewer pairs, and then a limit must be out of reach."""
    runs, rule, pairs = run_names(next(iter(cases))), limits(cases, study), len(cases)
    if set(results) != set(runs) or any(set(rows) != set(results['none']) for rows in results.values()) or not results['none']:
        raise ValueError('Results differ from the planned searches')
    cases = {i: c for i, c in cases.items() if i in results['none']}
    if len(cases) != len(results['none']) or len(cases) < pairs and study not in ENDS_EARLY:
        raise ValueError('Results differ from the planned pairs')
    solved = {r: {i for i in cases if exp72.ok(rows[i])} for r, rows in results.items()}

    def tally(key):
        groups = {}
        for i, c in cases.items():
            groups.setdefault(key(c), []).append(i)
        return {r: {g: [sum(i in solved[r] for i in ids), len(ids)] for g, ids in groups.items()} for r in runs}
    counts = {r: {d: [s, n, rule[RUNS[r][0], d][1]] for d, (s, n) in found.items()} for r, found in tally(lambda c: c['dataset']).items()}
    within = {v: all(rule[v, d][0] - (n - s) >= least for d, (s, n, least) in counts[v].items()) for v in VERSIONS}  # if all other pairs were solved
    if len(cases) < pairs and all(within.values()):
        raise ValueError('The remedy ended although its limits were within reach')
    reached = {v: ok if len(cases) == pairs or not ok else None for v, ok in within.items()}  # None: too few pairs for a verdict

    def errors(run, key, dataset=None):
        return [e for i, c in cases.items() if dataset in (None, c['dataset']) and (e := results[run][i][key]) is not None]
    out = dict(passed={v: reached[v] if reached['none'] else None for v in VERSIONS[1:]}, reached=reached, every_limit=all(reached.values()), searched=len(cases), solved=counts,
               patients=tally(lambda c: f"{c['dataset']}-{c['subject']}"),
               lost={v: sorted(solved['none'] - solved[v]) for v in VERSIONS[1:]}, only_with={v: sorted(solved[v] - solved['none']) for v in VERSIONS[1:]},
               start_mm={v: {d: median(errors(v, 'init_mtre_mm', d)) for d in counts[v]} for v in VERSIONS}, largest_mm={r: max(errors(r, 'final_mtre_mm'), default=None) for r in runs})
    if 'tools-spatial' in runs:
        fourier, spatial = solved['tools'], solved['tools-spatial']
        a, b = len(fourier - spatial), len(spatial - fourier)
        out['renderers'] = dict(only_fourier=a, only_spatial=b, p=sign_test(a, b))
    return out


@lru_cache(maxsize=1)
def expected_protocol():
    from experiments import exp66_bone_pipeline as exp66
    with exp67.use_study('views'):
        return exp73.comparable(one_start(exp66.exp54_protocol()))


@lru_cache(maxsize=1)
def catalog():
    return {e['path']: e for e in exp72.read_json(ROOT / CATALOG)['files']}


def checked(result, case, run, digest, record):
    """The row of one search, if it was the planned search from the predicted start on the X-rays that were made for it."""
    where, (version, arm), folder = f"{case['id']} {run}", RUNS[run], f"{case['dataset']}/{case['subject']}/"
    if result['case'] != bare(case) or result['arm'] != arm or result['smoke']:
        raise ValueError(f'{where}: another case or renderer')
    if exp73.comparable(result['protocol']) != expected_protocol() or result['protocol']['exp67']['roster_sha256'] != digest:
        raise ValueError(f'{where}: another search or list of starts')
    inputs = {n: catalog()[folder + n]['sha256'] for n in ('volume.nii.gz', 'fiducials.pt', *(f'xrays/{v}.{e}' for v in case['views'] for e in ('pt', 'dcm')))}
    if version != 'none':
        inputs.update({f'xrays/{v}.dcm': record[version][case['id']][v]['sha256'] for v in case['views']})
    if result['input_sha256'] != inputs:
        raise ValueError(f'{where}: the search saw other files')
    row, = result['rows']
    if row['tier'] != START or not np.allclose(np.array(row['initial_delta']).reshape(4, 4), case['starts'][START]['initial_pose'], rtol=0, atol=1e-3):
        raise ValueError(f'{where}: the search did not begin at the prediction')
    return row


def aggregate(args):
    (trained, masked), remedies = METHODS[args.study], None
    if masked:
        from experiments import exp81_remedies as remedies
    cases, starts, digests, record = planned(args.phase), {v: {} for v in VERSIONS}, {}, {v: {} for v in VERSIONS[1:]}
    results, sources, gpus, repeated, stopped = {r: {} for r in run_names(next(iter(cases)))}, set(), {}, [], {}
    with zipfile.ZipFile(args.results) as z:
        names = [n for n in z.namelist() if n.startswith('full/')]
        for patient in sorted({f"{c['dataset']}-{c['subject']}" for c in cases.values()}):
            for version, made in json.loads(z.read(f'full/network/{patient}/images/images.json'))['images'].items():
                record[version].update(made)
            if (kind := json.loads(z.read(f'full/{trained}/{patient}/network/network.json')).get('study', 'network')) != trained:
                raise ValueError(f'{patient}: the network of study {kind} instead of {trained}')
            for version in VERSIONS:
                text = z.read(f'full/{trained}/{patient}/network/roster-{version}.json')
                for c in json.loads(text)['cases']:
                    starts[version][c['id']], digests[version, c['id']] = c, hashlib.sha256(text.replace(b'\r\n', b'\n')).hexdigest()
        if any({i: {k: x for k, x in c.items() if k != 'starts'} for i, c in found.items()} != {i: bare(c) for i, c in cases.items()} for found in starts.values()):
            raise ValueError('The networks ran for other pairs than the planned ones')
        for version, made in record.items():
            if set(made) != set(cases) or any(abs(made[i][v]['share'] - share) > 0.005 for i, c in cases.items() for v, share in zip(c['views'], c['share'][version], strict=True)):
                raise ValueError(f'{version}: the X-rays do not hold the planned drawings')
        for i, case in cases.items():
            name = f'full/{args.study}/{i}/complete.json'
            if name not in names:
                raise ValueError(f'{i}: no finished task')
            attempts = json.loads(z.read(name))['attempts']
            if not attempts:  # not searched: a limit was out of reach
                continue
            if len(attempts) > 1:  # a process stopped with an error: only the second attempt counts
                repeated.append(i)
            for run, code in attempts[-1].items():
                version = RUNS[run][0]
                if code:  # stopped again: unsolved
                    stopped.setdefault(i, []).append(run)
                    results[run][i] = dict(init_mtre_mm=starts[version][i]['starts'][START]['init_mtre_mm'], status='stopped', final_mtre_mm=None)
                    continue
                where = f"full/{args.study}/{i}/{'again/' if len(attempts) > 1 else ''}{run}/"
                result = json.loads(z.read(where + 'result.json'))
                results[run][i] = checked(result, dict(case, starts=starts[version][i]['starts']), run, digests[version, i], record)
                if (where + 'metal.json' in names) != masked:
                    raise ValueError(f'{i} {run}: metal was {"not " if masked else ""}left out of this search')
                if masked:
                    remedies.check_use(json.loads(z.read(where + 'metal.json'))['x_rays'], spectral=RUNS[run][1] == exp67.HYBRID)
                sources.add(result['source_archive_sha256'])
                gpus.setdefault(i, set()).add(result['gpu_uuid'])
    if sources != {args.source_sha256}:
        raise ValueError('The results do not come from the source archive of the receipt')
    if any(len(g) != 1 for g in gpus.values()):
        raise ValueError('The searches of one pair ran on different GPUs')
    out = dict(schema=SCHEMA, phase=args.phase, study=args.study, **judge(results, cases, args.study), gpus=len(set().union(*gpus.values())), source_archive_sha256=args.source_sha256, repeated=repeated, stopped=stopped,
               rows={i: {r: dict(start_mm=rows[i]['init_mtre_mm'], final_mm=rows[i]['final_mtre_mm']) for r, rows in results.items()} for i in results['none']})
    exp72.write(args.out, out)
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)
    commands = dict(run=run, check=check, images=images, network=network, search=search)
    for name in commands:
        c = sub.add_parser(name)
        for option in ('data-root', 'output'):
            c.add_argument(f'--{option}', type=Path, required=True)
        for option in ('images', 'record', 'roster', 'shared', 'private', 'cache-root'):
            c.add_argument(f'--{option}', type=Path)
        c.add_argument('--case-id', required=True)
        c.add_argument('--run', choices=tuple(RUNS))
        c.add_argument('--study', choices=('check', 'network', 'taught', *METHODS), required=True)
        c.add_argument('--smoke', action='store_true')
        c.add_argument('--gpu-index', type=int)
    c = sub.add_parser('draw')
    for option in ('pairs', 'camera-root', 'out'):
        c.add_argument(f'--{option}', type=Path, required=True)
    c = sub.add_parser('aggregate')
    c.add_argument('--results', type=Path, required=True)
    c.add_argument('--source-sha256', required=True, help='archive_sha256 of the source receipt')
    c.add_argument('--phase', choices=('practice', 'test'), required=True)
    c.add_argument('--study', choices=tuple(METHODS), default='pair')
    c.add_argument('--out', type=Path, required=True)
    args = p.parse_args(argv)
    if args.command == 'draw':
        draw(args)
    elif args.command == 'aggregate':
        print(json.dumps({k: v for k, v in aggregate(args).items() if k != 'rows'}, indent=1))
    else:
        commands[args.command](args)


if __name__ == '__main__':
    main()
