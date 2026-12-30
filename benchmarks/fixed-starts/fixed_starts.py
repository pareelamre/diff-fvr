"""Fixed starting poses for registering a CT to X-rays, and one way to score the results. README.md explains the rest.

    python fixed_starts.py download --data DATA                    # 256 files, 1.4 GB
    python fixed_starts.py prepare --data DATA --out cases.json    # what a method needs for every start
    python fixed_starts.py score --data DATA mine.json results/*.json

Needs NumPy and PyTorch (the data set stores its cameras as PyTorch files); ``download`` also needs huggingface_hub, and
``load_xray`` needs pydicom.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import median
import sys
from typing import NamedTuple

import numpy as np

STARTS = Path(__file__).resolve().with_name('starts.json')
PARTS = ('near', 'far', 'practice')
ANATOMY = {'deepfluoro': 'pelvis', 'femur': 'femur'}
DOUBTFUL_REFERENCE = ('femur', 'subject04')
LIMITS_MM = (2, 5)
START_TOLERANCE_MM = .001
LARGEST_RESULT = 5_000_000  # bytes; 312 poses need about 70,000
LONGEST_NAME = 80


class Problem(Exception):
    """Something the user has to correct. The text says what."""


class Start(NamedTuple):
    part: str
    pair: str
    label: str
    dataset: str
    subject: str
    views: tuple


def parse(name):
    """'near/deepfluoro_subject02_000-098/native' names the part, the pair (data set, specimen, first and second X-ray) and the start."""
    part, pair, label = name.split('/')
    dataset, subject, views = pair.split('_')
    return Start(part, pair, label, dataset, subject, tuple(views.split('-')))


def xray(s, i):
    return f'{s.dataset}/{s.subject}/{s.views[i]}'


def camera_file(s, i):
    return f'{s.dataset}/{s.subject}/xrays/{s.views[i]}.pt'


def image_file(s, i):
    return f'{s.dataset}/{s.subject}/xrays/{s.views[i]}.dcm'


def ct_file(s):
    return f'{s.dataset}/{s.subject}/volume.nii.gz'


def landmark_file(s):
    return f'{s.dataset}/{s.subject}/fiducials.pt'


def needed(s):
    return [ct_file(s), landmark_file(s)] + [f(s, i) for i in (0, 1) for f in (camera_file, image_file)]


def is_marked(s, starts):
    return any(xray(s, i) in starts['marked_xrays'] for i in (0, 1))


def once(pairs):
    """JSON objects as dictionaries, but a name that is given twice is an error instead of the last one winning."""
    names = [name for name, _ in pairs]
    if len(set(names)) < len(names):
        raise ValueError(f'{next(n for n in names if names.count(n) > 1)!r} is given twice')
    return dict(pairs)


def read_json(path):
    try:
        return json.loads(Path(path).read_text(encoding='utf-8'), object_pairs_hook=once)
    except (OSError, ValueError, RecursionError) as e:
        raise Problem(f'{path} cannot be read: {e}') from e


def read_starts(path=STARTS):
    return read_json(path)


# ------------------------------------------------------------------------------------------------------------------ poses

def rigid(value, name):
    """A 4x4 camera-to-CT matrix. None stands for a failed registration, as do numbers that are not finite."""
    if value is None:
        return None
    try:
        T = np.array(value, float)
    except (TypeError, ValueError):
        T = np.empty(0)
    if T.shape != (4, 4):
        raise Problem(f'{name}: a pose must be a 4x4 matrix or null')
    if not np.isfinite(T).all():
        return None
    R = T[:3, :3]
    if np.abs(T[3] - [0, 0, 0, 1]).max() > 1e-6 or np.abs(R.T @ R - np.eye(3)).max() > 1e-4 or np.linalg.det(R) < 0:
        raise Problem(f'{name}: this pose is not rigid (rotation in the first three columns, shift in the last, 0 0 0 1 below; six decimals or more)')
    return T


def shifted(shift, reference):
    """The reference pose moved about the centre of the CT: turns about z, y and x (rad, x first), after a shift along x, y and z (mm)."""
    (cz, cy, cx), (sz, sy, sx) = np.cos(shift[:3]), np.sin(shift[:3])
    M = np.eye(4)
    M[:3, :3] = (np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]]) @ np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
                 @ np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]]))
    M[:3, 3] = M[:3, :3] @ shift[3:]
    return M @ reference


def start_pose(start, reference):
    return np.array(start['pose'], float) if 'pose' in start else shifted(start['shift'], reference)


def mtre(T, reference, landmarks):
    """Mean distance (mm) between the landmarks as placed by the two camera poses."""
    M = T @ np.linalg.inv(reference)
    return float(np.linalg.norm(landmarks @ M[:3, :3].T + M[:3, 3] - landmarks, axis=1).mean())


# --------------------------------------------------------------------------------------------------------------- the data set

class Data:
    """The user's copy of the data set. Every file is compared with the version of the test set before it is used."""

    def __init__(self, root, starts):
        self.root, self.files, self.checked, self.loaded = Path(root), starts['dataset']['files'], set(), {}

    def path(self, name):
        path = self.root / name
        if name not in self.checked:
            size, digest = self.files[name]
            if not path.is_file():
                raise Problem(f'{name} is missing in {self.root}; "download" fetches it')
            if path.stat().st_size != size or sha256(path) != digest:
                raise Problem(f'{name} differs from the version of this test set; delete it and use "download"')
            self.checked.add(name)
        return path

    def load(self, name):
        if name not in self.loaded:
            try:
                import torch
            except ModuleNotFoundError as e:
                raise Problem('PyTorch is needed to read the camera files: pip install torch') from e
            self.loaded[name] = torch.load(self.path(name), weights_only=True, map_location='cpu')
        return self.loaded[name]

    def pose(self, s, i):
        return self.load(camera_file(s, i))['pose'].double().numpy().reshape(4, 4)

    def camera(self, s, i):
        c = self.load(camera_file(s, i))['intrinsics']
        return dict(size=int(c['height']), sdd=float(c['sdd']), delx=float(c['delx']), x0=float(c['x0']), y0=float(c['y0']))

    def landmarks(self, s):
        return self.load(landmark_file(s)).double().numpy().reshape(-1, 3)


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while block := f.read(1 << 20):
            h.update(block)
    return h.hexdigest()


def attenuation(raw, x):
    """The square, calibrated part of a stored X-ray, in the layout of DiffDRR (mirrored left to right), larger where more is absorbed.

    An X-ray stored as intensity is only negated. If your image comparison needs line integrals, take the logarithm yourself.
    """
    n, side = x['size'], raw.shape[0]
    if raw.ndim != 2 or raw.shape[1] != side or side < n:
        raise Problem(f'an X-ray of {n} x {n} pixels or more is needed, got {raw.shape}')
    first = (side - n) // 2
    crop = raw[first:first + n, first:first + n].astype(np.float32)
    return (crop if x['stored_as'] == 'line integrals' else -crop)[:, ::-1].copy()


def load_xray(data, x):
    """The image of one entry of a case's ``xrays``."""
    import pydicom
    return attenuation(pydicom.dcmread(Path(data) / x['dicom']).pixel_array, x)


def cases(data, starts):
    """Everything a method needs for each start. Reference poses are left out."""
    line_integrals = starts['stored_as_line_integrals']
    for name, start in starts['starts'].items():
        s = parse(name)
        reference, second = data.pose(s, 0), data.pose(s, 1)
        T = start_pose(start, reference)
        error = mtre(T, reference, data.landmarks(s))
        if abs(error - start['error_mm']) > START_TOLERANCE_MM:
            raise Problem(f"{name}: the start is {error:.4f} mm off, but should be {start['error_mm']:.4f} mm off")
        for file in needed(s):
            data.path(file)
        stored = 'line integrals' if f'{s.dataset}/{s.subject}' in line_integrals else 'intensity'
        yield dict(start=name, part=s.part, ct=ct_file(s), start_pose=T.tolist(), second_from_first=(np.linalg.inv(reference) @ second).tolist(),
                   xrays=[dict(name=xray(s, i), dicom=image_file(s, i), stored_as=stored, **data.camera(s, i)) for i in (0, 1)], marked=is_marked(s, starts))


# ------------------------------------------------------------------------------------------------------------------ scoring

def read_results(path, starts):
    """A result file: the method's name, the number of X-rays it uses, and a pose or null for each start.

    Such files also come from strangers, by pull request, so nothing in them is trusted.
    """
    if Path(path).exists() and not Path(path).is_file():
        raise Problem(f'{path} is not a file')
    if Path(path).exists() and Path(path).stat().st_size > LARGEST_RESULT:
        raise Problem(f'{path} is larger than {LARGEST_RESULT / 1e6:.0f} MB; a result file has only poses')
    r = read_json(path)
    if not isinstance(r, dict) or not isinstance(r.get('poses'), dict):
        raise Problem(f'{path}: "poses" must map the names of the starts to poses')
    name = r.get('method')
    if not isinstance(name, str) or not name.strip() or len(name) > LONGEST_NAME or not name.isprintable() or set(name) & set('|<>[]`\\'):
        raise Problem(f'{path}: "method" must be the name of the method: one line of at most {LONGEST_NAME} characters, without | < > [ ] ` or a backslash')
    if type(r.get('xrays')) is not int or r['xrays'] not in (1, 2):
        raise Problem(f'{path}: "xrays" must be 1 or 2, the number of X-rays the method uses')
    if not r['poses']:
        raise Problem(f'{path} has no poses')
    unknown = [n for n in r['poses'] if n not in starts['starts']]
    if unknown:
        raise Problem(f'{path}: no start is called {unknown[0]!r} ({len(unknown)} unknown names)')
    return dict(r, poses={n: rigid(T, n) for n, T in r['poses'].items()})


def counts(errors):
    values = list(errors.values())
    close = [v for v in values if v < LIMITS_MM[-1]]
    return dict(n=len(values), **{f'below_{limit}mm': sum(v < limit for v in values) for limit in LIMITS_MM}, median_mm=median(close) if close else None)


def score(data, results, starts):
    """Counts for each part of which the results contain at least one start; the missing starts of that part are failures."""
    data = data if isinstance(data, Data) else Data(data, starts)
    names, poses = {n: parse(n) for n in starts['starts']}, results['poses']
    errors, parts = {}, {}
    for part in PARTS:
        here = {n: s for n, s in names.items() if s.part == part}
        if not any(n in poses for n in here):
            continue
        found = {n: math.inf if poses.get(n) is None else mtre(poses[n], data.pose(s, 0), data.landmarks(s)) for n, s in here.items()}
        groups = {'all': lambda s: True, **{a: (lambda s, d=d: s.dataset == d) for d, a in ANATOMY.items()},
                  'without marked X-rays': lambda s: not is_marked(s, starts), 'without Femur04': lambda s: (s.dataset, s.subject) != DOUBTFUL_REFERENCE}
        parts[part] = {g: counts({n: found[n] for n, s in here.items() if keep(s)}) for g, keep in groups.items()}
        parts[part]['all']['missing'] = sum(n not in poses for n in here)
        errors.update(found)
    return dict(method=results['method'], xrays=results['xrays'], parts=parts, errors_mm={n: None if math.isinf(e) else round(e, 4) for n, e in errors.items()})


def tables(scores):
    """One table for each part, one line for each method."""
    lines = []
    for part in PARTS:
        rows = [s for s in scores if part in s['parts']]
        if not rows:
            continue
        total = rows[0]['parts'][part]['all']['n']
        lines += ['', f'{part} ({total} starts)', '',
                  '| Method | X-rays | Pelvis < 2 mm | Femur < 2 mm | **All < 2 mm** | All < 5 mm | Median of those < 5 mm | < 2 mm without marked X-rays | < 2 mm without Femur04 |',
                  '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
        for s in rows:
            p = s['parts'][part]

            def ratio(group, limit=2):
                return f"{p[group][f'below_{limit}mm']}/{p[group]['n']}"
            middle = p['all']['median_mm']
            lines.append(f"| {s['method']} | {s['xrays']} | {ratio('pelvis')} | {ratio('femur')} | **{ratio('all')}** | {ratio('all', 5)} | "
                         f"{'-' if middle is None else format(middle, '.2f')} | {ratio('without marked X-rays')} | {ratio('without Femur04')} |")
        lines += [''] + [f"{s['method']}: {missing} of {total} starts of {part} are missing and count as failures"
                         for s in rows if (missing := s['parts'][part]['all']['missing'])]
        if absent := [s['method'] for s in scores if part not in s['parts']]:
            lines.append(f"Not run on {part}: {', '.join(absent)}")
    return '\n'.join(lines).strip()


def score_starts(data, starts):
    """The starting poses as if they were results, so that a method's change of coordinates can be checked."""
    poses = {n: start_pose(v, data.pose(parse(n), 0)) for n, v in starts['starts'].items()}
    return score(data, dict(method='Starting poses', xrays=1, poses=poses), starts)


# ----------------------------------------------------------------------------------------------------------------- commands

def download(args, starts):
    from huggingface_hub import snapshot_download
    d = starts['dataset']
    print(f"{len(d['files'])} files, {sum(size for size, _ in d['files'].values()) / 1e9:.1f} GB, from {d['repo']} ({d['revision'][:7]})")
    print('\n'.join(f'  {name}: {text}' for name, text in d['licenses'].items()))
    snapshot_download(d['repo'], repo_type='dataset', revision=d['revision'], local_dir=args.data, allow_patterns=sorted(d['files']), token=False)


def prepare(args, starts):
    found = list(cases(Data(args.data, starts), starts))
    args.out.write_text('{"cases": [\n' + ',\n'.join(json.dumps(c) for c in found) + '\n]}\n', encoding='utf-8')
    print(f'{len(found)} starts written to {args.out}; all files match the version of the test set')


def run_score(args, starts):
    data = Data(args.data, starts)
    if not args.results and not args.starts:
        raise Problem('give at least one result file, or --starts')
    files = [f for path in args.results for f in (sorted(path.parent.glob(path.name)) if '*' in path.name else [path])]
    if args.results and not files:
        raise Problem(f'no result file matches {args.results[0]}')
    scores = [score(data, read_results(path, starts), starts) for path in files]
    if args.starts:
        scores.insert(0, score_starts(data, starts))
        print('\n'.join(f'{n}: {e:.3f} mm' for n, e in scores[0]['errors_mm'].items()), end='\n\n')
    print(tables(scores))
    if args.out:
        args.out.write_text('[\n' + ',\n'.join(json.dumps(s) for s in scores) + '\n]\n', encoding='utf-8')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(required=True)
    for name, action, text in (('download', download, 'fetch the X-rays, CTs, cameras and landmarks'), ('prepare', prepare, 'check the files and write what a method needs'),
                               ('score', run_score, 'compare results')):
        p = commands.add_parser(name, help=text)
        p.add_argument('--data', type=Path, required=True, help='folder of the data set')
        p.add_argument('--list', type=Path, default=STARTS, help=argparse.SUPPRESS)
        p.set_defaults(action=action)
        if name == 'prepare':
            p.add_argument('--out', type=Path, default=Path('cases.json'))
        if name == 'score':
            p.add_argument('results', type=Path, nargs='*')
            p.add_argument('--starts', action='store_true', help='also score the starting poses themselves')
            p.add_argument('--out', type=Path, help='also write the scores to this file')
    args = parser.parse_args(argv)
    args.action(args, read_starts(args.list))


if __name__ == '__main__':
    try:
        main()
    except Problem as e:
        sys.exit(f'Error: {e}')
