"""Run Diff-FVR's public search on every start. A template for other methods: replace ``register``.

    pip install "diff-fvr[registration]"
    python fixed_starts.py prepare --data DATA --out cases.json
    python example_diff_fvr.py --data DATA --cases cases.json --out diff_fvr.json

Needs a CUDA GPU, about 20 s for each start on a Tesla T4 (under two hours for all). The result file is saved after every start, and a stopped run goes on where it was.
"""
import argparse
from functools import lru_cache
import importlib.metadata
import json
from pathlib import Path
from statistics import median
import time

from fixed_starts import PARTS, load_xray


def register(case, data):
    """The camera-to-CT pose of the case's first X-ray. Only ``start_pose``, the images and the cameras are used."""
    from fvr import CameraView, register_two_views
    first, second = case['xrays']
    identity = [[float(i == j) for j in range(4)] for i in range(4)]
    views = [CameraView(image=image(data, x['name'], json.dumps(x)), sdd=x['sdd'], delx=x['delx'], x0=x['x0'], y0=x['y0'], pose=pose)
             for x, pose in ((first, identity), (second, case['second_from_first']))]  # only their relative pose matters
    return register_two_views(ct(data / case['ct']), *views, case['start_pose']).pose.tolist()


@lru_cache(maxsize=4)
def image(data, name, entry):
    return load_xray(data, json.loads(entry))


@lru_cache(maxsize=1)
def ct(path):
    from diffdrr.data import read
    return read(str(path), orientation='AP')


def save(path, result):
    part = path.with_suffix('.part')
    part.write_text(json.dumps(result, indent=1), encoding='utf-8')
    part.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--cases', type=Path, default=Path('cases.json'))
    parser.add_argument('--out', type=Path, default=Path('diff_fvr.json'))
    parser.add_argument('--part', choices=PARTS, help='run this part only')
    args = parser.parse_args()

    import torch
    result = dict(method='Diff-FVR (public function)', xrays=2, gpu=torch.cuda.get_device_name() if torch.cuda.is_available() else 'none',
                  software={p: importlib.metadata.version(p) for p in ('diff-fvr', 'torch', 'nanodrr', 'diffdrr')}, median_seconds=None, seconds={}, poses={})
    if args.out.exists():
        saved = json.loads(args.out.read_text(encoding='utf-8'))
        if {k: saved[k] for k in ('method', 'gpu', 'software')} != {k: result[k] for k in ('method', 'gpu', 'software')}:
            raise SystemExit(f'{args.out} comes from another GPU or software; choose another --out')
        result.update(poses=saved['poses'], seconds=saved['seconds'])
    cases = [c for c in json.loads(args.cases.read_text(encoding='utf-8'))['cases'] if args.part in (None, c['part'])]
    for number, case in enumerate(sorted(cases, key=lambda c: c['ct']), 1):
        if case['start'] in result['poses']:
            continue
        begin = time.perf_counter()
        try:
            pose = register(case, args.data)
        except torch.cuda.OutOfMemoryError:  # says something about this GPU, not about the method
            raise
        except (ValueError, RuntimeError) as e:  # a start that cannot be registered counts as a failure; any other error stops the run
            pose = None
            print(f"{case['start']} failed: {e}")
        result['seconds'][case['start']] = round(time.perf_counter() - begin, 1)
        result['poses'][case['start']] = pose
        result['median_seconds'] = median(result['seconds'].values())
        save(args.out, result)
        print(f"{number}/{len(cases)} {case['start']} {result['seconds'][case['start']]} s", flush=True)


if __name__ == '__main__':
    main()
