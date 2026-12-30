"""Write the starts and the archived results of benchmarks/fixed-starts from the archives of exp65, exp67 and exp71.

    python -m experiments.make_fixed_starts

Plan: docs/plans/2026-12-30-shared-test-set.md. Needs no data set and no GPU. The far starts are stored as shifts and the near ones as our
networks' poses, so that no reference pose is copied. ``fixed_starts.py prepare`` compares every start error with the archived one.
"""
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'benchmarks/fixed-starts'
BUDGET = ROOT / 'outputs/refinement-budget-20261205'
VIEWS, RANGE = (ROOT / f'outputs/exp67-20261219/{n}/exp67-results.zip' for n in ('views', 'range'))
REPEAT = BUDGET / 'femur04-repeat/colab'
XVR = [BUDGET / 'nine-patients-2000/kaggle-a/exp65-results.zip', BUDGET / 'nine-patients-2000/colab-b/exp65-results.zip', REPEAT / 'long-results.zip']
CATALOG = ROOT / 'outputs/coverage-20261130/acquisition-v4/catalog.json'
ROSTERS = [ROOT / f'docs/plans/{n}-roster.json' for n in ('2026-12-19-exp67', '2026-12-25-exp71')]
REPEATED = ('femur', 'subject04')  # its archived runs read the X-rays wrongly; exp71 repeated them
SHARED = 'deepfluoro_subject03_010-016'  # not among the paper's 180 starts: a related manuscript uses this pair
DEVELOPMENT = 'subject01'
TIERS = {'far': 30, 'far-45': 45, 'far-60': 60}  # mm; hundredths of a radian for the turns
FOURIER, SPATIAL, WIDE = 'hybrid-SDS-SH80', 'spatial-C64', 'spatial-C64-matched'
LINE_INTEGRALS = ['femur/subject04']
MARKED = {  # ConRef, arXiv:2611.26758v1, Table S2
    'femur/subject02': '04', 'deepfluoro/subject01': '003 084 085 088 096 097', 'deepfluoro/subject02': '016 034', 'deepfluoro/subject03': '009 016',
    'deepfluoro/subject04': '000 002 004 022 029 038', 'deepfluoro/subject05': '054', 'deepfluoro/subject06': '000 019 021 022 023'}
LICENSES = {'DeepFluoro (Grupp et al., 2020)': 'CC BY-NC 4.0', 'Femur (Flepp et al., 2025)': 'CC BY-NC-ND 4.0'}
ABOUT = ('Starting poses for the first X-ray of each pair. "pose": 4x4 camera-to-CT matrix in mm, predicted by a network. "shift": turns about z, y, x (rad) and '
         'shift along x, y, z (mm) of the reference pose, drawn at random. "error_mm": mean landmark distance from the reference pose.')


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def short(T):
    """A pose saved in single precision, in as few digits as keep it unchanged."""
    return None if T is None else [[float(f'{v:.9g}') for v in row] for row in T]


def results(archive, folder):
    """The result files of one study inside an archive."""
    with zipfile.ZipFile(archive) as z:
        for n in z.namelist():
            if n.startswith(f'full/{folder}') and n.endswith('/result.json'):
                yield json.loads(z.read(n))


def rows(archive, folder, arm):
    for r in results(archive, folder):
        if r['arm'] == arm:
            yield from r['rows']


def lines(d):
    """JSON with one line for each entry of the largest part, for readable changes."""
    return ',\n'.join(f'  {json.dumps(k)}: {json.dumps(v)}' for k, v in d.items())


def near():
    """(name of the start, roster entry) of the paper's 180 starts."""
    whole, repeat = (read(p)['cases'] for p in ROSTERS)
    cases = [c for c in whole if (c['dataset'], c['subject']) != REPEATED and c['id'] != SHARED] + repeat
    return {f"near/{c['id']}/{label}": (c, c['starts'][label]) for c in sorted(cases, key=lambda c: c['id']) for label in ('native', 'fourier')}


def moved_name(row):
    part = 'practice' if DEVELOPMENT in row['case_id'] else 'far'
    return f"{part}/{row['case_id']}/{TIERS[row['tier']]}-{row['init_idx']}"


def write_result(file, method, xrays, source, poses, order):
    poses = {n: short(poses[n]) for n in order if n in poses}
    head = dict(method=method, xrays=xrays, gpu='Tesla T4', source=source)
    (OUT / 'results' / file).write_text('{\n' + lines(head) + ',\n  "poses": {\n' + lines(poses) + '\n  }\n}\n', encoding='utf-8', newline='\n')
    return len(poses)


def main():
    import sys
    sys.path.insert(0, str(OUT))
    import fixed_starts

    found = near()
    random = {moved_name(r): r for r in rows(RANGE, 'range/', FOURIER)}
    starts = {n: dict(pose=short(s['initial_pose']), error_mm=s['init_mtre_mm']) for n, (_, s) in found.items()}
    for part in ('far', 'practice'):
        for n in sorted(random):
            if n.startswith(part + '/'):
                starts[n] = dict(shift=random[n]['initial_delta'][0], error_mm=random[n]['init_mtre_mm'])
    catalog = read(CATALOG)
    known = {f['path']: [f['size'], f['sha256']] for f in catalog['files']}
    files = {p: known[p] for p in sorted({f for n in starts for f in fixed_starts.needed(fixed_starts.parse(n))})}
    if any(None in v for v in files.values()):
        raise ValueError('A file has no checksum')
    head = dict(version=1, about=ABOUT, stored_as_line_integrals=LINE_INTEGRALS, marked_xrays=[f'{s}/{v}' for s, views in MARKED.items() for v in views.split()])
    OUT.joinpath('results').mkdir(parents=True, exist_ok=True)
    (OUT / 'starts.json').write_text('{\n' + lines(head) + ',\n  "dataset": {\n' + lines(dict(repo=catalog['repo'], revision=catalog['revision'], licenses=LICENSES))
                                     + ',\n  "files": {\n' + lines(files) + '\n  }},\n  "starts": {\n' + lines(starts) + '\n  }\n}\n', encoding='utf-8', newline='\n')

    def pairs(arm):
        kept = [r for r in rows(VIEWS, 'views/', arm) if '_'.join(REPEATED) not in r['case_id'] and r['case_id'] != SHARED]
        return {f"near/{r['case_id']}/{r['tier']}": r['final_pose'] for r in kept + list(rows(REPEAT / 'views-results.zip', 'views/', arm))}

    def random_starts(arm):
        return {moved_name(r): r['final_pose'] for r in rows(RANGE, 'range/', arm)}

    first = {(c['dataset'], c['subject'], c['views'][0]): c['id'] for c, _ in found.values()}
    alone = {}
    for archive in XVR:
        for r in (r for result in results(archive, '') if result.get('kind') == 'registration' for r in result['rows']):
            pair = first.get((r['dataset'], r['subject'], r['view']))
            if r['method'] == 'xvr-pyramid' and pair and ((r['dataset'], r['subject']) == REPEATED) == (archive.parent == REPEAT):
                alone[f"near/{pair}/{r['initializer']}"] = r['final_pose']
    views, far = 'outputs/exp67-20261219 (views), femur subject04 from outputs/refinement-budget-20261205/femur04-repeat', 'outputs/exp67-20261219 (range)'
    for file, method, xrays, source, poses, n in (
            ('paper_xvr_refinement.json', "XVR's own refinement (paper)", 1, 'outputs/refinement-budget-20261205/nine-patients-2000, femur subject04 from femur04-repeat', alone, 180),
            ('paper_spatial_search.json', 'Spatial search (paper)', 2, views, pairs(SPATIAL), 180),
            ('paper_spatial_search_wide.json', 'Spatial search, wider cloud (paper)', 2, views, pairs(WIDE), 180),
            ('spatial_search_fitted_box.json', 'Spatial search, box fitted to each level', 2, far, random_starts(WIDE), 132),
            ('paper_fourier_first.json', 'Fourier-first search (paper)', 2, f'{views}; {far}', pairs(FOURIER) | random_starts(FOURIER), 312)):
        if write_result(file, method, xrays, source, poses, starts) != n or set(poses) - set(starts):
            raise ValueError(f'{file}: not the {n} starts that were expected')
    print(len(starts), 'starts,', len(files), 'files of the data set')


if __name__ == '__main__':
    main()
