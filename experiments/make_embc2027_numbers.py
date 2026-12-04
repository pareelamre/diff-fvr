"""Write EMBC 2027 LaTeX macros and evidence manifests from completed runs.

  python -m experiments.make_embc2027_numbers --ljubljana ROOT [ROOT ...]   # extracted lj-results-* dirs
  python -m experiments.make_embc2027_numbers --ablation deepfluoro.json femur.json [more parts]

Every number comes from result or evidence files; nothing is typed by hand.

Ljubljana (adjudication adj-MFfvM07eUSnFSq-H): the freeze must match the pinned
pre-registered digest, every run manifest must carry that digest, each worker's recorded
cohort role must match the freeze, every counted subject-arm must hold exactly the four
planned trials, and full/hybrid timing pairs must share a GPU model. Incomplete cohorts are
refused unless --allow-partial, which labels the text INTERIM.

Ablation: merged parts must share schema, dataset, subject, seed, upstream commit and
device; the seed and upstream commit must equal the native500 qualification; and cells that
overlap the native500 FP32 gate must reproduce its per-probe cosines within PARITY_TOL.
"""
import argparse
import hashlib
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / 'paper' / 'embc2027'
FREEZE = ROOT / 'docs/plans/2026-12-02-ljubljana-repaired-cohort-freeze.json'
PREREGISTERED_FREEZE_SHA256 = '177083e9528ca3f0e611b5067db0523c652b4cc267a13a44796e1d6bdb86a601'
# Git checkouts may use LF; this pins the identical text without changing the historical manifest digest.
FREEZE_LF_SHA256 = 'b67f8b9741bfed82df628c0433f2cc8f25dd5bfe2071b1b219945a1b13b42c89'
ROLES = {'cohort_evaluation', 'adapter_development'}
PLANNED_TRIALS = {('bounded', 1), ('bounded', 2), ('wide', 1), ('wide', 2)}
ARMS = {'full': 'DiffDRR-C64-FP32', 'hybrid': 'PoU-FVR+DiffDRR-K4-FP32', 'raw': 'Random-DiffDRR-K4-FP32'}
PARITY_TOL = 0.02
MERGE_KEYS = ('schema', 'dataset', 'subject', 'seed', 'upstream_commit', 'device')


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_lf(path, text):
    # LF on every platform so exported hashes match the paper repository's eol=lf blobs.
    Path(path).write_text(text, encoding='utf-8', newline='\n')


def load_freeze():
    if sha256(FREEZE) not in (PREREGISTERED_FREEZE_SHA256, FREEZE_LF_SHA256):
        raise ValueError('Freeze file differs from the pre-registered digest')
    freeze = json.loads(FREEZE.read_text(encoding='utf-8'))
    unknown = set(freeze['roles'].values()) - ROLES
    if unknown:
        raise ValueError(f'Unknown cohort roles in freeze: {sorted(unknown)}')
    return freeze


def bone_registrations():
    """Registrations behind the femur and extra-DeepFluoro rows, counted from evidence."""
    evidence = ROOT / 'docs/evidence'
    transfer = json.loads((evidence / '2026-12-02-transfer.json').read_text(encoding='utf-8'))
    dfviews = json.loads((evidence / '2026-12-02-dfviews.json').read_text(encoding='utf-8'))
    femur = sum(len(m['rows']) for c in transfer['femur'] for m in c['methods'].values())
    pelvis = sum(len(m['rows']) for c in dfviews['deepfluoro_extra_views']['cases'] for m in c['methods'].values())
    return femur + pelvis


def load_ljubljana(roots):
    freeze = load_freeze()
    cases, files, incomplete = {}, {}, []
    for root in roots:
        manifest = json.loads((root / 'manifest.json').read_text(encoding='utf-8'))
        if manifest.get('schema') != freeze['schema'] or manifest.get('freeze_sha256') != PREREGISTERED_FREEZE_SHA256:
            raise ValueError(f'{root} was not run under the pre-registered {freeze["schema"]} freeze')
        for subject_dir in sorted(p for p in root.glob('subject*') if p.is_dir()):
            subject = subject_dir.name
            if subject not in freeze['subjects']:
                raise ValueError(f'{subject} is not in the frozen roster')
            for arm, method in ARMS.items():
                result = subject_dir / method / 'result.json'
                resources = subject_dir / f'{method}.resources.json'
                if not result.is_file() or not resources.is_file():
                    continue
                res = json.loads(resources.read_text(encoding='utf-8'))
                if res['status'] != 'ok' or res['returncode'] != 0:
                    continue
                full = json.loads(result.read_text(encoding='utf-8'))
                if full.get('cohort_role') != freeze['roles'][subject]:
                    raise ValueError(f'{subject}/{method} recorded role {full.get("cohort_role")!r}, '
                                     f'freeze says {freeze["roles"][subject]!r}')
                record = full['methods'][method]
                trials = [(r['tier'], r['init_idx']) for r in record['rows']]
                if len(trials) != len(PLANNED_TRIALS) or set(trials) != PLANNED_TRIALS:
                    incomplete.append((subject, arm))
                    continue
                if subject in cases.get(arm, {}):
                    raise ValueError(f'Duplicate result for {subject}/{method}')
                record['worker_wall_s'] = res['worker_wall_s']
                record['gpu'] = res.get('gpu_identity', {}).get('name')
                cases.setdefault(arm, {})[subject] = record
                files[f'{subject}/{method}/result.json'] = sha256(result)
                files[f'{subject}/{method}.resources.json'] = sha256(resources)
    missing = [(s, a) for s in freeze['subjects'] for a in ARMS if s not in cases.get(a, {})]
    return freeze, cases, files, missing, incomplete


def tally(cases, arm, subjects):
    rows = [r for s in subjects for r in cases[arm][s]['rows']]
    ok = [r for r in rows if r['status'] == 'ok' and r['final_mtre_mm'] is not None]
    return dict(total=len(rows), below=sum(r['final_mtre_mm'] < 2 for r in ok),
                bounded=sum(r['final_mtre_mm'] < 2 for r in ok if r['tier'] == 'bounded'),
                wide=sum(r['final_mtre_mm'] < 2 for r in ok if r['tier'] == 'wide'),
                bounded_total=sum(r['tier'] == 'bounded' for r in rows),
                wide_total=sum(r['tier'] == 'wide' for r in rows),
                median=statistics.median(r['final_mtre_mm'] for r in ok) if ok else None)


def ratios(cases, subjects, key):
    out = []
    for s in subjects:
        full, hybrid = cases['full'][s], cases['hybrid'][s]
        if not full.get('gpu') or full['gpu'] != hybrid.get('gpu'):
            raise ValueError(f'{s}: full and hybrid timings come from different or unrecorded GPUs')
        out.append(full[key] / hybrid[key])
    return out


def write_ljubljana(roots, allow_partial):
    freeze, cases, files, missing, incomplete = load_ljubljana(roots)
    if missing and not allow_partial:
        raise SystemExit(f'Incomplete cohort, missing {len(missing)} subject/arm results: {missing[:6]}...')
    done = [s for s in freeze['subjects'] if all(s in cases.get(a, {}) for a in ARMS)]
    evals = [s for s in done if freeze['roles'][s] == 'cohort_evaluation']
    dev = [s for s in done if freeze['roles'][s] == 'adapter_development']
    if set(evals) | set(dev) != set(done):
        raise ValueError('Every completed subject must be evaluation or development')
    t = {a: tally(cases, a, evals) for a in ARMS}
    d = {a: tally(cases, a, dev) for a in ARMS} if dev else None
    search = ratios(cases, evals, 'median_registration_s')
    wall = ratios(cases, evals, 'worker_wall_s')
    tag = '' if not missing else 'INTERIM (partial cohort): '
    n = len(evals)

    def rng(v):
        return f'{min(v):.1f}--{max(v):.1f}' if v else 'n/a'

    def med(x):
        return f'{x:.2f}' if x is not None else 'n/a'

    def frac(a, k):
        return f'{t[a][k]}/{t[a][k + "_total"]}'
    dev_text = (f' Development subject01 scored {d["full"]["below"]}/{d["full"]["total"]}, '
                f'{d["hybrid"]["below"]}/{d["hybrid"]["total"]} and {d["raw"]["below"]}/{d["raw"]["total"]}.') if d else ''
    vessel_rows = sum(len(cases[a][s]['rows']) for a in ARMS for s in done)
    macros = {
        'AllRegs': str(bone_registrations() + vessel_rows),
        'LjAbstract': f'{tag}on cerebral DSA ({n} subjects) the hybrid reached {t["hybrid"]["below"]}/{t["hybrid"]["total"]} '
                      f'versus {t["full"]["below"]}/{t["full"]["total"]} with {rng(wall)}$\\times$ lower worker time.',
        'LjWallRange': rng(wall),
        'LjData': ('The ten Ljubljana subjects add a vessel modality. They were rendered with a repaired adapter '
                   '(upstream detector conventions, actual resized pixel spacing, no reference-informed calibration) '
                   'whose roster and settings were frozen before execution; subject01 served adapter development, and '
                   'subjects 02--10 had earlier been processed only by an exploratory adapter that we do not report.'),
        'LjRenderer': 'Spatial rendering uses calibrated NanoDRR 0.1.7 for bone and DiffDRR 0.6.1 (trilinear, 500 samples) for vessels.',
        'LjResults': (f'{tag}On the {n} vessel evaluation subjects, full search reached {t["full"]["below"]}/{t["full"]["total"]} '
                      f'({frac("full", "bounded")} bounded, {frac("full", "wide")} wide), '
                      f'hybrid {t["hybrid"]["below"]}/{t["hybrid"]["total"]} ({frac("hybrid", "bounded")}, {frac("hybrid", "wide")}) '
                      f'and raw random {t["raw"]["below"]}/{t["raw"]["total"]}, with median final mTRE '
                      f'{med(t["full"]["median"])} and {med(t["hybrid"]["median"])}\\,mm; warm search was '
                      f'{rng(search)}$\\times$ and complete worker time {rng(wall)}$\\times$ lower for the hybrid.{dev_text}'),
        'LjTableRow': (f'Ljubljana DSA ({n}) & {frac("full", "bounded")}\\,/\\,{frac("full", "wide")} & '
                       f'{frac("hybrid", "bounded")}\\,/\\,{frac("hybrid", "wide")} & '
                       f'{frac("raw", "bounded")}\\,/\\,{frac("raw", "wide")} & {rng(wall)}$\\times$\\\\'),
        'LjFigCaption': f'{tag}Vessel panel: repaired adapter, DiffDRR comparator, subjects 01--10 (01 development).',
        'LjDiscussion': 'to cerebral vessels',
    }
    lines = [f'% Generated by experiments/make_embc2027_numbers.py from {len(files)} result files; do not edit by hand.']
    lines += [f'\\newcommand{{\\{k}}}{{{v}}}' for k, v in macros.items()]
    write_lf(PAPER / 'ljubljana_numbers.tex', '\n'.join(lines) + '\n')
    gpus = sorted({c['gpu'] for a in cases.values() for c in a.values() if c.get('gpu')})
    evidence = dict(schema='DFVR-LJ-REPAIRED-COHORT-1-EVIDENCE', freeze_sha256=PREREGISTERED_FREEZE_SHA256,
                    complete=not missing, missing=missing, structurally_incomplete=incomplete, gpus=gpus,
                    evaluation_subjects=evals, development_subjects=dev, tallies_evaluation=t, tallies_development=d,
                    search_ratio_range=[min(search), max(search)] if search else None,
                    worker_wall_ratio_range=[min(wall), max(wall)] if wall else None, file_sha256=files)
    out = ROOT / 'docs/evidence/2026-12-02-ljubljana-repaired.json'
    write_lf(out, json.dumps(evidence, indent=2) + '\n')
    print('WROTE', PAPER / 'ljubljana_numbers.tex', 'and', out, '| missing:', len(missing))


def merge_ablation(paths):
    data = {}
    for p in paths:  # a dataset may be split over several runs (e.g. a memory-heavy cell run alone)
        part = json.loads(Path(p).read_text(encoding='utf-8'))
        merged = data.setdefault(part['dataset'], dict(part, configs=[], controls=[], parts=[]))
        if any(part.get(k) != merged.get(k) for k in MERGE_KEYS):
            raise ValueError(f'{p} differs from earlier parts in one of {MERGE_KEYS}')
        cells = {(c['blocks'], c['block_res']) for c in merged['configs']}
        if any((c['blocks'], c['block_res']) in cells for c in part['configs']):
            raise ValueError(f'Duplicate ablation cell in {p}')
        names = {c['name'] for c in merged['controls']}
        if any(c['name'] in names for c in part['controls']):
            raise ValueError(f'Duplicate control in {p}')
        merged['configs'] += part['configs']
        merged['controls'] += part['controls']
        merged['parts'].append(str(p))
    return data


def check_native_parity(data):
    """Seed, upstream commit and overlapping FP32 cells must reproduce the native500 gate."""
    native = json.loads((ROOT / 'docs/evidence/2026-12-02-native500.json').read_text(encoding='utf-8'))
    parity = {}
    for ds in native['datasets']:
        name = ds['dataset']
        if name not in data:
            continue
        run = data[name]
        if run['seed'] != ds['manifest']['seed'] or run['upstream_commit'] != ds['manifest']['upstream']['commit']:
            raise ValueError(f'{name}: ablation seed or XVR commit differs from the native500 qualification')
        gate = {c['blocks']: c['rows'] for c in ds['qualification']['configurations']
                if c['precision'] == 'float32'}
        worst = {}
        for cell in run['configs']:
            if cell['block_res'] != 64 or cell['blocks'] not in gate:
                continue
            reference = {(r['pose_index'], r['contrast']): r for r in gate[cell['blocks']]}
            diffs = []
            for r in cell['rows']:
                g = reference[(r['pose_index'], r['contrast'])]
                diffs += [abs(r['rotation_cosine'] - g['rotation_cosine']),
                          abs(r['translation_cosine'] - g['translation_cosine'])]
            worst[f"{cell['blocks']}^3@64"] = max(diffs)
            if max(diffs) > PARITY_TOL:
                raise ValueError(f'{name} {cell["blocks"]}^3@64 departs from native500 by {max(diffs):.4f}')
        parity[name] = worst
    return parity


def write_ablation(paths):
    data = merge_ablation(paths)
    parity = check_native_parity(data)
    summary = {ds: {f"{c['blocks']}^3@{c['block_res']}": c['summary'] for c in d['configs']} for ds, d in data.items()}
    for ds, d in data.items():
        for c in d['controls']:
            summary[ds][c['name']] = c['summary']
    every = sorted({k for s in summary.values() for k in s})
    shared = [k for k in every if all(k in summary[ds] for ds in summary)]
    out = ROOT / 'docs/evidence/2026-12-02-gradient-ablation.json'
    write_lf(out, json.dumps(dict(schema='DFVR-GRADIENT-ABLATION-1-EVIDENCE',
                                  devices={k: v['device'] for k, v in data.items()},
                                  native500_parity_max_abs_cosine_diff=parity, parity_tolerance=PARITY_TOL,
                                  cells_missing_a_dataset=[k for k in every if k not in shared],
                                  file_sha256={str(p): sha256(p) for d in data.values() for p in d['parts']},
                                  summary=summary), indent=2) + '\n')
    print(json.dumps(summary, indent=1))
    label = {'2^3@64': 'PoU $2^3$@64$^\\dagger$', '2^3@128': 'PoU $2^3$@128', '4^3@32': 'PoU $4^3$@32',
             '4^3@64': 'PoU $4^3$@64$^\\dagger$', '8^3@32': 'PoU $8^3$@32',
             'spatial_trilinear_250_vs_500': 'Spatial, 250 samples'}
    keys = [k for k in ('2^3@64', '2^3@128', '4^3@32', '4^3@64', '8^3@32', 'spatial_trilinear_250_vs_500') if k in shared]

    def num(v):
        return f'{v:.2f}'.replace('-', '$-$')

    def cell(s):
        mark = '$^{*}$' if s['qualified'] else ''
        ncc = f"{s['median_image_ncc']:.3f}" if s['median_image_ncc'] is not None else '--'
        return (f"{num(s['median_rotation_cosine'])}/{num(s['median_translation_cosine'])}{mark} & "
                f"{round(s['both_positive_fraction'] * s['n'])}/{s['self_fd_pass']} & {ncc}")
    rows = [f"{label[k]} & {cell(summary['deepfluoro'][k])} & {cell(summary['femur'][k])}\\\\" for k in keys]
    table = ['% Generated by experiments/make_embc2027_numbers.py --ablation; do not edit by hand.',
             '\\begin{tabular}{lcccccc}', '\\toprule',
             ' & \\multicolumn{3}{c}{DeepFluoro01} & \\multicolumn{3}{c}{Femur01}\\\\',
             '\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}',
             'Renderer & rot/trans & pos/FD & NCC & rot/trans & pos/FD & NCC\\\\', '\\midrule', *rows,
             '\\bottomrule', '\\end{tabular}']
    write_lf(PAPER / 'ablation_table.tex', '\n'.join(table) + '\n')
    print('WROTE', out, 'and', PAPER / 'ablation_table.tex', '| native500 parity:', parity)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--ljubljana', type=Path, nargs='+')
    p.add_argument('--allow-partial', action='store_true')
    p.add_argument('--ablation', type=Path, nargs='+')
    args = p.parse_args()
    if args.ljubljana:
        write_ljubljana(args.ljubljana, args.allow_partial)
    if args.ablation:
        write_ablation(args.ablation)


if __name__ == '__main__':
    main()
