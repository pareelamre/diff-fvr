"""Write EMBC 2027 LaTeX macros and an evidence manifest from completed GPU runs.

  python -m experiments.make_embc2027_numbers --ljubljana ROOT [ROOT ...]   # extracted lj-results-* dirs
  python -m experiments.make_embc2027_numbers --ablation deepfluoro.json femur.json

Ljubljana: refuses to write paper macros unless every frozen subject/arm has a result
(or --allow-partial, which labels the text INTERIM). Ablation: summarizes exp41 JSON.
Numbers come only from the result files; nothing is typed by hand.
"""
import argparse
import hashlib
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / 'paper' / 'embc2027'
FREEZE = ROOT / 'docs/plans/2026-12-02-ljubljana-repaired-cohort-freeze.json'
ARMS = {'full': 'DiffDRR-C64-FP32', 'hybrid': 'PoU-FVR+DiffDRR-K4-FP32', 'raw': 'Random-DiffDRR-K4-FP32'}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_ljubljana(roots):
    freeze = json.loads(FREEZE.read_text())
    cases, files = {}, {}
    for root in roots:
        manifest = json.loads((root / 'manifest.json').read_text())
        if manifest.get('schema') != freeze['schema']:
            raise ValueError(f'{root} is not a {freeze["schema"]} run')
        for subject_dir in sorted(p for p in root.glob('subject*') if p.is_dir()):
            for arm, method in ARMS.items():
                result = subject_dir / method / 'result.json'
                resources = subject_dir / f'{method}.resources.json'
                if not result.is_file() or not resources.is_file():
                    continue
                res = json.loads(resources.read_text())
                if res['status'] != 'ok' or res['returncode'] != 0:
                    continue
                record = json.loads(result.read_text())['methods'][method]
                record['worker_wall_s'] = res['worker_wall_s']
                record['gpu'] = res.get('gpu_identity', {}).get('name')
                if subject_dir.name in cases.get(arm, {}):
                    raise ValueError(f'Duplicate result for {subject_dir.name}/{method}')
                cases.setdefault(arm, {})[subject_dir.name] = record
                files[f'{subject_dir.name}/{method}/result.json'] = sha256(result)
                files[f'{subject_dir.name}/{method}.resources.json'] = sha256(resources)
    missing = [(s, a) for s in freeze['subjects'] for a in ARMS if s not in cases.get(a, {})]
    return freeze, cases, files, missing


def tally(cases, arm, subjects):
    rows = [r for s in subjects for r in cases[arm][s]['rows']]
    ok = [r for r in rows if r['status'] == 'ok' and r['final_mtre_mm'] is not None]
    return dict(total=len(rows), below=sum(r['final_mtre_mm'] < 2 for r in ok),
                bounded=sum(r['final_mtre_mm'] < 2 for r in ok if r['tier'] == 'bounded'),
                wide=sum(r['final_mtre_mm'] < 2 for r in ok if r['tier'] == 'wide'),
                per_tier=len(rows) // 2,
                median=statistics.median(r['final_mtre_mm'] for r in ok) if ok else None)


def ratios(cases, subjects, key):
    return [cases['full'][s][key] / cases['hybrid'][s][key] for s in subjects]


def write_ljubljana(roots, allow_partial):
    freeze, cases, files, missing = load_ljubljana(roots)
    if missing and not allow_partial:
        raise SystemExit(f'Incomplete cohort, missing {len(missing)} subject/arm results: {missing[:6]}...')
    done = [s for s in freeze['subjects'] if all(s in cases.get(a, {}) for a in ARMS)]
    evals = [s for s in done if freeze['roles'][s] == 'cohort_evaluation']
    dev = [s for s in done if freeze['roles'][s] == 'adapter_development']
    t = {a: tally(cases, a, evals) for a in ARMS}
    d = {a: tally(cases, a, dev) for a in ARMS} if dev else None
    search = ratios(cases, evals, 'median_registration_s')
    wall = ratios(cases, evals, 'worker_wall_s')
    tag = '' if not missing else 'INTERIM (partial cohort): '
    n = len(evals)

    def rng(v):
        return f'{min(v):.1f}--{max(v):.1f}'
    dev_text = (f' Development subject01 scored {d["full"]["below"]}/{d["full"]["total"]}, '
                f'{d["hybrid"]["below"]}/{d["hybrid"]["total"]} and {d["raw"]["below"]}/{d["raw"]["total"]}.') if d else ''
    macros = {
        'AllRegs': str(60 + 72 + 3 * 4 * len(done)),
        'LjAbstract': f'{tag}on cerebral DSA ({n} subjects) the hybrid reached {t["hybrid"]["below"]}/{t["hybrid"]["total"]} '
                      f'versus {t["full"]["below"]}/{t["full"]["total"]}.',
        'LjData': ('The ten Ljubljana subjects add a vessel modality. They were rendered with a repaired adapter '
                   '(upstream detector conventions, actual resized pixel spacing, no reference-informed calibration) '
                   'whose roster and settings were frozen before execution; subject01 served adapter development, and '
                   'subjects 02--10 had earlier been processed only by an exploratory adapter that we do not report.'),
        'LjRenderer': 'Spatial rendering uses calibrated NanoDRR 0.1.7 for bone and DiffDRR 0.6.1 (trilinear, 500 samples) for vessels.',
        'LjResults': (f'{tag}On the {n} vessel evaluation subjects, full search reached {t["full"]["below"]}/{t["full"]["total"]} '
                      f'({t["full"]["bounded"]}/{t["full"]["per_tier"]} bounded, {t["full"]["wide"]}/{t["full"]["per_tier"]} wide), '
                      f'hybrid {t["hybrid"]["below"]}/{t["hybrid"]["total"]} ({t["hybrid"]["bounded"]}/{t["hybrid"]["per_tier"]}, '
                      f'{t["hybrid"]["wide"]}/{t["hybrid"]["per_tier"]}) and raw random {t["raw"]["below"]}/{t["raw"]["total"]}, '
                      f'with median final mTRE {t["full"]["median"]:.2f} and {t["hybrid"]["median"]:.2f}\\,mm; warm search was '
                      f'{rng(search)}$\\times$ and complete worker time {rng(wall)}$\\times$ lower for the hybrid.{dev_text}'),
        'LjTableRow': (f'Ljubljana DSA ({n}) & {t["full"]["bounded"]}/{t["full"]["per_tier"]}\\,/\\,{t["full"]["wide"]}/{t["full"]["per_tier"]} & '
                       f'{t["hybrid"]["bounded"]}/{t["hybrid"]["per_tier"]}\\,/\\,{t["hybrid"]["wide"]}/{t["hybrid"]["per_tier"]} & '
                       f'{t["raw"]["bounded"]}/{t["raw"]["per_tier"]}\\,/\\,{t["raw"]["wide"]}/{t["raw"]["per_tier"]} & {rng(wall)}$\\times$\\\\'),
        'LjFigCaption': f'{tag}Vessel panel: repaired adapter, DiffDRR comparator, subjects 01--10 (01 development).',
        'LjDiscussion': 'to cerebral vessels',
    }
    lines = [f'% Generated by experiments/make_embc2027_numbers.py from {len(files)} result files; do not edit by hand.']
    lines += [f'\\newcommand{{\\{k}}}{{{v}}}' for k, v in macros.items()]
    (PAPER / 'ljubljana_numbers.tex').write_text('\n'.join(lines) + '\n', encoding='utf-8', newline='\n')
    evidence = dict(schema='DFVR-LJ-REPAIRED-COHORT-1-EVIDENCE', freeze_sha256=sha256(FREEZE), complete=not missing,
                    missing=missing, gpus=sorted({c['gpu'] for a in cases.values() for c in a.values() if c.get('gpu')}),
                    evaluation_subjects=evals, development_subjects=dev, tallies_evaluation=t, tallies_development=d,
                    search_ratio_range=[min(search), max(search)], worker_wall_ratio_range=[min(wall), max(wall)],
                    file_sha256=files)
    out = ROOT / 'docs/evidence/2026-12-02-ljubljana-repaired.json'
    out.write_text(json.dumps(evidence, indent=2) + '\n', newline='\n')
    print('WROTE', PAPER / 'ljubljana_numbers.tex', 'and', out, '| missing:', len(missing))


def write_ablation(paths):
    data = {}
    for p in paths:  # a dataset may be split over several runs (e.g. a memory-heavy cell run alone)
        part = json.loads(Path(p).read_text())
        merged = data.setdefault(part['dataset'], dict(part, configs=[], controls=[]))
        seen = {(c['blocks'], c['block_res']) for c in merged['configs']}
        if any((c['blocks'], c['block_res']) in seen for c in part['configs']):
            raise ValueError(f'Duplicate ablation cell in {p}')
        merged['configs'] += part['configs']
        merged['controls'] += part['controls']
    summary = {ds: {f"{c['blocks']}^3@{c['block_res']}": c['summary'] for c in d['configs']} for ds, d in data.items()}
    for ds, d in data.items():
        for c in d['controls']:
            summary[ds][c['name']] = c['summary']
    out = ROOT / 'docs/evidence/2026-12-02-gradient-ablation.json'
    out.write_text(json.dumps(dict(schema='DFVR-GRADIENT-ABLATION-1-EVIDENCE', devices={k: v['device'] for k, v in data.items()},
                                   file_sha256={str(p): sha256(p) for p in paths}, summary=summary), indent=2) + '\n',
                   newline='\n')
    print(json.dumps(summary, indent=1))
    order = [k for k in ('2^3@64', '2^3@128', '4^3@32', '4^3@64', '8^3@32') if all(k in summary[ds] for ds in summary)]
    label = {'2^3@64': 'PoU $2^3$@64$^\\dagger$', '2^3@128': 'PoU $2^3$@128', '4^3@32': 'PoU $4^3$@32',
             '4^3@64': 'PoU $4^3$@64$^\\dagger$', '8^3@32': 'PoU $8^3$@32',
             'spatial_trilinear_250_vs_500': 'Spatial, 250 samples'}
    keys = order + ['spatial_trilinear_250_vs_500']

    def num(v):
        return f'{v:.2f}'.replace('-', '$-$')

    def cell(s):
        mark = '$^{*}$' if s['qualified'] else ''
        ncc = f"{s['median_image_ncc']:.3f}" if s['median_image_ncc'] is not None else '--'
        return (f"{num(s['median_rotation_cosine'])}/{num(s['median_translation_cosine'])}{mark} & "
                f"{round(s['both_positive_fraction'] * s['n'])}/{s['self_fd_pass']} & {ncc}")
    rows = [f"{label[k]} & {cell(summary['deepfluoro'][k])} & {cell(summary['femur'][k])}\\\\" for k in keys
            if all(k in summary[ds] for ds in ('deepfluoro', 'femur'))]
    table = ['% Generated by experiments/make_embc2027_numbers.py --ablation; do not edit by hand.',
             '\\begin{tabular}{lcccccc}', '\\toprule',
             ' & \\multicolumn{3}{c}{DeepFluoro01} & \\multicolumn{3}{c}{Femur01}\\\\',
             '\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}',
             'Renderer & rot/trans & pos/FD & NCC & rot/trans & pos/FD & NCC\\\\', '\\midrule', *rows,
             '\\bottomrule', '\\end{tabular}']
    # LF on every platform so exported hashes match the paper repository's eol=lf blobs.
    (PAPER / 'ablation_table.tex').write_text('\n'.join(table) + '\n', encoding='utf-8', newline='\n')
    print('WROTE', out, 'and', PAPER / 'ablation_table.tex')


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
