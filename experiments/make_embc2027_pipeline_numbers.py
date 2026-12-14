"""Write the EMBC 2027 macros, Fig. 2 and evidence for the revised pipeline results.

  python -m experiments.make_embc2027_pipeline_numbers --exp54 exp54-results.zip \
      --vessels prior-codex-results-20261209.json \
      --exp64 outputs/refinement-budget-20261205/nine-patients/final/summary.json

Every number comes from those three files and the pelvis case list (--dfviews); the basename and SHA-256 of all
four go into the evidence JSON.

Multi-start search (biplanar, reference-centred starts, success = final mTRE < 2 mm):
  * bone: exp54's paired spatial-C64 and hybrid-SDS-SH80 arms on the EMBC cohorts (the six intermediate-baseline
    DeepFluoro pairs of docs/evidence/2026-12-02-dfviews.json and femur subjects 01-05). Time ratio per case =
    (spatial setup + C64 search) / (spatial + Fourier + spectral setup + hybrid search); one GPU per cohort.
  * vessels: the direct complete-pipeline run of the same two arms, subjects 02-10 (subject01 was adapter
    development), four starts each, one device.
Learned initialization: exp64's nine-patient summary (native- vs Fourier-trained XVR, both refined natively).
"""
import argparse
import hashlib
import json
import math
import re
import statistics
import zipfile
from pathlib import Path, PureWindowsPath

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / 'paper' / 'embc2027'
EVIDENCE = ROOT / 'docs/evidence/2026-12-11-pipeline-numbers.json'
DFVIEWS = ROOT / 'docs/evidence/2026-12-02-dfviews.json'
SCHEMA54 = 'DFVR-EXP54-SUCCESS-LEVERS-1'
BASE, HYBRID = 'spatial-C64', 'hybrid-SDS-SH80'
TRIALS = {('bounded', 1), ('bounded', 2), ('wide', 1), ('wide', 2)}
FEMUR_SUBJECTS = [f'subject{i:02d}' for i in range(1, 6)]
VESSEL_SUBJECTS = [f'subject{i:02d}' for i in range(2, 11)]
SUCCESS_MM = 2.0


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_lf(path, text):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(text, encoding='utf-8', newline='\n')


def no_constant(token):
    raise ValueError(f'non-finite JSON constant {token}')


def read_json(data):
    return json.loads(data, parse_constant=no_constant)


def count(value, name, n=None):
    if type(value) is not int or value < 0 or (n is not None and value > n):
        raise ValueError(f'{name} must be an integer count{"" if n is None else f" within 0..{n}"}, got {value!r}')
    return value


def ratio(d, name):
    lo, mid, hi = (finite(d[k], f'{name} {k}', True) for k in ('min', 'median', 'max'))
    if not lo <= mid <= hi:
        raise ValueError(f'{name} median {mid} lies outside {lo}..{hi}')
    return dict(median=mid, min=lo, max=hi)


def finite(value, name, positive=False):
    if not isinstance(value, (int, float)) or not math.isfinite(value) or (positive and value <= 0):
        raise ValueError(f'{name} must be a finite{" positive" if positive else ""} number, got {value!r}')
    return float(value)


def spread(values):
    return dict(median=statistics.median(values), min=min(values), max=max(values), values=values)


def load_exp54(path, pelvis_ids, femur_subjects):
    cases = {}
    with zipfile.ZipFile(path) as z:
        for name in z.namelist():
            if not name.endswith('/result.json'):
                continue
            r = read_json(z.read(name))
            case = r['case']
            keep = (case['id'] in pelvis_ids if case['dataset'] == 'deepfluoro'
                    else case['subject'] in femur_subjects if case['dataset'] == 'femur' else None)
            if keep is None:
                raise ValueError(f'{name}: unexpected dataset {case["dataset"]!r}')
            if not keep:
                continue
            if r.get('schema') != SCHEMA54 or r.get('status') != 'complete':
                raise ValueError(f'{case["id"]}: not a complete {SCHEMA54} result')
            if case['id'] in cases:
                raise ValueError(f'{case["id"]}: duplicate case')
            cases[case['id']] = r
    femur = sorted(r['case']['subject'] for r in cases.values() if r['case']['dataset'] == 'femur')
    missing = sorted(set(pelvis_ids) - set(cases)) + sorted(set(femur_subjects) - set(femur))
    if missing or len(femur) != len(set(femur)):
        raise ValueError(f'exp54 cohort incomplete or duplicated, missing {missing}, femur {femur}')
    return cases


def case_summary(r):
    rows = {BASE: {}, HYBRID: {}}
    for row in r['rows']:
        if row['method'] in rows:
            key = (row['tier'], row['init_idx'])
            if key in rows[row['method']]:
                raise ValueError(f'{r["case"]["id"]}: duplicate {row["method"]} start {key}')
            rows[row['method']][key] = row
    for arm, got in rows.items():
        if set(got) != TRIALS:
            raise ValueError(f'{r["case"]["id"]}: {arm} trials {sorted(got)} differ from the planned four')
    mtre = {arm: {k: finite(v['final_mtre_mm'], 'final_mtre_mm') for k, v in got.items()} for arm, got in rows.items()}
    search = {arm: sum(finite(v['reg_time_s'], 'reg_time_s', True) for v in got.values()) for arm, got in rows.items()}
    spatial, fourier, spectral = (finite(r[k], k, True) for k in ('spatial_setup_s', 'fourier_setup_s', 'sds_setup_s'))
    return dict(id=r['case']['id'], dataset=r['case']['dataset'], gpu=r['gpu']['name'], mtre=mtre,
                search_ratio=search[BASE] / search[HYBRID],
                setup_ratio=(spatial + search[BASE]) / (spatial + fourier + spectral + search[HYBRID]))


def bone_cohorts(cases):
    out = {}
    for dataset in ('deepfluoro', 'femur'):
        summaries = [case_summary(r) for _, r in sorted(cases.items()) if r['case']['dataset'] == dataset]
        gpus = {s['gpu'] for s in summaries}
        if len(gpus) != 1:
            raise ValueError(f'{dataset}: timings come from more than one GPU {sorted(gpus)}')
        ok = {arm: [s['mtre'][arm][k] < SUCCESS_MM for s in summaries for k in sorted(TRIALS)] for arm in (BASE, HYBRID)}
        out[dataset] = dict(
            cases=[s['id'] for s in summaries], gpu=gpus.pop(), n=len(ok[BASE]),
            success={arm: sum(v) for arm, v in ok.items()},
            wide={arm: sum(s['mtre'][arm][k] < SUCCESS_MM for s in summaries for k in TRIALS if k[0] == 'wide')
                  for arm in (BASE, HYBRID)},
            gained=sum(h and not b for b, h in zip(ok[BASE], ok[HYBRID])),
            lost=sum(b and not h for b, h in zip(ok[BASE], ok[HYBRID])),
            median_mtre={arm: statistics.median(v for s in summaries for v in s['mtre'][arm].values())
                         for arm in (BASE, HYBRID)},
            search_ratio=spread([s['search_ratio'] for s in summaries]),
            setup_ratio=spread([s['setup_ratio'] for s in summaries]))
    return out


def load_vessels(path, subjects):
    record = read_json(Path(path).read_text(encoding='utf-8'))['vessel']
    pairs = {}
    for p in record['pairs']:
        if p['subject'] in pairs:
            raise ValueError(f'{p["subject"]}: duplicate vessel subject')
        pairs[p['subject']] = p
    missing = sorted(set(subjects) - set(pairs))
    if missing:
        raise ValueError(f'vessel cohort missing {missing}')
    chosen = [pairs[s] for s in subjects]
    for p in chosen:
        if count(p['n'], f'{p["subject"]} n') != 4:
            raise ValueError(f'{p["subject"]}: expected four starts, got {p["n"]}')
        if p['timing_eligible'] is not True:
            raise ValueError(f'{p["subject"]}: timing not eligible')
        for arm in (BASE, HYBRID):
            count(p['success'][arm], f'{p["subject"]} {arm} success', p['n'])
            if count(p['failed'][arm], f'{p["subject"]} {arm} failed', p['n']):
                raise ValueError(f'{p["subject"]}: {p["failed"][arm]} {arm} starts did not complete')
    archives = record.get('archives', {})
    for key, digest in archives.items():
        if PureWindowsPath(key).anchor or '..' in PureWindowsPath(key).parts or not (
                isinstance(digest, str) and re.fullmatch('[0-9a-f]{64}', digest)):
            raise ValueError(f'vessel archive entry {key!r} is not a relative path with a SHA-256 digest')
    devices = {p['device'] for p in chosen}
    if len(devices) != 1:
        raise ValueError(f'vessel timings come from more than one device {sorted(devices)}')
    return dict(subjects=subjects, device=devices.pop(), n=sum(p['n'] for p in chosen),
                success={arm: sum(p['success'][arm] for p in chosen) for arm in (BASE, HYBRID)},
                pipeline_ratio=spread([finite(p['pipeline_speedup'], 'pipeline_speedup', True) for p in chosen]),
                archives=archives)


def load_exp64(path):
    s = read_json(Path(path).read_text(encoding='utf-8'))
    for key in ('deepfluoro', 'femur', 'pooled', 'decision', 'per_patient'):
        if key not in s:
            raise ValueError(f'exp64 summary lacks {key!r}')
    ids = [(p['dataset'], p['subject']) for p in s['per_patient']]
    if len(ids) != len(set(ids)):
        raise ValueError('exp64 per-patient rows repeat a patient')

    def block(name):
        b = s[name]
        p, r = b['pipeline'], b['refinement']
        n, rn = count(p['n'], f'{name} pipeline n'), count(r['n'], f'{name} refinement n')
        lo, hi = (finite(v, f'{name} bootstrap_95') for v in p['bootstrap_95'])
        if not -1 <= lo <= hi <= 1:  # Fourier minus native success rate
            raise ValueError(f'{name} bootstrap_95 [{lo}, {hi}] is not an ordered rate difference')
        return dict(patients=count(b['patients'], f'{name} patients'), n=n,
                    native=count(p['success_a'], f'{name} success_a', n), fourier=count(p['success_b'], f'{name} success_b', n),
                    interval=[lo, hi], pipeline_ratio=ratio(p['time_ratio'], f'{name} time_ratio'),
                    training_ratio=ratio(b['training_ratio'], f'{name} training_ratio'),
                    refinement=dict(n=rn, pyramid=count(r['success_a'], f'{name} refinement success_a', rn),
                                    fourier_search=count(r['success_b'], f'{name} refinement success_b', rn)))
    blocks = {k: block(k) for k in ('deepfluoro', 'femur', 'pooled')}
    if len(ids) != blocks['pooled']['patients']:
        raise ValueError('exp64 per-patient rows and pooled patients differ')
    parts = [(blocks[k], blocks[k]['refinement']) for k in ('deepfluoro', 'femur', 'pooled')]
    for i, fields in ((0, ('patients', 'n', 'native', 'fourier')), (1, ('n', 'pyramid', 'fourier_search'))):
        for field in fields:
            if parts[0][i][field] + parts[1][i][field] != parts[2][i][field]:
                raise ValueError(f'exp64 pooled {field} differs from deepfluoro + femur')
    decision = {k: s['decision'][k] for k in ('matched_success', 'femur_refinement_gain')}
    if any(type(v) is not bool for v in decision.values()):
        raise ValueError(f'exp64 decision flags must be true or false, got {decision}')
    return dict(**blocks, **decision)


def macros(bone, vessels, xvr):
    def frac(c, arm):
        return f'{c["success"][arm]}/{c["n"]}'

    def rng(d, digits=1):
        return f'{d["min"]:.{digits}f}--{d["max"]:.{digits}f}'
    m = {}
    for name, c in (('Pelvis', bone['deepfluoro']), ('Femur', bone['femur'])):
        m.update({f'{name}C': frac(c, BASE), f'{name}H': frac(c, HYBRID),
                  f'{name}Speed': f'{c["setup_ratio"]["median"]:.1f}', f'{name}SpeedRange': rng(c['setup_ratio']),
                  f'{name}Search': f'{c["search_ratio"]["median"]:.1f}', f'{name}SearchRange': rng(c['search_ratio']),
                  f'{name}MedC': f'{c["median_mtre"][BASE]:.2f}', f'{name}MedH': f'{c["median_mtre"][HYBRID]:.2f}',
                  f'{name}WideC': f'{c["wide"][BASE]}/{c["n"] // 2}', f'{name}WideH': f'{c["wide"][HYBRID]}/{c["n"] // 2}',
                  f'{name}Gained': str(c['gained']), f'{name}Lost': str(c['lost'])})
    gpus = {bone['deepfluoro']['gpu'], bone['femur']['gpu']}
    if len(gpus) != 1:
        raise ValueError(f'bone cohorts ran on different GPUs {sorted(gpus)}')
    m.update(BoneGPU=gpus.pop(), VesselGPU=vessels['device'], VesselC=frac(vessels, BASE), VesselH=frac(vessels, HYBRID),
             VesselSpeed=f'{vessels["pipeline_ratio"]["median"]:.1f}', VesselSpeedRange=rng(vessels['pipeline_ratio']),
             VesselSubjects=str(len(vessels['subjects'])))
    p = xvr['pooled']
    rows = []
    for label, b in (('DeepFluoro pelvis', xvr['deepfluoro']), ('Femur', xvr['femur']), ('Pooled', p)):
        rows.append(f'{label} & {b["patients"]}/{b["n"]} & {b["native"]}/{b["n"]} & {b["fourier"]}/{b["n"]} & '
                    f'{b["training_ratio"]["median"]:.2f} & {b["pipeline_ratio"]["median"]:.2f}\\\\')
    m.update(XvrPatients=str(p['patients']), XvrViews=str(p['n']),
             XvrPooled=f'{p["native"]}/{p["n"]} versus {p["fourier"]}/{p["n"]}',
             XvrInterval=f'{100 * p["interval"][0]:+.1f} to {100 * p["interval"][1]:+.1f}',
             XvrTrainSpeed=f'{p["training_ratio"]["median"]:.2f}', XvrTrainRange=rng(p['training_ratio'], 2),
             XvrPipeSpeed=f'{p["pipeline_ratio"]["median"]:.2f}', XvrPipeRange=rng(p['pipeline_ratio'], 2),
             XvrFemurRefine=f'{xvr["femur"]["refinement"]["pyramid"]}/{xvr["femur"]["refinement"]["n"]} to '
                            f'{xvr["femur"]["refinement"]["fourier_search"]}/{xvr["femur"]["refinement"]["n"]}',
             XvrTableRows='\n'.join(rows))
    return m


def make_figure(bone, vessels, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    blue, orange, ink = '#2a78d6', '#eb6834', '#52514e'
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 7, 'pdf.fonttype': 42,
                         'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': 0.6})
    fig, ax = plt.subplots(figsize=(3.45, 1.9))
    cohorts = (('Pelvis', bone['deepfluoro'], bone['deepfluoro']['setup_ratio'], 'o'),
               ('Femur', bone['femur'], bone['femur']['setup_ratio'], 's'),
               ('Vessels', vessels, vessels['pipeline_ratio'], '^'))
    for label, c, ratio, marker in cohorts:
        y0, y1 = (100 * c['success'][arm] / c['n'] for arm in (BASE, HYBRID))
        x1 = ratio['median']
        ax.annotate('', xy=(x1, y1), xytext=(1, y0), arrowprops=dict(arrowstyle='-|>', color=ink, lw=0.5, alpha=0.6))
        ax.plot([ratio['min'], ratio['max']], [y1, y1], color=orange, lw=0.9)
        ax.scatter([1], [y0], marker=marker, s=22, color=blue, zorder=3)
        ax.scatter([x1], [y1], marker=marker, s=22, color=orange, zorder=3)
        above = label == 'Pelvis'  # pelvis and femur both end at 100%; keep their labels apart
        ax.text(x1, y1 + (3 if above else -4), f'{label}: {c["success"][BASE]}/{c["n"]} → {c["success"][HYBRID]}/{c["n"]}',
                ha='center', va='bottom' if above else 'top', fontsize=6, color=ink)
    ax.set_xscale('log')
    ax.set_xlim(0.8, 10)
    ax.set_xticks([1, 2, 5, 10], ['1', '2', '5', '10'])
    ax.minorticks_off()
    ax.set_ylim(55, 110)
    ax.set_yticks([60, 70, 80, 90, 100])
    ax.set_xlabel('Spatial / hybrid time per case (×)')
    ax.set_ylabel('Starts below 2 mm (%)')
    ax.scatter([], [], color=blue, s=14, label='Spatial search (64)')
    ax.scatter([], [], color=orange, s=14, label='Fourier search + spatial')
    ax.legend(loc='lower right', frameon=False, fontsize=6)
    fig.tight_layout(pad=0.3)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def write_all(inputs, out_dir, evidence_path, femur_subjects, vessel_subjects, figure=True):
    """inputs: exp54, vessels, exp64 and dfviews paths. The macro file is written last, after figure and evidence."""
    dfviews = read_json(Path(inputs['dfviews']).read_text(encoding='utf-8'))
    pelvis_ids = [c['id'] for c in dfviews['deepfluoro_extra_views']['cases']]
    bone = bone_cohorts(load_exp54(inputs['exp54'], pelvis_ids, femur_subjects))
    vessels = load_vessels(inputs['vessels'], vessel_subjects)
    xvr = load_exp64(inputs['exp64'])
    m = macros(bone, vessels, xvr)
    if figure:
        make_figure(bone, vessels, Path(out_dir) / 'figures' / 'fig2_pipeline.pdf')
    evidence = dict(schema='DFVR-EMBC-PIPELINE-NUMBERS-1', success_mm=SUCCESS_MM, arms=[BASE, HYBRID],
                    inputs={k: dict(file=Path(v).name, sha256=sha256(v)) for k, v in inputs.items()},
                    pelvis_cases=pelvis_ids, femur_subjects=femur_subjects, bone=bone, vessels=vessels,
                    vessel_counts='per-subject success counts as recorded by the upstream complete-pipeline run; '
                                  'not re-thresholded here; every start completed (failed = 0)',
                    learned_initialization=xvr, macros=m)
    write_lf(evidence_path, json.dumps(evidence, indent=2) + '\n')
    lines = ['% Generated by experiments/make_embc2027_pipeline_numbers.py; do not edit by hand.']
    lines += [f'\\newcommand{{\\{k}}}{{{v}}}' for k, v in m.items()]
    write_lf(Path(out_dir) / 'pipeline_numbers.tex', '\n'.join(lines) + '\n')
    return m


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--exp54', type=Path, required=True, help='exp54 bone results zip')
    p.add_argument('--vessels', type=Path, required=True, help='direct vessel-pipeline results JSON')
    p.add_argument('--exp64', type=Path, required=True, help='exp64 final/summary.json')
    p.add_argument('--dfviews', type=Path, default=DFVIEWS, help='frozen DeepFluoro pair list (pelvis cases)')
    p.add_argument('--out-dir', type=Path, default=PAPER)
    p.add_argument('--evidence', type=Path, default=EVIDENCE)
    args = p.parse_args()
    m = write_all(dict(exp54=args.exp54, vessels=args.vessels, exp64=args.exp64, dfviews=args.dfviews), args.out_dir,
                  args.evidence, FEMUR_SUBJECTS, VESSEL_SUBJECTS)
    print('WROTE', args.out_dir / 'pipeline_numbers.tex', 'and', args.evidence, '|', len(m), 'macros')


if __name__ == '__main__':
    main()
