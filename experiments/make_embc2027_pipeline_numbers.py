"""Write the EMBC 2027 macros, Fig. 2 and evidence for the revised pipeline results.

  python -m experiments.make_embc2027_pipeline_numbers --exp54 exp54-results.zip \
      --exp66 outputs/bone-pipeline-t4-20261215/kaggle/exp66-results.zip \
      --exp66-summary outputs/bone-pipeline-t4-20261215/final/summary.json \
      --vessels prior-codex-results-20261209.json \
      --exp64 outputs/refinement-budget-20261205/femur04-repeat/final/exp64/summary.json \
      --exp65 outputs/refinement-budget-20261205/femur04-repeat/final/exp65/summary.json \
      --exp68 outputs/refinement-budget-20261205/femur04-repeat/final/exp68/summary.json \
      --exp77 outputs/refinement-budget-20261205/training-times/final/summary.json

Every number comes from those seven files and the pelvis case list (--dfviews); the basename and SHA-256 of all
eight go into the evidence JSON.

Multi-start search (biplanar, reference-centred starts, success = final mTRE < 2 mm):
  * bone: exp66 on the EMBC cohorts (the six intermediate-baseline DeepFluoro pairs of
    docs/evidence/2026-12-02-dfviews.json and femur subjects 01-05): spatial-C64, hybrid-SDS-SH80 and the control
    spatial-SDS-SH80 (the hybrid pipeline with NanoDRR in place of PoU-FVR), each in a cold process on one Tesla T4.
    Per-start outcomes come from the results zip and must equal exp66's summary; time ratios are the summary's
    complete-pipeline wall-clock ratios (exp66 aggregator). exp54's L4 run of the same starts is kept as a reference:
    its per-start success is compared with exp66's for the two arms they share.
  * vessels: the direct complete-pipeline run of spatial-C64 and hybrid-SDS-SH80, subjects 02-10 (subject01 was
    adapter development), four starts each, one device; time ratio from the same process wall clock as exp66
    (direct_worker_speedup).
Learned initialization: exp64's (500 updates) and exp65's (2000 updates) nine-patient summaries (native- vs
Fourier-trained XVR, both refined natively), on the same patients and views; exp68's control at 2000 updates, trained
without the image loss on exp65's samples, next to exp65's archived rows. Training times and the speed-ups that contain them
come from exp77, because those runs trained in PyTorch's reproducibility mode, which slows XVR's own renderer.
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
EVIDENCE = ROOT / 'docs/evidence/2026-12-30-pipeline-numbers.json'
DFVIEWS = ROOT / 'docs/evidence/2026-12-02-dfviews.json'
SCHEMA54 = 'DFVR-EXP54-SUCCESS-LEVERS-1'
SCHEMA66 = 'DFVR-EXP66-BONE-PIPELINE-1'
SCHEMA68 = 'DFVR-EXP68-POSE-ONLY-1'
SCHEMA77 = 'DFVR-EXP77-TRAINING-TIME-1'
READING68 = 'image term not shown to be needed'  # the outcome that the manuscript describes: no interval above 0, both below MARGIN68
MARGIN68 = 0.10
BASE, HYBRID, CONTROL = 'spatial-C64', 'hybrid-SDS-SH80', 'spatial-SDS-SH80'
ARMS66 = (BASE, HYBRID, CONTROL)
# exp66 summary speedup key -> generator name: time(numerator arm) / time(denominator arm), per case, wall clock
RATIOS66 = dict(speed='hybrid_vs_spatial', design='control_vs_spatial', renderer='renderer',
                renderer_search='renderer_search_warm')
TRIALS = {('bounded', 1), ('bounded', 2), ('wide', 1), ('wide', 2)}
FEMUR_SUBJECTS = [f'subject{i:02d}' for i in range(1, 6)]
VESSEL_SUBJECTS = [f'subject{i:02d}' for i in range(2, 11)]
SUCCESS_MM = 2.0
DRAWN = BASE, CONTROL, HYBRID  # arm order in every figure
NAMES = {BASE: 'Spatial search', CONTROL: 'Spatial-renderer control', HYBRID: 'Fourier-first hybrid'}
COLORS = {BASE: '#257de0', CONTROL: '#00b894', HYBRID: '#f47230'}
INK, MUTED, RULE = '#191919', '#666666', '#d4d4d4'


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


def exp66_rows(r):
    """Final mTRE of each planned start of one exp66 arm; every start must have completed."""
    label, got = f'{r["case"]["id"]} {r["arm"]}', {}
    for row in r['rows']:
        key = (row['tier'], row['init_idx'])
        if key in got or row.get('status') != 'complete':
            raise ValueError(f'{label}: start {key} repeated or not complete')
        got[key] = finite(row['final_mtre_mm'], f'{label} final_mtre_mm')
    if set(got) != TRIALS:
        raise ValueError(f'{label}: starts {sorted(got)} differ from the planned four')
    return got


def load_exp66(path, pelvis_ids, femur_subjects):
    """{case id: dataset, subject, {arm: {start: final mTRE}}, source archives} from exp66's results zip
    (full/<case>/<arm>/result.json; smoke runs and logs are ignored)."""
    cases = {}
    with zipfile.ZipFile(path) as z:
        for name in z.namelist():
            parts = name.split('/')
            if len(parts) != 4 or parts[0] != 'full' or parts[3] != 'result.json':
                continue
            r = read_json(z.read(name))
            case = r['case']
            keep = (case['id'] in pelvis_ids if case['dataset'] == 'deepfluoro'
                    else case['subject'] in femur_subjects if case['dataset'] == 'femur' else None)
            if keep is None:
                raise ValueError(f'{name}: unexpected dataset {case["dataset"]!r}')
            if not keep:
                raise ValueError(f'{name}: a full run outside the cohort')
            if (r.get('schema') != SCHEMA66 or r.get('status') != 'complete' or r.get('smoke') is not False
                    or [case['id'], r.get('arm')] != parts[1:3] or r['arm'] not in ARMS66):
                raise ValueError(f'{name}: not a complete full {SCHEMA66} arm of this case')
            entry = cases.setdefault(case['id'], dict(dataset=case['dataset'], subject=case['subject'], arms={}, sources=set(),
                                                      gpus=set()))
            entry['arms'][r['arm']] = exp66_rows(r)
            entry['sources'].add(r['source_archive_sha256'])
            entry['gpus'].add((r['gpu_name'], r['gpu_uuid']))
    for cid, entry in cases.items():
        if set(entry['arms']) != set(ARMS66):
            raise ValueError(f'{cid}: exp66 arms {sorted(entry["arms"])} differ from {list(ARMS66)}')
    femur = sorted(e['subject'] for e in cases.values() if e['dataset'] == 'femur')
    missing = sorted(set(pelvis_ids) - set(cases)) + sorted(set(femur_subjects) - set(femur))
    if missing or len(femur) != len(set(femur)):
        raise ValueError(f'exp66 cohort incomplete or duplicated, missing {missing}, femur {femur}')
    return cases


def exp66_cohorts(cases, summary):
    """Per-start tallies from exp66's rows, which must equal its summary's; time ratios from that summary (complete
    pipeline, process wall clock), which must come from one physical GPU and cover every case."""
    if summary.get('schema') != SCHEMA66 + '-SUMMARY':
        raise ValueError(f'not an exp66 summary: {summary.get("schema")!r}')
    if summary.get('excluded'):
        raise ValueError(f'exp66 summary excluded cases {sorted(summary["excluded"])}')
    source = summary['source_archive_sha256']
    for cid, entry in cases.items():
        if entry['sources'] != {source}:
            raise ValueError(f'{cid}: results from source archives {sorted(entry["sources"])}, summary {source}')
    if summary['cases'] != sorted(cases):
        raise ValueError(f'exp66 summary covers cases {summary["cases"]}, results {sorted(cases)}')
    per_case = {c['id']: c['speedup'] for c in summary['per_case']}
    if sorted(per_case) != sorted(cases):
        raise ValueError(f'exp66 summary per-case times cover {sorted(per_case)}, results {sorted(cases)}')
    out = {}
    for name in ('deepfluoro', 'femur', 'pooled'):
        chosen = [(cid, e) for cid, e in sorted(cases.items()) if name in ('pooled', e['dataset'])]
        ok = {arm: [e['arms'][arm][k] < SUCCESS_MM for _, e in chosen for k in sorted(TRIALS)] for arm in ARMS66}

        def paired(new, old, ok=ok):
            return dict(gained=sum(n and not o for o, n in zip(ok[old], ok[new])),
                        lost=sum(o and not n for o, n in zip(ok[old], ok[new])))
        tally = dict(n_cases=len(chosen), n_starts=len(ok[BASE]), success={arm: sum(v) for arm, v in ok.items()},
                     wide_success={arm: sum(e['arms'][arm][k] < SUCCESS_MM for _, e in chosen for k in TRIALS if k[0] == 'wide')
                                   for arm in ARMS66},
                     paired=dict(hybrid_vs_spatial=paired(HYBRID, BASE), control_vs_spatial=paired(CONTROL, BASE),
                                 hybrid_vs_control=paired(HYBRID, CONTROL)))
        s = summary[name]
        recorded = {k: s.get(k) for k in tally}
        if recorded != tally:
            raise ValueError(f'exp66 {name}: rows and summary disagree, rows {tally}, summary {recorded}')
        if s['n_timed_cases'] != s['n_cases']:
            raise ValueError(f'exp66 {name}: only {s["n_timed_cases"]} of {s["n_cases"]} cases timed')
        for key in RATIOS66.values():  # each cohort ratio must be the spread of exactly its own cases' ratios
            if sorted(per_case[cid][key] for cid, _ in chosen) != sorted(s['speedup'][key]['values']):
                raise ValueError(f'exp66 {name} {key}: cohort values differ from the per-case times of its cases')
        gpus = set().union(*(e['gpus'] for _, e in chosen))
        if gpus != {(s['gpu'], s['gpu_uuid'])}:
            raise ValueError(f'exp66 {name}: result files name GPUs {sorted(gpus)}, summary {(s["gpu"], s["gpu_uuid"])}')
        p = tally['paired']
        out[name] = dict(cases=[cid for cid, _ in chosen], gpu=s['gpu'], gpu_uuid=s['gpu_uuid'], n=tally['n_starts'],
                         success=tally['success'], wide=tally['wide_success'],
                         gained=p['hybrid_vs_spatial']['gained'], lost=p['hybrid_vs_spatial']['lost'],
                         control_gained=p['hybrid_vs_control']['gained'], control_lost=p['hybrid_vs_control']['lost'],
                         median_mtre={arm: statistics.median(v for _, e in chosen for v in e['arms'][arm].values())
                                      for arm in ARMS66},
                         **{k: ratio(s['speedup'][key], f'exp66 {name} {key}') for k, key in RATIOS66.items()})
    devices = {(c['gpu'], c['gpu_uuid']) for c in out.values()}
    if len(devices) != 1:
        raise ValueError(f'exp66 bone times come from more than one GPU {sorted(devices)}')
    out['gpu'] = devices.pop()[0]
    return out


def agreement(cases54, cases66):
    """Starts of the two arms exp54 and exp66 share whose success (final mTRE < 2 mm) is the same in both runs."""
    same = {}
    for cid, entry in sorted(cases66.items()):
        if cid not in cases54:
            raise ValueError(f'{cid}: not in exp54')
        mtre54 = case_summary(cases54[cid])['mtre']
        same[cid] = [(mtre54[arm][k] < SUCCESS_MM) == (entry['arms'][arm][k] < SUCCESS_MM)
                     for arm in (BASE, HYBRID) for k in sorted(TRIALS)]
    femur = [v for cid, vals in same.items() if cases66[cid]['dataset'] == 'femur' for v in vals]
    every = [v for vals in same.values() for v in vals]
    return dict(agree=sum(every), n=len(every), femur=dict(agree=sum(femur), n=len(femur)))  # pelvis is at ceiling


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
                # process wall clock (spawn to exit), the clock of exp66's bone ratios
                pipeline_ratio=spread([finite(p['direct_worker_speedup'], 'direct_worker_speedup', True) for p in chosen]),
                archives=archives)


def load_exp64(path, steps=500):
    """exp64's aggregator output for one training budget: exp64 (500 updates, no training_steps key) or exp65 (2000)."""
    s = read_json(Path(path).read_text(encoding='utf-8'))
    for key in ('deepfluoro', 'femur', 'pooled', 'decision', 'per_patient'):
        if key not in s:
            raise ValueError(f'exp64 summary lacks {key!r}')
    if s.get('training_steps', 500) != steps:
        raise ValueError(f'summary records training_steps {s.get("training_steps", 500)}, expected {steps}')
    ids = [(p['dataset'], p['subject']) for p in s['per_patient']]
    if len(ids) != len(set(ids)):
        raise ValueError('exp64 per-patient rows repeat a patient')
    views = sorted([p['dataset'], p['subject'], count(p['views'], f'{p["subject"]} views')] for p in s['per_patient'])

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
    for k in ('deepfluoro', 'femur'):
        if sum(v for d, _, v in views if d == k) != blocks[k]['n']:
            raise ValueError(f'exp64 {k} per-patient views do not sum to its {blocks[k]["n"]} views')
    parts = [(blocks[k], blocks[k]['refinement']) for k in ('deepfluoro', 'femur', 'pooled')]
    for i, fields in ((0, ('patients', 'n', 'native', 'fourier')), (1, ('n', 'pyramid', 'fourier_search'))):
        for field in fields:
            if parts[0][i][field] + parts[1][i][field] != parts[2][i][field]:
                raise ValueError(f'exp64 pooled {field} differs from deepfluoro + femur')
    decision = {k: s['decision'][k] for k in ('matched_success', 'femur_refinement_gain')}
    if any(type(v) is not bool for v in decision.values()):
        raise ValueError(f'exp64 decision flags must be true or false, got {decision}')
    return dict(**blocks, **decision, steps=steps, ids=sorted(ids), views=views)


def same_cohort(short, long):
    """Two training budgets are compared only on the same patients and views."""
    if short['ids'] != long['ids']:
        raise ValueError(f'training budgets cover different patients: {short["ids"]} vs {long["ids"]}')
    if short['views'] != long['views']:
        raise ValueError(f'training budgets differ in per-patient views: {short["views"]} vs {long["views"]}')
    for k in ('deepfluoro', 'femur', 'pooled'):
        if (short[k]['patients'], short[k]['n']) != (long[k]['patients'], long[k]['n']):
            raise ValueError(f'training budgets differ in {k} patients or views')


def load_exp68(path, long):
    """exp68's control without the image loss. Its summary must repeat the cohort and the successes of `long`, exp65's runs."""
    s = read_json(Path(path).read_text(encoding='utf-8'))
    if s.get('schema') != SCHEMA68:
        raise ValueError(f'exp68 summary has schema {s.get("schema")!r}')
    if s['steps'] != long['steps']:
        raise ValueError(f'exp68 trained for {s["steps"]} updates, its comparators for {long["steps"]}')
    if s['reading'] != READING68:
        raise ValueError(f'the text describes the reading {READING68!r}, not {s["reading"]!r}')
    if sorted([p['dataset'], p['subject'], p['views']] for p in s['per_patient']) != long['views']:
        raise ValueError('exp68 and its comparators differ in patients or views')
    success = {}
    for k in ('deepfluoro', 'femur', 'pooled'):
        rows = [p for p in s['per_patient'] if k in ('pooled', p['dataset'])]
        total = {a: sum(count(p['success'][a], f'exp68 {a}', p['views']) for p in rows) for a in ('native', 'fourier', 'pose')}
        for a in ('native', 'fourier'):
            if total[a] != long[k][a]:
                raise ValueError(f'exp68 counts {total[a]} {a} successes on {k}, exp65 {long[k][a]}')
        success[k] = total['pose']
    n, steps = long['pooled']['n'], s['secondary']['median_step_s']
    out = dict(success=success, step_s={a: finite(steps.get(a), f'{a} step', True) for a in ('native', 'fourier', 'pose')})
    for a in ('native', 'fourier'):
        c, held = s['primary'][a], s['secondary']['held_out'][a]
        if (c['n'], c['success_image'], c['success_pose']) != (n, long['pooled'][a], success['pooled']):
            raise ValueError(f'exp68 pooled counts against {a} differ from its per-patient counts')
        difference, (low, high) = finite(c['difference'], 'difference'), (finite(v, 'interval') for v in c['interval_95'])
        if abs(difference - (c['success_image'] - c['success_pose']) / n) > 1e-9:
            raise ValueError(f'exp68 difference against {a} does not follow from its counts')
        if not low <= difference <= high:
            raise ValueError(f'exp68 interval [{low}, {high}] against {a} does not contain the difference {difference}')
        if low > 0 or high >= MARGIN68:
            raise ValueError(f'exp68 interval [{low}, {high}] against {a} contradicts the reading {READING68!r}')
        out[a] = dict(difference=difference, interval=[low, high], held_out_ratio=finite(held['geometric_mean_ratio'], 'held-out ratio', True),
                      held_out_better=count(held['patients_better'], 'held-out patients', len(s['per_patient'])))
    return out


def retime(path, budgets):
    """Replace the speed-ups of exp64's and exp65's summaries, which contain training in the reproducibility mode, by exp77's.

    exp77 repeats the ratios of the runs that it was computed from; they must be those of `budgets`. Returns the seconds of a pose-only update.
    """
    s = read_json(Path(path).read_text(encoding='utf-8'))
    if s.get('schema') != SCHEMA77:
        raise ValueError(f'exp77 summary has schema {s.get("schema")!r}')
    if s['formula_within_limit'] is not True or s['keep_claim'] is not True:
        raise ValueError('exp77 did not pass its check of the formula or of the claim')
    for x in budgets:
        times = s['budgets'][str(x['steps'])]
        for k in ('deepfluoro', 'femur', 'pooled'):
            for field, name in (('training_ratio', 'training_ratio'), ('pipeline_ratio', 'time_ratio')):
                old, new = (ratio(times[era][k][name], f'exp77 {era} {k} {name}') for era in ('old', 'new'))
                if any(abs(old[v] - x[k][field][v]) > 1e-9 for v in ('median', 'min', 'max')):
                    raise ValueError(f'exp77 {k} {name} at {x["steps"]} updates was computed from other runs')
                x[k][f'{field}_in_reproducibility_mode'], x[k][field] = x[k][field], new
    return finite(s['cost']['pose']['update'], 'pose step', True)


def rng(d, digits=1):
    return f'{d["min"]:.{digits}f}--{d["max"]:.{digits}f}'


def signed_points(v):
    """A rate difference in percentage points with a typeset minus sign (a bare '-' prints as a hyphen)."""
    points = round(100 * v, 1)
    return f'{points:+.1f}'.replace('-', '$-$') if points else '0.0'


def xvr_macros(prefix, x):
    p, f = x['pooled'], x['femur']
    return {f'{prefix}Pooled': f'{p["native"]}/{p["n"]} versus {p["fourier"]}/{p["n"]}',
            f'{prefix}Interval': f'{signed_points(p["interval"][0])} to {signed_points(p["interval"][1])}',
            f'{prefix}Matched': 'met' if x['matched_success'] else 'did not meet',
            f'{prefix}TrainSpeed': f'{p["training_ratio"]["median"]:.2f}', f'{prefix}TrainRange': rng(p['training_ratio'], 2),
            f'{prefix}PipeSpeed': f'{p["pipeline_ratio"]["median"]:.2f}', f'{prefix}PipeRange': rng(p['pipeline_ratio'], 2),
            f'{prefix}Femur': f'{f["native"]}/{f["n"]} and {f["fourier"]}/{f["n"]}',
            f'{prefix}FemurRefine': f'{f["refinement"]["pyramid"]}/{f["refinement"]["n"]} to '
                                    f'{f["refinement"]["fourier_search"]}/{f["refinement"]["n"]}'}


def pose_macros(pose, long):
    """The control without the image loss: image-trained minus pose-only success, held-out error pose-only / image-trained."""
    m = {'PosePooled': f'{pose["success"]["pooled"]}/{long["pooled"]["n"]}', 'PoseStep': f'{1000 * pose["step_s"]["pose"]:.0f}'}
    for a in ('native', 'fourier'):
        c, name = pose[a], a.capitalize()
        m.update({f'Pose{name}Diff': signed_points(c['difference']), f'Pose{name}Interval': ' to '.join(map(signed_points, c['interval'])),
                  f'PoseHeld{name}': f'{c["held_out_ratio"]:.2f}', f'PoseHeld{name}Better': f'{c["held_out_better"]} of {len(long["ids"])}'})
    return m


def refine_verdict(xvr, xvr_long):
    met = [x['steps'] for x in (xvr, xvr_long) if x['femur_refinement_gain']]
    return ('did not meet the preset refinement-gain criterion at either budget' if not met else
            'met the preset refinement-gain criterion at both budgets' if len(met) == 2 else
            f'met the preset refinement-gain criterion only at {met[0]} updates')


def macros(bone, vessels, xvr, xvr_long, pose, agree):
    def frac(c, arm):
        return f'{c["success"][arm]}/{c["n"]}'

    def med(d, key, digits=1):
        return {key: f'{d["median"]:.{digits}f}', f'{key}Range': rng(d, digits)}
    m = {}
    for name, c in (('Pelvis', bone['deepfluoro']), ('Femur', bone['femur'])):
        m.update({f'{name}C': frac(c, BASE), f'{name}H': frac(c, HYBRID), f'{name}Ctl': frac(c, CONTROL),
                  **med(c['speed'], f'{name}Speed'), **med(c['renderer'], f'{name}Renderer'),
                  **med(c['design'], f'{name}Design'),
                  f'{name}MedC': f'{c["median_mtre"][BASE]:.2f}', f'{name}MedH': f'{c["median_mtre"][HYBRID]:.2f}',
                  f'{name}WideC': f'{c["wide"][BASE]}/{c["n"] // 2}', f'{name}WideH': f'{c["wide"][HYBRID]}/{c["n"] // 2}',
                  f'{name}Gained': str(c['gained']), f'{name}Lost': str(c['lost']),
                  f'{name}CtlGained': str(c['control_gained']), f'{name}CtlLost': str(c['control_lost'])})
    pooled = bone['pooled']
    m.update(BoneGPU=bone['gpu'], **med(pooled['speed'], 'BoneSpeed'), **med(pooled['renderer'], 'BoneRenderer'),
             **med(pooled['design'], 'BoneDesign'), **med(pooled['renderer_search'], 'BoneRendererSearch'),
             BoneAgree=f'{agree["agree"]}/{agree["n"]}', FemurAgree=f'{agree["femur"]["agree"]}/{agree["femur"]["n"]}',
             VesselGPU=vessels['device'], VesselC=frac(vessels, BASE), VesselH=frac(vessels, HYBRID),
             VesselSpeed=f'{vessels["pipeline_ratio"]["median"]:.1f}', VesselSpeedRange=rng(vessels['pipeline_ratio']),
             VesselSubjects=str(len(vessels['subjects'])))
    rows = []
    for x, control in ((xvr, None), (xvr_long, pose['success'])):
        rows.append(f'\\multicolumn{{7}}{{l}}{{\\emph{{{x["steps"]} updates}}}}\\\\')
        for label, k in (('Pelvis', 'deepfluoro'), ('Femur', 'femur'), ('Pooled', 'pooled')):
            b, alone = x[k], f'{control[k]}/{x[k]["n"]}' if control else '--'
            rows.append(f'{label} & {b["patients"]}/{b["n"]} & {b["native"]}/{b["n"]} & {b["fourier"]}/{b["n"]} & {alone} & '
                        f'{b["training_ratio"]["median"]:.2f} & {b["pipeline_ratio"]["median"]:.2f}\\\\')
    m.update(XvrPatients=str(xvr['pooled']['patients']), XvrViews=str(xvr['pooled']['n']),
             **xvr_macros('Xvr', xvr), **xvr_macros('XvrLong', xvr_long), XvrRefineVerdict=refine_verdict(xvr, xvr_long),
             XvrTableRows='\n'.join(rows), **pose_macros(pose, xvr_long))
    return m


def style():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family': ['Arial', 'Liberation Sans', 'DejaVu Sans'], 'font.size': 7.5, 'pdf.fonttype': 42,
                         'mathtext.fontset': 'stixsans', 'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.linewidth': 0.6, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
                         'xtick.major.size': 2.5, 'ytick.major.size': 2.5, 'axes.edgecolor': MUTED,
                         'xtick.color': INK, 'ytick.color': INK, 'text.color': INK, 'axes.labelcolor': INK})
    return plt


def save(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=600, metadata={'CreationDate': None, 'ModDate': None})


def make_figure(bone, vessels, path):
    """Fig. 2: successes and speedup over spatial search for every arm that a cohort has."""
    plt = style()
    fig, (left, right) = plt.subplots(1, 2, figsize=(3.45, 2.0), sharey=True, layout='constrained', width_ratios=(1, 1.25))
    one = dict(median=1, min=1, max=1)
    control = {CONTROL: vessels['design']} if 'design' in vessels else {}  # only the rerun has it
    cohorts = (('Pelvis', bone['deepfluoro'], {BASE: one, CONTROL: bone['deepfluoro']['design'], HYBRID: bone['deepfluoro']['speed']}),
               ('Femur', bone['femur'], {BASE: one, CONTROL: bone['femur']['design'], HYBRID: bone['femur']['speed']}),
               ('Vessels', vessels, {BASE: one, **control, HYBRID: vessels['pipeline_ratio']}))
    y, centres = 0.0, []
    for _, c, speed in cohorts:
        rows = [a for a in DRAWN if a in speed]
        centres.append(y + (len(rows) - 1) / 2)
        for arm in rows:
            share, ratio = 100 * c['success'][arm] / c['n'], speed[arm]
            left.barh(y, share, height=0.72, color=COLORS[arm], label=NAMES[arm])
            left.text(104, y, f'{c["success"][arm]}/{c["n"]}', va='center', fontsize=6.5)
            right.plot([ratio['min'], ratio['max']], [y, y], color=COLORS[arm], lw=1.6, solid_capstyle='round')
            right.plot(ratio['median'], y, 'o', ms=5, color=COLORS[arm], mec='white', mew=0.6)
            right.text(ratio['max'] * 1.1, y, f'{ratio["median"]:.1f}×' if arm != BASE else '1×', va='center', fontsize=6.5)
            y += 1
        y += 0.7
    left.set(xlim=(0, 100), xlabel='Starts below 2 mm (%)')
    left.set_xticks([0, 50, 100])
    left.set_yticks(centres, [label for label, _, _ in cohorts])
    left.tick_params(axis='y', length=0)
    left.invert_yaxis()
    right.axvline(1, color=RULE, lw=0.8, zorder=0)
    right.set_xscale('log')
    right.set(xlim=(0.8, 13), xlabel='Speedup over spatial search')
    right.set_xticks([1, 2, 5, 10], ['1×', '2×', '5×', '10×'])
    right.minorticks_off()
    right.tick_params(axis='y', length=0)
    right.spines['left'].set_visible(False)
    handles = dict(zip(*left.get_legend_handles_labels()[::-1]))
    fig.legend(handles.values(), handles, loc='outside upper center', ncols=3, frameon=False, fontsize=7, handlelength=1,
               handletextpad=0.4, columnspacing=1)
    save(fig, path)
    plt.close(fig)


def write_all(inputs, out_dir, evidence_path, femur_subjects, vessel_subjects, figure=True):
    """inputs: exp54, exp66, exp66_summary, vessels, exp64, exp65, exp68, exp77 and dfviews paths. The macro file is written last,
    after figure and evidence."""
    dfviews = read_json(Path(inputs['dfviews']).read_text(encoding='utf-8'))
    pelvis_ids = [c['id'] for c in dfviews['deepfluoro_extra_views']['cases']]
    cases54 = load_exp54(inputs['exp54'], pelvis_ids, femur_subjects)
    cases66 = load_exp66(inputs['exp66'], pelvis_ids, femur_subjects)
    bone = exp66_cohorts(cases66, read_json(Path(inputs['exp66_summary']).read_text(encoding='utf-8')))
    agree = agreement(cases54, cases66)
    vessels = load_vessels(inputs['vessels'], vessel_subjects)
    if bone['gpu'] != vessels['device']:  # the manuscript names one GPU model (\BoneGPU) for every multi-start arm
        raise ValueError(f'bone times on {bone["gpu"]}, vessel times on {vessels["device"]}: not one GPU model')
    xvr, xvr_long = load_exp64(inputs['exp64'], 500), load_exp64(inputs['exp65'], 2000)
    same_cohort(xvr, xvr_long)
    pose = load_exp68(inputs['exp68'], xvr_long)
    pose['step_s_in_reproducibility_mode'], pose['step_s'] = pose['step_s'], dict(pose=retime(inputs['exp77'], (xvr, xvr_long)))
    m = macros(bone, vessels, xvr, xvr_long, pose, agree)
    if figure:
        make_figure(bone, vessels, Path(out_dir) / 'figures' / 'fig2_pipeline.pdf')
    evidence = dict(schema='DFVR-EMBC-PIPELINE-NUMBERS-3', success_mm=SUCCESS_MM, arms=list(ARMS66),
                    inputs={k: dict(file=Path(v).name, sha256=sha256(v)) for k, v in inputs.items()},
                    pelvis_cases=pelvis_ids, femur_subjects=femur_subjects, bone=bone,
                    bone_ratios='per-case time(numerator arm) / time(denominator arm) from exp66 summary, process wall '
                                'clock: speed = spatial-C64 / hybrid, design = spatial-C64 / control, renderer = control / '
                                'hybrid, renderer_search = control / hybrid over the search stages of starts 2-4',
                    exp54_l4_reference=bone_cohorts(cases54), agreement_with_exp54=agree, vessels=vessels,
                    vessel_counts='per-subject success counts as recorded by the upstream complete-pipeline run; '
                                  'not re-thresholded here; every start completed (failed = 0)',
                    learned_initialization={'500': xvr, '2000': xvr_long, '2000 without image loss': pose},
                    pose_only='difference = image-trained minus pose-only success; held-out ratio = pose-only / image-trained error; '
                              'its time per update is from exp77, which timed all three networks in one session',
                    training_times='exp77: without the reproducibility mode in which the networks were trained', macros=m)
    write_lf(evidence_path, json.dumps(evidence, indent=2) + '\n')
    lines = ['% Generated by experiments/make_embc2027_pipeline_numbers.py; do not edit by hand.']
    lines += [f'\\newcommand{{\\{k}}}{{{v}}}' for k, v in m.items()]
    write_lf(Path(out_dir) / 'pipeline_numbers.tex', '\n'.join(lines) + '\n')
    return m


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--exp54', type=Path, required=True, help='exp54 bone results zip (L4 reference run)')
    p.add_argument('--exp66', type=Path, required=True, help='exp66 bone results zip (T4 complete pipeline)')
    p.add_argument('--exp66-summary', type=Path, required=True, help='exp66 final/summary.json')
    p.add_argument('--vessels', type=Path, required=True, help='direct vessel-pipeline results JSON')
    p.add_argument('--exp64', type=Path, required=True, help='exp64 final/summary.json (500 updates)')
    p.add_argument('--exp65', type=Path, required=True, help='exp65 final/summary.json (2000 updates)')
    p.add_argument('--exp68', type=Path, required=True, help='exp68 final/summary.json (2000 updates without the image loss)')
    p.add_argument('--exp77', type=Path, required=True, help='exp77 final/summary.json (training times without the reproducibility mode)')
    p.add_argument('--dfviews', type=Path, default=DFVIEWS, help='frozen DeepFluoro pair list (pelvis cases)')
    p.add_argument('--out-dir', type=Path, default=PAPER)
    p.add_argument('--evidence', type=Path, default=EVIDENCE)
    args = p.parse_args()
    inputs = dict(exp54=args.exp54, exp66=args.exp66, exp66_summary=args.exp66_summary, vessels=args.vessels,
                  exp64=args.exp64, exp65=args.exp65, exp68=args.exp68, exp77=args.exp77, dfviews=args.dfviews)
    m = write_all(inputs, args.out_dir, args.evidence, FEMUR_SUBJECTS, VESSEL_SUBJECTS)
    print('WROTE', args.out_dir / 'pipeline_numbers.tex', 'and', args.evidence, '|', len(m), 'macros')


if __name__ == '__main__':
    main()
