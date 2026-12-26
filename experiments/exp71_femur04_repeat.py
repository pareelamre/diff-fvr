"""Experiment 71: put femur subject04's repeated runs into the archived results (docs/plans/2026-12-25-exp71-femur04-repeat.md).

Its archived runs linearized X-rays that are stored linearized. The repeat replaces this patient in exp64, exp65, exp68 and the
`views` study of exp67; the analyses are theirs, and every other patient's result must come out as published.

  roster     this patient's nine exp67 pairs with the starts predicted by the repeated 2000-update networks
  aggregate  the four corrected summaries, and this patient's old and new results side by side
"""
import argparse
import json
from pathlib import Path
from statistics import median
import tempfile
import zipfile

from experiments import exp64_nine_patients as exp64, exp67_capture_studies as exp67, exp68_pose_only_control as exp68

ROOT = Path(__file__).resolve().parents[1]
PLAN = 'docs/plans/2026-12-25-exp71-femur04-repeat.md'
ROSTER = 'docs/plans/2026-12-25-exp71-roster.json'
PATIENT = ('femur', 'subject04')
RUNS = ROOT / 'outputs/refinement-budget-20261205'
EXP64 = [RUNS / f'nine-patients/{k}/exp64-results.zip' for k in ('kaggle-a', 'kaggle-b', 'kaggle-b-attempt3')]
EXP68 = [RUNS / 'nine-patients-2000-pose-only/colab/exp68-results.zip']
VIEWS = ROOT / 'docs/evidence/2026-12-20-exp67-summary.json'
ARMS = {**exp64.INITIALIZERS, **exp68.INITIALIZERS}


def is_patient(row):
    return (row['dataset'], row['subject']) == PATIENT


def check_roster(new, old):
    """The repeat runs this patient's archived pairs and seeds; only the starts are new."""
    def fixed(cases):
        return [{k: v for k, v in c.items() if k != 'starts'} for c in cases]
    before = [c for c in old['cases'] if is_patient(c)]
    if not before or fixed(new['cases']) != fixed(before):
        raise ValueError('The pairs differ from the archived ones')
    networks = [{s['checkpoint_sha256'] for c in cases for s in c['starts'].values()} for cases in (new['cases'], before)]
    if [len(n) for n in networks] != [2, 2] or networks[0] & networks[1]:
        raise ValueError('The starts do not come from two newly trained networks')
    return new


def merge(archives, repeat):
    """{patient: folder}: the archived patients, and this one from the repeat's archive."""
    old, new = exp68.patient_folders(archives), exp68.patient_folders([repeat])
    if set(old) != set(exp64.PATIENTS) or set(new) != {PATIENT}:
        raise ValueError('Needs nine archived patients and the repeat of one')
    return old, {p: (new if p == PATIENT else old)[p] for p in exp64.PATIENTS}


def network(folder, steps, name, patient=PATIENT):
    """What the repeat of one network must reproduce, and its results."""
    arm = ARMS[name]
    job = next(j for j in exp68.read_json(folder / 'training' / 'training.json')['jobs'] if j['arm'] == arm)
    summary = exp68.worker_summary(folder, steps, *patient, arm)
    rows = [r for r in exp68.read_json(folder / 'register' / 'result.json')['rows'] if r['initializer'] == name]
    start = [r['init_mtre_mm'] for r in rows if r['method'] == exp64.ARMS[0]]
    return exp68.fingerprint(summary), dict(
        before_mm=summary['history'][0]['validation']['median_mtre_mm'], held_out_mm=job['synthetic_median_mm'], step_s=job['steady_step_s'],
        training_s=job['training_s'], views=len(start), median_start_mm=median(start),
        success={a: sum(exp64.ok(r) for r in rows if r['method'] == a) for a in exp64.ARMS})


def side_by_side(old, new, steps, names):
    """Old and new results of this patient's networks. The repeat must have trained on the archived samples and initial states."""
    out = {}
    for name in names:
        (archived, before), (repeated, after) = (network(folders[PATIENT], steps, name) for folders in (old, new))
        differs = [k for k in archived if archived[k] != repeated.get(k)]
        if differs:
            raise ValueError(f'{name} at {steps} updates: the repeat differs from the archived training in {differs}')
        out[name] = dict(old=before, new=after)
    return out


def same_but_patient(published, corrected):
    """Only this patient's entry may differ between two per-patient tables."""
    def others(table):
        return [p for p in table if not is_patient(p)]
    if others(json.loads(json.dumps(corrected))) != others(published) or len(corrected) != len(published):
        raise ValueError("Another patient's results changed")


def nine_patients(folders, steps, published, out):
    """exp64's own analysis, which also refuses a patient registered with another recipe than its own."""
    exp64.aggregate(argparse.Namespace(results=list(folders.values()), steps=steps, subject01=None, out=out))
    summary = exp68.read_json(out / 'summary.json')
    same_but_patient(published['per_patient'], summary['per_patient'])
    return summary


def pose_only(image_folders, pose_folders, published, out):
    """exp68's analysis over the same rows as the corrected exp65 summary."""
    rows, networks, protocols = [], {p: {} for p in exp64.PATIENTS}, []
    for folders, initializers in ((image_folders, exp64.INITIALIZERS), (pose_folders, exp68.INITIALIZERS)):
        used = {}
        for patient, folder in folders.items():
            key, mine, unused_times, unused_setup, meta = exp64.load_patient(folder, exp68.STEPS, initializers)
            if key != patient:
                raise ValueError(f'{folder}: holds another patient')
            rows, used[key] = rows + mine, meta['protocol']
            for name in initializers:
                result = network(folder, exp68.STEPS, name, patient)[1]
                networks[key][name] = {k: result[k] for k in ('before_mm', 'held_out_mm', 'step_s')}
        exp64.check_protocols(used)
        protocols.append(used)
    if protocols[0] != protocols[1]:
        raise ValueError('The pose-only networks were registered under another protocol')
    result = dict(schema=exp68.SCHEMA, plan=exp68.PLAN, steps=exp68.STEPS, **exp68.analyse(rows, networks))
    same_but_patient(published['per_patient'], result['per_patient'])
    out.mkdir(parents=True)
    (out / 'summary.json').write_text(json.dumps(exp64.json_safe(result), indent=1), encoding='utf-8')
    (out / 'report.md').write_text(exp68.report(result), encoding='utf-8')
    return result


def replace_starts(published, rows):
    """exp67's summary with this patient's 18 learned starts replaced. The published counts must follow from the published rows."""
    def key(r):
        return r['study'], r['case_id'], r['tier'], r['init_idx']

    def views(table):
        return json.loads(json.dumps(exp67.summarise([r for r in table if r['study'] == 'views'])['views']))
    if views(published['rows']) != published['summary']['views']:
        raise ValueError('The published rows do not give the published counts')
    new = {key(r): r for r in rows}
    if len(new) != len(rows) or not all(map(is_patient, rows)) \
            or set(new) != {key(r) for r in published['rows'] if r['study'] == 'views' and is_patient(r)}:
        raise ValueError("The repeat does not hold exactly this patient's learned starts")
    table = [new.get(key(r), r) for r in published['rows']]
    return dict(published, rows=table, summary=dict(published['summary'], views=views(table)), repeat_roster_sha256=exp67.text_digest(ROSTER))


def two_view_rows(archive):
    """The repeat's starts, validated by exp67 against the repeat's roster."""
    with tempfile.TemporaryDirectory() as tmp, zipfile.ZipFile(archive) as z:
        z.extractall(tmp)
        status = exp68.read_json(Path(tmp) / 'launch-status.json')
        with exp67.use_roster(ROSTER):
            rows, missing = exp67.load_results(Path(tmp), status['archive_sha256'])
    if missing:
        raise ValueError(f'The two-view repeat is incomplete: {missing}')
    return json.loads(json.dumps(rows))


def aggregate(a):
    if a.out.exists():
        raise FileExistsError(a.out)
    published = {k: exp68.read_json(RUNS / k / 'final/summary.json') for k in ('nine-patients', 'nine-patients-2000', 'nine-patients-2000-pose-only')}
    short_old, short = merge(EXP64, a.short)
    long_old, long = merge(exp68.ARCHIVES, a.long)
    pose_old, pose = merge(EXP68, a.pose)
    patient = {'500': side_by_side(short_old, short, 500, exp64.INITIALIZERS),
               '2000': {**side_by_side(long_old, long, 2000, exp64.INITIALIZERS), **side_by_side(pose_old, pose, 2000, exp68.INITIALIZERS)}}
    nine_patients(short, 500, published['nine-patients'], a.out / 'exp64')
    nine_patients(long, 2000, published['nine-patients-2000'], a.out / 'exp65')
    pose_only(long, pose, published['nine-patients-2000-pose-only'], a.out / 'exp68')
    if a.views:
        summary = replace_starts(exp68.read_json(VIEWS), two_view_rows(a.views))
        (a.out / 'exp67-summary.json').write_text(json.dumps(summary, indent=1, allow_nan=False), encoding='utf-8')
    archives = {name: exp64.sha256_file(getattr(a, name)) for name in ('short', 'long', 'pose', 'views') if getattr(a, name)}
    (a.out / 'patient.json').write_text(json.dumps(dict(plan=PLAN, patient='/'.join(PATIENT), archives_sha256=archives, networks=patient), indent=1),
                                        encoding='utf-8')
    for steps, networks in patient.items():
        for name, v in networks.items():
            print(steps, name, {k: (v['old'][k], v['new'][k]) for k in ('held_out_mm', 'median_start_mm', 'success')})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)
    r = sub.add_parser('roster')
    r.add_argument('--camera-root', type=Path, required=True)
    g = sub.add_parser('aggregate')
    for name in ('short', 'pose'):
        g.add_argument('--' + name, type=Path, required=True, help='results archive of this job')
    for command in (r, g):
        command.add_argument('--long', type=Path, required=True, help='results archive of the 2000-update job')
    g.add_argument('--views', type=Path, help='results archive of the two-view job')
    g.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    if a.command == 'roster':
        new = check_roster(exp67.build_roster(a.camera_root, [a.long]), json.loads((ROOT / exp67.ROSTER).read_text(encoding='utf-8')))
        with (ROOT / ROSTER).open('x', encoding='utf-8', newline='\n') as f:
            json.dump(new, f, indent=1, allow_nan=False)
    else:
        aggregate(a)


if __name__ == '__main__':
    main()
