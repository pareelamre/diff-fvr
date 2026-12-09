import json, sys
from pathlib import Path
N = Path(sys.argv[1])
for s in ('femur-subject02', 'femur-subject04'):
    t2 = json.loads((N / 'kaggle-b/full' / s / 'training/training.json').read_text(encoding='utf-8'))
    t3 = json.loads((N / 'kaggle-b-attempt3/full' / s / 'training/training.json').read_text(encoding='utf-8'))
    sh = lambda t: {j['arm']: j.get('checkpoint_sha256', '')[:12] for j in t['jobs'] if 'arm' in j}
    print(s, 'attempt2', sh(t2), 'attempt3', sh(t3))
    old = [json.loads(l) for l in (N / 'kaggle-b/full' / s / 'register/trials.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]
    new = {(r['view'], r['initializer'], r['method']): r for r in json.loads((N / 'kaggle-b-attempt3/full' / s / 'register/result.json').read_text(encoding='utf-8'))['rows']}
    same = diff = 0
    for r in old:
        k = (r.get('view'), r.get('initializer'), r.get('method'))
        if k in new:
            a, b = r.get('final_mtre_mm'), new[k].get('final_mtre_mm')
            if a is not None and b is not None and abs(a - b) < 1e-3: same += 1
            else: diff += 1; print('  differs', k, a, b)
    print('  attempt-2 journaled rows', len(old), 'same final mTRE', same, 'different', diff)
