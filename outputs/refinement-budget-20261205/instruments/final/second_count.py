"""Second count straight from the raw results. Uses nothing from experiments/: python -I second_count.py ../colab/remedies-results.zip pair-both"""
import json, sys, zipfile
from statistics import median
z = zipfile.ZipFile(sys.argv[1]); names = z.namelist(); rows = {}
for n in names:
    p = n.split('/')
    if p[0] == 'full' and p[1] == sys.argv[2] and p[-1] == 'result.json':
        rows[(p[2], p[-2], 'again' in p)] = json.loads(z.read(n))['rows']
pairs = sorted({k[0] for k in rows}); runs = sorted({k[1] for k in rows}); print(len(pairs), 'pairs', runs, 'repeated', sorted({k[0] for k in rows if k[2]}))
def row(i, r):
    a = rows.get((i, r, True)) or rows.get((i, r, False)); assert a is None or len(a) == 1, (i, r); return a and a[0]
good = {}
for bone in ('deepfluoro', 'femur'):
    ids = [i for i in pairs if i.startswith(bone)]
    for r in runs:
        got = {i: row(i, r) for i in ids}; ok = {i for i, x in got.items() if x and x['status'] == 'complete' and x['final_mtre_mm'] < 2}; good[bone, r] = ok
        f = [x['final_mtre_mm'] for x in got.values() if x]; s = [x['init_mtre_mm'] for x in got.values() if x]
        print(f"{bone:11}{r:7}{len(ok):3}/{len(ids)}  start median {median(s):6.1f} max {max(s):6.1f}   final median {median(f):5.2f} max {max(f):6.2f}   seconds {median(x.get('search_s') or 0 for x in got.values() if x):.1f}")
    for r in runs:
        for i in sorted(set(ids) - good[bone, r]): print('   miss', r, i, {q: (round(row(i, q)['init_mtre_mm'], 1), round(row(i, q)['final_mtre_mm'], 2)) for q in runs})
