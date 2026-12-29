"""Every saved pelvis registration again, moved by the offset its alignment step added: T_zero = shift(offset) T_picked."""
import json, sys, zipfile, warnings, numpy as np, torch
warnings.filterwarnings('ignore'); root, W, picks = sys.argv[1], sys.argv[2], json.load(open(sys.argv[3])); cache = {}
def cam(s, v=None):
    k = (s, v)
    if k not in cache:
        x = torch.load(f'{root}/{s}/' + (f'xrays/{v}.pt' if v else 'fiducials.pt'), weights_only=True); cache[k] = (x['pose'] if v else x).double().numpy().reshape(*((4, 4) if v else (-1, 3)))
    return cache[k]
def err(T, R, p): m = T @ np.linalg.inv(R); return float(np.linalg.norm(p @ m[:3, :3].T + m[:3, 3] - p, axis=1).mean())
if len(sys.argv) > 4:  # is the shift really additive? against the GPU test
    for name, r in json.load(open(sys.argv[4])).items(): print(name, r['picked_offset_mm'], 'simulated %.2f -> %.2f' % (r['simulated, picked']['error_mm'], r['simulated, zero']['error_mm']), 'acquired %.2f -> %.2f' % (r['acquired, picked']['error_mm'], r['acquired, zero']['error_mm']), 'additive to %.3f mm' % max(np.linalg.norm(np.array(r[k + ', zero']['shift']) - r[k + ', picked']['shift'] - r['picked_offset_mm']) for k in ('simulated', 'acquired')))
B = W + '/outputs/refinement-budget-20261205/'
for label, f, start in (('exp67 views', W + '/outputs/exp67-20261219/views/exp67-results.zip', 'full/views/deepfluoro'), ('exp75 new X-rays', B + 'new-xrays/colab/exp75-results.zip', 'full/pair/deepfluoro'), ('exp66', W + '/outputs/bone-pipeline-t4-20261215/kaggle/exp66-results.zip', 'full/')):
    z = zipfile.ZipFile(f); rows = {}; missing = 0
    for n in z.namelist():
        if not (n.startswith(start) and n.endswith('result.json')): continue
        d = json.loads(z.read(n)); c = d.get('case')
        if not c or c.get('dataset') != 'deepfluoro': continue
        s = f"deepfluoro/{c['subject']}"; arm = n.split('/')[-2]
        for r in d['rows']:
            if r.get('final_pose') is None: missing += 1; continue
            T = np.array(r['final_pose'], float).reshape(4, 4); Z = np.eye(4); Z[:3, 3] = picks[s][0]['offset_mm']; a = err(T, cam(s, c['views'][0]), cam(s)); assert abs(a - r['final_mtre_mm']) < .01, (n, a, r['final_mtre_mm'])
            rows.setdefault((arm, r['tier'], c['subject'] == 'subject03' and 'exp75' in label), []).append((a, err(Z @ T, cam(s, c['views'][0]), cam(s)), n.split('/')[-3]))
    print('\n' + label, 'rows without a pose:', missing)
    for k, v in sorted(rows.items()):
        a, b = np.array([x[0] for x in v]), np.array([x[1] for x in v]); print(k, 'below 2 mm: %d -> %d of %d' % ((a < 2).sum(), (b < 2).sum(), len(v)), 'median %.2f -> %.2f' % (np.median(a), np.median(b)), 'largest below 5 mm %.2f -> %.2f' % (a[a < 5].max(), b[b < 5].max()), 'changed:', [(x[2], round(x[0], 2), round(x[1], 2)) for x in v if (x[0] < 2) != (x[1] < 2)][:8])
