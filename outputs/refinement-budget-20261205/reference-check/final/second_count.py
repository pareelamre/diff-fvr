import json, sys, zipfile, numpy as np, torch
root, main, summary = sys.argv[1:4]; z = zipfile.ZipFile(main); s = json.load(open(summary))['specimens']; worst = 0; by = {}
for n in z.namelist():
    if n.startswith('full/pair/') and n.endswith('/result.json'):
        d = json.loads(z.read(n)); c = d['case']; f = f"{root}/{c['dataset']}/{c['subject']}/"; kind = n.split('/')[-2]
        p = torch.load(f + 'fiducials.pt', weights_only=True).double().reshape(-1, 3).numpy(); R = np.array(torch.load(f + f"xrays/{c['views'][0]}.pt", weights_only=True)['pose'], float).reshape(4, 4)
        T = np.array(d['rows'][0]['final_pose'], float).reshape(4, 4); m = T @ np.linalg.inv(R); e = p @ m[:3, :3].T + m[:3, 3] - p; err = np.linalg.norm(e, axis=1).mean()
        worst = max(worst, abs(err - d['rows'][0]['final_mtre_mm'])); by.setdefault((f"{c['dataset']}-{c['subject']}", kind), []).append((err, e.mean(0)))
print('largest difference to the recorded errors: %.4f mm' % worst); gap = 0
for (name, kind), rows in sorted(by.items()):
    v = np.linalg.norm(np.mean([r[1] for r in rows], 0)); w = s[name]['test2'][kind]; gap = max(gap, abs(v - w['shift']['mm']), max(abs(a - b) for a, b in zip(sorted(r[0] for r in rows), sorted(w['errors_mm'])))); print(name, kind, len(rows), 'shift %.3f (evaluation %.3f)' % (v, w['shift']['mm']), 'below 1 mm:', sum(r[0] < 1 for r in rows))
print('largest difference to the evaluation: %.4f mm' % gap)
