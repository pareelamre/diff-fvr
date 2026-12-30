"""Second count in plain code: training times and speed-ups straight from the two sets of worker records. Uses nothing from experiments/."""
import io, json, statistics as st, sys, zipfile
runs, new = sys.argv[1], zipfile.ZipFile(sys.argv[2]); med = st.median
nine = [('deepfluoro', f'subject0{i}') for i in range(2, 7)] + [('femur', f'subject0{i}') for i in range(2, 6)]
old = {500: ['nine-patients/kaggle-a/exp64-results.zip', 'nine-patients/kaggle-b/exp64-results.zip', 'nine-patients/kaggle-b-attempt3/exp64-results.zip', 'femur04-repeat/colab/short-results.zip'],
       2000: ['nine-patients-2000/kaggle-a/exp65-results.zip', 'nine-patients-2000/colab-b/exp65-results.zip', 'femur04-repeat/colab/long-results.zip']}
def new_run(d, s, arm):
    r = json.loads(new.read(f'full/{d}-{s}/training/110-{d}-{s}-{arm}/summary.json')); assert r['identity']['reproducibility']['algorithms'] is False
    return r['setup_s'], med(x['seconds'] for x in r['rows'][10:]), r
for n, names in old.items():
    ratio, total = {}, {}
    for name in names:  # a later archive replaces an earlier one: Femur04 comes from its repeat
        z = zipfile.ZipFile(f'{runs}/{name}'); have = set(z.namelist())
        for d, s in nine:
            base = f'full/{d}-{s}'
            if f'{base}/register/result.json' not in have: continue
            reg = json.loads(z.read(f'{base}/register/result.json')); t = {}
            for arm, init in (('cached', 'native'), ('fourier2', 'fourier')):
                o = json.loads(z.read(f'{base}/training/{n}-{d}-{s}-{arm}/summary.json')); setup, step, _ = new_run(d, s, arm)
                t[init] = setup + n * step + o['training_loop_s'] - sum(x['seconds'] for x in o['rows'])
            rest = {i: reg['setup']['register_s'] + sum(r['inference_s'] + r['reg_time_s'] for r in reg['rows'] if (r['initializer'], r['method']) == (i, 'xvr-pyramid')) for i in t}
            ratio[d, s] = t['native'] / t['fourier']; total[d, s] = (t['native'] + rest['native']) / (t['fourier'] + rest['fourier'])
    assert len(ratio) == 9
    for name, r in (('training', ratio), ('with registration', total)):
        print(n, name, {c: '%.3f (%.3f to %.3f)' % (med(v), min(v), max(v)) for c, v in (('pelvis', [x for k, x in r.items() if k[0] == 'deepfluoro']), ('femur', [x for k, x in r.items() if k[0] == 'femur']), ('all', list(r.values())))})
for arm in ('cached', 'fourier2', 'pose'):
    per = [new_run(d, s, arm) for d, s in nine]; parts = {k: med(med(x['gpu_intervals_s'][k] for x in r['rows'][10:]) for _, _, r in per) for k in per[0][2]['rows'][0]['gpu_intervals_s']}
    print(arm, 'update %.1f ms' % (1000 * med(p[1] for p in per)), {k: round(1000 * v, 1) for k, v in parts.items()}, 'set-up %.1f s' % med(p[0] for p in per))
