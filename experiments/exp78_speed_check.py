"""Experiment 78, speed check: is the paper's search still faster with the Fourier renderer when NanoDRR gets fast settings? (docs/plans/2026-12-31-exp78-speed-check.md)

Both searches of the package start from the stored network predictions of exp75 (pelvis) and of the paper (femur). NanoDRR draws the search and screening images from the CT
reduced twice with 64 samples per ray. The last refinement is the same. One job at a time on one GPU, times without loading the CT and without the first, compiling run.
This checks a claim about the search that the paper describes: the one that starts from a network's prediction.
"""
import argparse
import json
from pathlib import Path
from statistics import median
import time

import torch

from experiments import exp78_search as exp78

STARTS = 'docs/plans/2026-12-31-exp78-speed-starts.json'
SIZES, REPEATS, FASTER = ('full', 'short'), 3, 1.25


def judge(rows, cases):
    """The paper keeps a speed advantage only if the Fourier version is at least FASTER times faster in the median on both body parts with both searches.
    The rule counts the search, as the paper does. The ratio with the setup of the renderers and the accuracy of both versions are reported beside it."""
    out, wanted = {}, sorted((c['id'], arm, size) for c in cases for arm in exp78.ARMS for size in SIZES)
    if sorted((r['id'], r['arm'], r['size']) for r in rows) != wanted:
        raise ValueError('The results differ from the list of pairs, renderers and searches')
    for size in SIZES:
        for part in ('deepfluoro', 'femur'):
            ids = sorted({r['id'] for r in rows if r['dataset'] == part})
            ratio, with_setup = [], []
            for i in ids:
                s = {r['arm']: r for r in rows if r['id'] == i and r['size'] == size}
                ratio.append(s['nanodrr']['search_s'] / s['fourier']['search_s'])
                with_setup.append((s['nanodrr']['search_s'] + s['nanodrr']['setup_s']) / (s['fourier']['search_s'] + s['fourier']['setup_s']))
            mm = {arm: [r['error_mm'] for r in rows if r['dataset'] == part and r['size'] == size and r['arm'] == arm] for arm in exp78.ARMS}
            out[f'{size}/{part}'] = dict(pairs=len(ids), median=median(ratio), smallest=min(ratio), largest=max(ratio), median_with_setup=median(with_setup),
                                         solved={arm: sum(e < exp78.SOLVED_MM for e in v) for arm, v in mm.items()}, median_mm={arm: median(v) for arm, v in mm.items()})
    return dict(keeps_the_claim=all(v['median'] >= FASTER for v in out.values()), nanodrr_over_fourier=out)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    cases, device, rows, seen = json.loads((exp78.ROOT / STARTS).read_text(encoding='utf-8'))['cases'], torch.device('cuda'), [], set()
    for owner in dict.fromkeys((c['dataset'], c['subject']) for c in cases):
        patient = exp78.Patient(a.data / owner[0] / owner[1] / 'volume.nii.gz', device)
        for number, case in enumerate(c for c in cases if (c['dataset'], c['subject']) == owner):
            xrays, X, reference, landmarks = exp78.load_pair(a.data, case)
            for size in SIZES:
                for arm in exp78.ARMS if number % 2 == 0 else exp78.ARMS[::-1]:
                    torch.cuda.synchronize()
                    begun = time.perf_counter()
                    search = exp78.ShortSearch(arm, patient.subject, patient.ct, *xrays, X, device, size=size)
                    torch.cuda.synchronize()
                    setup, times = time.perf_counter() - begun, []
                    for _ in range(REPEATS + ((arm, size) not in seen)):
                        pose, loss = search(case['start'])
                        times.append(dict(search.seconds, total=sum(search.seconds.values())))
                    seen.add((arm, size))
                    times = times[-REPEATS:]
                    rows.append(dict(id=case['id'], dataset=owner[0], arm=arm, size=size, setup_s=setup, search_s=median(t['total'] for t in times), times=times, loss=loss,
                                     error_mm=exp78.mtre(pose.cpu().numpy(), reference, landmarks)))
                    r = rows[-1]
                    print(case['id'], size, arm, f"{r['search_s']:.2f} s", {k: round(v, 2) for k, v in times[-1].items()}, f"setup {setup:.2f} s, {r['error_mm']:.2f} mm", flush=True)
                    del search
                    torch.cuda.empty_cache()
        a.out.write_text(json.dumps(dict(gpu=torch.cuda.get_device_name(), rows=rows)), encoding='utf-8')
    result = judge(rows, cases)
    a.out.write_text(json.dumps(dict(gpu=torch.cuda.get_device_name(), result=result, rows=rows)), encoding='utf-8')
    print(json.dumps(result, indent=1), flush=True)


if __name__ == '__main__':
    main()
