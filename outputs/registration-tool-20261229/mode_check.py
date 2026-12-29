"""Does PyTorch's reproducibility mode explain XVR's slow update in our timed training?
One trainer, one CT, one GPU. Only the mode changes, in the order off, on, off, on. 25 updates each, the first 5 discarded."""
import gc, json, os, statistics, sys, time, traceback
from pathlib import Path
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'  # must be set before CUDA starts; the final check ran without it
for p in ('/tmp/tool2', '/tmp/tool2/src', '/tmp/tool2/examples', '/tmp/xvr-pinned/src'): sys.path.insert(0, p)
import torch
import xvr.model.trainer as module
import train_xvr_faster as example
from fvr import use_fourier_images
from experiments.native_density_cache import NativeDensityCache
from src.fvr.xvr_learning import ContrastDecomposedPoUFVR
from diffdrr.data import read

ct = next(str(p) for p in (Path('/tmp/tool-data') / 'deepfluoro/subject02/volume.nii.gz',) if p.exists())
out = dict(torch=torch.__version__, gpu=torch.cuda.get_device_name(0), rows=[]); target = Path('/content/tool/result-mode.json')


def mode(on):  # the settings of experiments/native_reproducibility.py in 'warn' mode, and PyTorch's defaults
    torch.use_deterministic_algorithms(on, warn_only=on)
    torch.backends.cudnn.benchmark = False; torch.backends.cudnn.deterministic = on
    torch.backends.cuda.matmul.allow_tf32 = not on and DEFAULT[0]; torch.backends.cudnn.allow_tf32 = not on and DEFAULT[1]


def main():
    folder = Path('/tmp/tool-mode'); folder.mkdir(exist_ok=True); torch.manual_seed(0)
    t = module.Trainer(volpath=ct, maskpath=None, outpath=str(folder), orientation='AP', **example.PELVIS, **{**example.RECIPE, 'weight_ncc': 1.0, 'geodesic_only': False})
    t.lossfn = getattr(t.lossfn, '_orig_mod', t.lossfn)
    volume = t.load(None, torch.float32, torch.device('cuda'))[0]; cache = NativeDensityCache(volume); contrast = [None]
    def density(vol, c): contrast[0] = float(c); return cache(vol, c)
    module.transform_hu_to_density = density  # the cached native arm of the experiments
    native = t.render_samples
    fourier = ContrastDecomposedPoUFVR.from_diffdrr_subject(read(ct, orientation='AP'), grid_blocks=(2, 2, 2), block_res=64, pad_mult=2, use_triton=True).cuda()
    lattice = fourier.cache_diffdrr_geometry(t.drr, 128)
    use_fourier_images_render = None
    try:
        use_fourier_images(t, ct); use_fourier_images_render = t.render_samples
    except Exception as e: out['tool_images'] = f'{type(e).__name__}: {e}'
    spent = {}
    def timed(name, fn):
        def call(*a):
            torch.cuda.synchronize(); s = time.perf_counter(); r = fn(*a); torch.cuda.synchronize(); spent[name] = time.perf_counter() - s; return r
        return call
    def predicted(tmp, seg, w2g, pose):
        image = fourier.forward_from_lattice(pose.matrix, lattice, contrast=contrast[0]); mask = image > 0
        return image, mask, mask.float().flatten(1).mean(1) > .1
    def split(images, prediction):
        images, prediction = timed('training_images', images), timed('predicted_render', prediction)
        return lambda *a: prediction(*a) if torch.is_grad_enabled() else images(*a)
    arms = {'image loss, native': (split(native, native), False), 'image loss, PoU-FVR predicted render': (split(native, predicted), False),
            'pose only, native': (split(native, native), True)}
    if use_fourier_images_render is not None: arms['pose only, PoU-FVR images'] = (split(use_fourier_images_render, native), True)
    step = 0
    for repeat in (1, 2):
        for on in (False, True):
            mode(on)
            for name, (render, pose_only) in arms.items():
                try:
                    t.render_samples, t.geodesic_only = render, pose_only; rows = []; gc.collect(); torch.cuda.empty_cache(); torch.manual_seed(repeat)
                    for _ in range(25):
                        spent.clear(); torch.cuda.synchronize(); s = time.perf_counter(); log = t.step(step, None)[0]; torch.cuda.synchronize(); step += 1
                        rows.append(dict(update=time.perf_counter() - s, **spent)); assert log['loss'] == log['loss']
                    rows = rows[5:]; row = dict(arm=name, reproducibility_mode=on, repeat=repeat, **{k + '_ms': round(1000 * statistics.median(r[k] for r in rows), 1) for k in rows[0]})
                except Exception as e: row = dict(arm=name, reproducibility_mode=on, repeat=repeat, error=f'{type(e).__name__}: {e}'[:300])
                out['rows'].append(row); print(row, flush=True); target.write_text(json.dumps(out, indent=1))


DEFAULT = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
try: main()
except Exception: out['error'] = traceback.format_exc()[-1500:]; print(out['error'])
target.write_text(json.dumps(out, indent=1)); print('MODE_END', flush=True)
