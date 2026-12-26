"""Experiment 61: the staged XVR -> DiffDRR pipeline with Fourier rendering in either stage.

Starts are the 108 exp55 XVR predictions (DeepFluoro subject01, 26 views; femur subject01, 10 views; initializers
native, fourier-R1 and fourier-R2 from the 500-update training comparison), so the XVR stage is not re-run here.
Per start, paired in one process on one GPU:

  * xvr-pyramid      pinned XVR Register with its native three-level pyramid (the traditional refinement)
  * xvr-final        the pyramid's final stage alone (same scale, iterations, patience and learning rate), from
                     the XVR prediction; isolates what the coarse levels contribute
  * fourier-final    Fourier coarse search (the exp55 spectral decoupled search and Fourier screen, best by Fourier
                     loss), then the final stage: Fourier rendering replaces the coarse levels
  * fourier-pyramid  the same Fourier search, then the full pyramid

Fourier arms are charged the shared search time. Reference poses are used only for mTRE, never for a search, a
selection or a stopping decision.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import platform
import random
import subprocess
import time

from experiments.exp52_refinement_budget import sanitize, sha256_file, write_result

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = 'DFVR-EXP61-STAGED-PIPELINE-1'
INPUTS = ROOT / 'outputs/refinement-budget-20261205/colab-end-to-end/exp55-inputs.json'
ARMS = ('xvr-pyramid', 'xvr-final', 'fourier-final', 'fourier-pyramid')
FOURIER_ARMS = frozenset({'fourier-final', 'fourier-pyramid'})
FINAL_ARMS = frozenset({'xvr-final', 'fourier-final'})
START_TOL_MM = 0.01
LR_ROT, LR_XYZ = 1e-2, 1.0  # pinned XVR Register defaults, passed explicitly
CAMERA = dict(orientation='AP', reverse_x_axis=False)  # trainer and native500 camera for both datasets
SOURCES = ['experiments/exp61_staged_pipeline.py', 'experiments/exp55_end_to_end_success.py', 'experiments/spectral_search.py',
           'experiments/success_search.py', 'experiments/exp32_reviewer_rebuttal_gpu.py', 'experiments/exp33_softspot_fixes_gpu.py',
           'experiments/exp43_native_registration.py', 'experiments/validation_protocol.py', 'experiments/learning_protocol.py',
           'experiments/exp36_xvr_learning.py', 'experiments/journal_protocol.py', 'src/fvr/cone_beam_fvr.py']


def arm_settings(recipe):
    """Register settings per arm. The final stage keeps the pyramid's last scale, budget, patience and its learning rate,
    which pinned XVR divides by prod(2**i for i <= stage)."""
    n = len(recipe['scales'])
    if not n or len(recipe['n_itrs']) != n or len(recipe['patience']) != n:
        raise ValueError('Recipe needs equally long, non-empty scales, n_itrs and patience')
    full = dict(scales=list(recipe['scales']), n_itrs=list(recipe['n_itrs']), patience=list(recipe['patience']),
                lr_rot=LR_ROT, lr_xyz=LR_XYZ)
    scalar = math.prod(2 ** i for i in range(n))
    last = dict(scales=full['scales'][-1:], n_itrs=full['n_itrs'][-1:], patience=full['patience'][-1:],
                lr_rot=LR_ROT / scalar, lr_xyz=LR_XYZ / scalar)
    return {arm: dict(last if arm in FINAL_ARMS else full) for arm in ARMS}


def check_start(measured, recorded, tol=START_TOL_MM):
    if not (math.isfinite(measured) and math.isfinite(recorded)) or abs(measured - recorded) > tol:
        raise ValueError(f'XVR-frame start error {measured} differs from the recorded exp55 start {recorded}')


def starts_for(block, views):
    """(view, initializer, prediction) for every requested view and every frozen initializer."""
    if not views or len(set(views)) != len(views) or not set(views) <= set(block['views']):
        raise ValueError('Views must be distinct members of the frozen exp55 view list')
    out = []
    for view in views:
        for name in sorted(block['initializers']):
            pred = block['predictions'].get(f'{view}/{name}')
            if pred is None or pred['checkpoint_sha256'] != block['initializers'][name]['checkpoint_sha256']:
                raise ValueError(f'Missing or foreign prediction for {view}/{name}')
            out.append((view, name, pred))
    return out


def arm_order(view, initializer):
    order = list(ARMS)
    random.Random(f'61/{view}/{initializer}').shuffle(order)
    return order


def charged_time(arm, register_s, search_s):
    if arm in FOURIER_ARMS:
        if search_s is None:
            raise ValueError('Fourier arm without a timed search')
        return register_s + search_s
    return register_s


def protocol(dataset, smoke):
    from experiments.exp55_end_to_end_success import protocol as exp55_protocol
    from experiments.learning_protocol import MASK_SHA256, XVR_REVISION
    from experiments.validation_protocol import registration_recipe
    recipe = registration_recipe(dataset, 'native', 'subject01')
    if smoke:
        recipe = dict(recipe, n_itrs=[min(n, 5) for n in recipe['n_itrs']])
    search = exp55_protocol(smoke)
    p = dict(schema=SCHEMA, dataset=dataset, inputs_sha256=sha256_file(INPUTS), recipe=recipe, arms=arm_settings(recipe),
             camera=CAMERA, start_tol_mm=START_TOL_MM, xvr_revision=XVR_REVISION, mask_sha256=MASK_SHA256[dataset],
             search=dict(exp55_protocol_sha256=search['sha256'], sds=search['sds'], candidates=search['candidates'],
                         screen_steps=search['steps']['screen'], screen_pool=search['screen_pool'],
                         screen_chunk=search['screen_chunk'], height=search['height'], selection='lowest Fourier screen loss'),
             success_mm=2.0, smoke=smoke)
    p['sha256'] = hashlib.sha256(json.dumps(p, sort_keys=True).encode()).hexdigest()
    return p, search


def code_identity():
    identity = dict(source_sha256={s: sha256_file(ROOT / s) for s in SOURCES})
    try:
        identity['commit'] = subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True,
                                                     stderr=subprocess.STDOUT).strip()
    except (OSError, subprocess.CalledProcessError) as exc:
        identity['git_error'] = f'{type(exc).__name__}: {exc}'
    return identity


def run(args):
    import torch
    from diffdrr.data import read
    from diffdrr.pose import RigidTransform, convert
    from experiments.exp32_reviewer_rebuttal_gpu import _biplanar_edge_loss, _load_deepfluoro_view, _se3_exp
    from experiments.exp33_softspot_fixes_gpu import _optimize_multistart_topk
    from experiments.exp36_xvr_learning import compute_mtre_batch
    from experiments.exp43_native_registration import check_effective_pose
    from experiments.learning_protocol import use_upstream, verify_development_inputs, verify_mask, verify_upstream_modules
    from experiments.spectral_search import rotation_grid, spectral_pool
    from experiments.success_search import screen_chunked
    from src.fvr.cone_beam_fvr import PerspectiveSlabFVR

    P, S55 = protocol(args.dataset, args.smoke)
    block = json.loads(INPUTS.read_text(encoding='utf-8'))[args.dataset]
    views = args.views.split(',')
    starts = starts_for(block, views)
    folder = args.data_root / args.dataset / 'subject01'
    volume = folder / 'volume.nii.gz'
    verify_development_inputs(args.data_root, args.dataset, 'subject01', views)
    verify_mask(args.mask, args.dataset, volume)
    identity = use_upstream(args.upstream)
    from xvr.register.register import Register
    verify_upstream_modules(identity)
    device = torch.device('cuda')
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(20261206)

    def sync():
        torch.cuda.synchronize()

    def timed(fn):
        sync(); start = time.perf_counter(); value = fn(); sync()
        return value, time.perf_counter() - start

    class SavedPose:
        orientation = CAMERA['orientation']
        reverse_x_axis = CAMERA['reverse_x_axis']
        matrix = view = None

        def __call__(self, ctx):
            if ctx.filename.stem != self.view:
                raise ValueError('Saved start requested for another image')
            return RigidTransform(self.matrix.detach().clone())

    source = SavedPose()
    probe = {}

    def instrument(register):
        setup_stage, run_multiscale = register._setup_stage, register._run_multiscale

        def setup(drr, pose, stage, patience, equalize):
            optimizer, scheduler, transform = setup_stage(drr, pose, stage, patience, equalize)
            probe['shapes'].append([int(drr.detector.height), int(drr.detector.width)])
            probe['steps'].append(0)
            optimizer.register_step_post_hook(lambda *unused: probe['steps'].__setitem__(-1, probe['steps'][-1] + 1))
            return optimizer, scheduler, transform

        def optimize(drr, pose, gt, equalize, crop):
            check_effective_pose(source.matrix, pose().matrix)
            return run_multiscale(drr, pose, gt, equalize, crop)
        register._setup_stage, register._run_multiscale = setup, optimize
        return register

    registers, register_setup = {}, {}
    for kind, arm in (('pyramid', 'xvr-pyramid'), ('final', 'xvr-final')):
        s = P['arms'][arm]
        registers[kind], register_setup[kind] = timed(lambda: instrument(Register(
            initializer=source, imagepath=str(volume), labelpath=str(args.mask), labels=P['recipe']['labels'],
            scales=s['scales'], n_itrs=s['n_itrs'], patience=s['patience'], lr_rot=s['lr_rot'], lr_xyz=s['lr_xyz'],
            device='cuda')))
    call_kw = {k: P['recipe'][k] for k in ('crop', 'linearize', 'subtract_background', 'equalize')}

    def register_from(kind, start, view):
        source.matrix, source.view = start, view
        probe.update(shapes=[], steps=[])
        result = registers[kind](str(folder / 'xrays' / f'{view}.dcm'), **call_kw)
        return result, dict(shapes=list(probe['shapes']), steps=list(probe['steps']))

    subject, fourier_s = timed(lambda: read(str(volume), orientation='AP'))
    params = S55['parameters']
    H, H_s = S55['height'], S55['height'] // S55['sds']['height_div']
    def build_pou():
        module = PerspectiveSlabFVR.from_diffdrr_subject(subject, grid_blocks=tuple(params['screen_grid']), block_res=params['block_res'],
                                                         pad_mult=params['padding'], use_triton=True).to(device)
        module.to_precision(torch.bfloat16)
        return module
    pou, pou_s = timed(build_pou)
    fourier_s += pou_s
    sds_grid = rotation_grid(S55['sds']['rotation_deg'], S55['sds']['step_deg'], device=device)
    lr_main = dict(lr_rot=params['lr_rotation'], lr_trans=params['lr_translation'])
    fids = torch.load(folder / 'fiducials.pt', weights_only=True, map_location='cpu').float().to(device)
    fixed = torch.tensor(S55['canonical_poses'], device=device, dtype=torch.float32)
    canonical = convert(fixed[:, :3], fixed[:, 3:], parameterization='euler_angles', convention='ZYX').matrix[:1]

    rows, view_setup = [], []
    journal = (out / 'trials.jsonl').open('x', encoding='utf-8')
    warmup_s = None
    for view in views:
        def prepare():
            unused_gt, x, drr, unused_intr = _load_deepfluoro_view(subject, str(folder), view, H=H, device=device)
            lattice = pou.cache_diffdrr_geometry(drr, H)
            unused_gt, x_s, drr_s, unused_intr = _load_deepfluoro_view(subject, str(folder), view, H=H_s, device=device)
            lattice_s = pou.cache_diffdrr_geometry(drr_s, H_s)
            return x, lattice, x_s, lattice_s
        (x, lattice, x_s, lattice_s), view_s = timed(prepare)
        view_setup.append(dict(view=view, fourier_view_s=view_s))
        truth = torch.load(folder / 'xrays' / f'{view}.pt', weights_only=True, map_location='cpu')['pose'].float().to(device)
        truth = RigidTransform(truth[None] if truth.ndim == 2 else truth)

        def mtre(matrix):  # evaluation only
            return float(compute_mtre_batch(RigidTransform(matrix), truth, fids).item())

        def fourier_search(centre):
            def render_s(theta):
                return (pou._forward_from_lattice(_se3_exp(theta) @ centre, lattice_s),)

            def spec(dT):
                image = pou._forward_from_lattice(dT @ centre, lattice)
                return image, image
            D = S55['sds']
            pool = spectral_pool(render_s, (x_s,), lambda ims: _biplanar_edge_loss(ims[0], ims[0], x_s, x_s), sds_grid, D['depths_mm'],
                                 peaks=D['peaks'], keep=D['keep'], chunk=D['chunk'], delta_mm=D['delta_mm'],
                                 rot_tol=math.radians(D['rot_tol_deg']), trans_tol_mm=D['trans_tol_mm'],
                                 translation_iters=D['translation_iters'])
            theta, loss = screen_chunked(lambda chunk, k: _optimize_multistart_topk(spec, chunk, x, x, S55['steps']['screen'], top_k=k,
                                                                                    **lr_main),
                                         pool.theta[:S55['candidates']], top_k=S55['screen_pool'], chunk=S55['screen_chunk'])
            return _se3_exp(theta[:1]) @ centre, float(loss[0]), dict(pool_size=len(pool.theta), screened=theta)

        if warmup_s is None:  # discarded warmup of every timed path, started at the synthetic canonical pose
            sync(); tw = time.perf_counter()
            fourier_search(canonical)
            for kind in registers:
                register_from(kind, canonical, view)
            sync(); warmup_s = time.perf_counter() - tw

        for view_name, name, pred in [s for s in starts if s[0] == view]:
            initial = torch.tensor([pred['initial_pose']], device=device, dtype=torch.float32)
            init_mtre = mtre(initial)
            check_start(init_mtre, pred['init_mtre_mm'])
            base = dict(dataset=args.dataset, subject='subject01', view=view, initializer=name, checkpoint_sha256=pred['checkpoint_sha256'],
                        inference_s=pred['inference_s'], initial_pose=pred['initial_pose'], init_mtre_mm=init_mtre)
            search, last_shape, start_rows = None, {}, []
            for arm in arm_order(view, name):
                torch.cuda.reset_peak_memory_stats()
                if arm in FOURIER_ARMS and search is None:
                    (pose, loss, info), search_s = timed(lambda: fourier_search(initial))
                    screened = [mtre(_se3_exp(info['screened'][i:i + 1]) @ initial) for i in range(len(info['screened']))]
                    search = dict(pose=pose, search_s=search_s, search_loss=loss, search_mtre_mm=mtre(pose),
                                  sds_pool_size=info['pool_size'], screened_min_mtre_mm=min(screened))
                start = search['pose'] if arm in FOURIER_ARMS else initial
                kind = 'final' if arm in FINAL_ARMS else 'pyramid'
                (result, trace), register_s = timed(lambda: register_from(kind, start, view))
                log = result.log
                if log is not None:  # XVR skips optimization (log None) when the start renders blank; that is an outcome
                    if not trace['shapes']:
                        raise RuntimeError(f'Stage telemetry missing for {view}/{name}/{arm}')
                    last_shape.setdefault(kind, trace['shapes'][-1])
                row = dict(base, method=arm, start_mtre_mm=mtre(start), final_mtre_mm=mtre(result.final_pose.matrix),
                           register_s=register_s, reg_time_s=charged_time(arm, register_s, search['search_s'] if search else None),
                           blank_start=log is None, final_loss=float(log.losses[-1]) if log else None,
                           iterations=sum(trace['steps']), steps_per_stage=trace['steps'], stage_shapes=trace['shapes'],
                           final_pose=result.final_pose.matrix[0].detach().cpu().tolist(),
                           peak_allocated_MiB=torch.cuda.max_memory_allocated() / 2**20)
                if arm in FOURIER_ARMS:
                    row.update({k: v for k, v in search.items() if k != 'pose'}, search_pose=search['pose'][0].cpu().tolist())
                row = sanitize(row)
                rows.append(row)
                start_rows.append(row)
                journal.write(json.dumps(row, allow_nan=False) + '\n')
                journal.flush()
                print(f"{args.dataset} {view} {name:10s} {arm:16s} init={init_mtre:.1f} start={row['start_mtre_mm']:.1f} "
                      f"mTRE={row['final_mtre_mm']} t={row['reg_time_s']:.2f}s", flush=True)
            if len(start_rows) != len(ARMS):
                raise RuntimeError(f'Missing arm for {view}/{name}')
            if len(last_shape) == 2 and last_shape['final'] != last_shape['pyramid']:
                raise RuntimeError(f'Final stage resolution differs from the pyramid last stage for {view}/{name}: {last_shape}')
        del x, lattice, x_s, lattice_s
        torch.cuda.empty_cache()
    journal.close()
    finite = not any('nonfinite' in r for r in rows)
    result = dict(schema=SCHEMA, status='complete' if finite else 'nonfinite', dataset=args.dataset, views=views, protocol=P,
                  code_identity=code_identity(), xvr_identity=dict(commit=identity['commit']),
                  setup=dict(register_pyramid_s=register_setup['pyramid'], register_final_s=register_setup['final'],
                             fourier_s=fourier_s, view=view_setup),
                  warmup_s=warmup_s, gpu=dict(name=torch.cuda.get_device_name(), uuid=str(torch.cuda.get_device_properties(0).uuid)),
                  python=platform.python_version(), torch=torch.__version__,
                  input_sha256={n: sha256_file(folder / n) for n in ('volume.nii.gz', 'fiducials.pt')} | {'mask': sha256_file(args.mask)},
                  rows=rows,
                  limitations=['XVR predictions and their inference time are carried over from exp53 (Colab T4)',
                               'one development CT per anatomy; views are not independent patients',
                               '500-update initializers, not the published XVR training schedule',
                               'Fourier arms share one search per start and are each charged its full time'])
    write_result(out, result)
    if not finite:
        raise SystemExit('Nonfinite registration outcome retained in result.json (status nonfinite)')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', choices=('deepfluoro', 'femur'), required=True)
    p.add_argument('--views', required=True, help='comma-separated views from the frozen exp55 list')
    p.add_argument('--data-root', type=Path, required=True)
    p.add_argument('--mask', type=Path, required=True)
    p.add_argument('--upstream', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--smoke', action='store_true')
    run(p.parse_args())


if __name__ == '__main__':
    main()
