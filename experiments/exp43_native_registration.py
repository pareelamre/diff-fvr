"""Native XVR pyramid versus matched fixed pyramid from frozen learned starts."""
import argparse
import hashlib
import math
from pathlib import Path
import time

from experiments.validation_protocol import (ARMS, MODES, load_starts, select_initial_pose,
                                              registration_recipe)


def check_effective_pose(requested, effective):
    import torch
    if not torch.allclose(requested, effective, atol=1e-4, rtol=1e-5):
        raise ValueError('Effective native initializer differs from the frozen learned matrix')


def observe_stages(register, counts):
    original = register._setup_stage
    def setup(drr, pose, stage, patience, equalize):
        optimizer, scheduler, transform = original(drr, pose, stage, patience, equalize)
        def count_step(*unused):
            counts[stage] += 1
        optimizer.register_step_post_hook(count_step)
        return optimizer, scheduler, transform
    register._setup_stage = setup


def run(args):
    import torch
    from diffdrr.pose import RigidTransform
    from experiments.learning_protocol import (use_upstream, verify_upstream_modules, MASK_SHA256,
        verify_development_inputs, DEVELOPMENT_VIEWS, write_new, json_safe)
    bundle, freeze = load_starts()
    rows = bundle['datasets'][args.dataset][args.initializer_arm]
    matrix = select_initial_pose(rows, args.view)
    verify_development_inputs(args.data_root, args.dataset, 'subject01', DEVELOPMENT_VIEWS[args.dataset])
    if hashlib.sha256(args.mask.read_bytes()).hexdigest() != MASK_SHA256[args.dataset]:
        raise ValueError('Mask differs from pinned development input')
    identity = use_upstream(args.upstream)
    from xvr.register.register import Register
    verify_upstream_modules(identity)
    recipe = registration_recipe(args.dataset, args.mode, 'subject01')
    camera = bundle['camera'][args.dataset][args.initializer_arm]
    folder = args.data_root/args.dataset/'subject01'
    class SavedPose:
        orientation = camera['orientation']
        reverse_x_axis = camera['reverse_x_axis']
        def __call__(self, ctx):
            if ctx.filename.stem != args.view:
                raise ValueError('Saved learned pose requested for another image')
            return RigidTransform(torch.tensor(matrix, dtype=torch.float32))
    started = time.perf_counter()
    register = Register(initializer=SavedPose(), imagepath=str(folder/'volume.nii.gz'),
        labelpath=str(args.mask), labels=recipe['labels'], scales=recipe['scales'],
        n_itrs=recipe['n_itrs'], patience=recipe['patience'], device='cuda')
    setup = time.perf_counter()-started
    # Reference values are used only for frame verification/reporting, never initialization.
    truth = torch.load(folder/'xrays'/f'{args.view}.pt', weights_only=True, map_location='cpu')['pose'].float().cuda()
    if truth.ndim == 2:
        truth = truth[None]
    fids = torch.load(folder/'fiducials.pt', weights_only=True, map_location='cpu').float().cuda()
    from experiments.exp36_xvr_learning import compute_mtre_batch
    expected_error = next(r['initial_mtre_mm'] for r in rows if r['view'] == args.view)
    counts = [0]*3
    observe_stages(register, counts)
    state = {}
    original = register._run_multiscale
    def optimize(drr, pose, gt, equalize, crop):
        state['pose'] = pose
        effective = pose()
        check_effective_pose(torch.tensor(matrix,device='cuda'),effective.matrix)
        error = float(compute_mtre_batch(effective,RigidTransform(truth),fids).item())
        state['initial_mtre_mm'] = error
        state['effective_initial_matrix'] = effective.matrix.detach().cpu().tolist()
        if not math.isfinite(error) or abs(error-expected_error) > .01:
            raise ValueError('Saved start frame/metric differs from native500 before optimization')
        return original(drr,pose,gt,equalize,crop)
    register._run_multiscale = optimize
    record = dict(schema='DFVR-NATIVE-REGISTRATION-1', status='failed',
        dataset=args.dataset, subject='subject01', initializer_arm=args.initializer_arm,
        view=args.view, mode=args.mode, recipe=recipe, upstream_commit=identity['commit'],
        initial_matrix=matrix, camera=camera, constructor_s=setup, inference_reused=True,
        source_archive_sha256=bundle['source_archive_sha256'],
        checkpoint_sha256=bundle['checkpoint_sha256'][args.dataset][args.initializer_arm],
        original_entry_sha256=bundle['original_entry_sha256'][args.dataset][args.initializer_arm],
        note='Saved learned start; no retraining. Native blank starts retain zero iterations.')
    failure = None
    try:
        result = register(str(folder/'xrays'/f'{args.view}.dcm'),
            **{k:recipe[k] for k in ('crop','linearize','subtract_background','equalize')})
        record['final_matrix'] = result.final_pose.matrix.detach().cpu().tolist()
        log = result.log
        record.update(optimization_s=sum(log.times) if log else 0.,
                      iterations=len(log.losses) if log else 0,
                      blank_start=log is None, final_detector_shape=list(result.gt.shape[-2:]))
        final_error = float(compute_mtre_batch(result.final_pose,RigidTransform(truth),fids).item())
        if not math.isfinite(final_error):
            raise RuntimeError('Nonfinite final metric')
        record.update(final_mtre_mm=final_error,status='complete')
    except Exception as exc:  # aqg: top-level boundary - preserve final/partial numerical state
        failure = exc
        record['error'] = f'{type(exc).__name__}: {exc}'
    finally:
        record.update({k:v for k,v in state.items() if k != 'pose'})
        if 'final_matrix' not in record and 'pose' in state:
            record['final_matrix'] = state['pose']().matrix.detach().cpu().tolist()
        record.update(total_registration_s=time.perf_counter()-started,
                      iterations_per_stage=counts, observed_steps=sum(counts))
        write_new(args.output,json_safe(record))
    if failure:
        raise failure


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', choices=('deepfluoro','femur'), required=True)
    p.add_argument('--initializer-arm', choices=ARMS, required=True)
    p.add_argument('--view', required=True)
    p.add_argument('--mode', choices=MODES, required=True)
    p.add_argument('--data-root', type=Path, required=True)
    p.add_argument('--mask', type=Path, required=True)
    p.add_argument('--upstream', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError('Refusing to overwrite a registration attempt')
    run(args)
