"""Experiment 66: complete-pipeline bone timing with a spatial-renderer control (docs/plans/2026-12-15-exp66-bone-pipeline.md).

Per bone case (the six DeepFluoro pairs of docs/evidence/2026-12-02-dfviews.json and femur subjects 01-05), three arms,
each in its own cold process on one Tesla T4 and timed from process start to the last registration, as the vessel
pipeline was (imports, CUDA context, input loading, preprocessing, renderer and FFT setup, search and refinement):

  * spatial-C64        exp54's 64-candidate NanoDRR search (50 steps; best of 64)
  * hybrid-SDS-SH80    exp54's Fourier-first pipeline: spectral candidate search rendered by PoU-FVR at H/2, PoU-FVR
                       screen at H (35 steps, best 8), K8-SH80 NanoDRR refinement
  * spatial-SDS-SH80   the control: the same pipeline with NanoDRR in place of PoU-FVR for the candidate search (at H/2,
                       with its own calibration) and for the screen (at H); refinement unchanged

exp54's protocol, starts and seeds (two tiers x two starts per case). There is no discarded warmup, so the first start
includes compilation. Arm order rotates with the case. Reference poses are used only for mTRE.
"""
import time
STARTED = time.perf_counter()
import argparse  # noqa: E402 - the clock starts before any import
from contextlib import contextmanager  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import os  # noqa: E402
from pathlib import Path  # noqa: E402
import statistics  # noqa: E402
import sys  # noqa: E402

from experiments import exp67_capture_studies as exp67  # noqa: E402 - standard library only at import

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = 'DFVR-EXP66-BONE-PIPELINE-1'
PLAN = 'docs/plans/2026-12-15-exp66-bone-pipeline.md'
DFVIEWS = 'docs/evidence/2026-12-02-dfviews.json'
ARMS = ('spatial-C64', 'hybrid-SDS-SH80', 'spatial-SDS-SH80')
FEMUR_CASES = ('femur_subject01_04-19', 'femur_subject02_06-17', 'femur_subject03_09-20', 'femur_subject04_08-21',
               'femur_subject05_09-24')
EXP54_PROTOCOL_SHA256 = '44efd67703d6409ac9ce6367cc39a019ffcf67c85c0a9ba80066a7ebd419004a'  # as exp54 recorded it
# LF sha256 of exp54's sources as all 23 exp54 bone result.json files recorded them (code_identity.source_sha256), so the
# two original arms run exp54's code. cone_beam_fvr changed once since (765544f: an opt-in streaming build; the default
# host build that exp54 and exp66 use is bitwise equal to the earlier one): the digest here is the one exp64 ran.
EXP54_SOURCES = {
    'experiments/exp54_success_levers.py': 'b87e76b83352f00206789dddd791477b605597f638d8cdaf94d40e8880bc061c',
    'experiments/success_search.py': '60d1127e5e63142293187a6b2b6f0ad27571dcd511cb095121b5947839c57f8b',
    'experiments/refinement_policies.py': '1302ebf67c4a74484baf2e160cc14590d96711cb2fac1747914ac40a4d24da32',
    'experiments/spectral_search.py': '0ee7364687baa78322caf97ae7f29955b21bf170ff794a9f5512629f3c27d434',
    'experiments/exp52_refinement_budget.py': '347be9266832b77d46fbe5f5fe667d447cc415a3b1affb8014d3b2fcaec535bf',
    'experiments/exp32_reviewer_rebuttal_gpu.py': '32c9be24e721a2f53f9ecd14b50773885b658f2b5b7cc2f295b21a29167a17ff',
    'experiments/exp33_softspot_fixes_gpu.py': '5841ca9d4b5de430dd5882d9777f3c9e7b43e647ad72c4feaeae3c7b81e93080',
    'experiments/exp37_ljubljana_vessels.py': '574ee51e7a017260fcfdb337890c15d19ab3960a4fe26b4fb5426bc8b69644b0',
    'experiments/journal_protocol.py': '2b3823d7b39b7c073d9859757423ba92243fefb2dcb5fceddce2b500ec47ba23',
    'experiments/coverage.py': 'c6d6b07e4f01185ad1610c016d4148d386ed142f0cb331958f13413d29b6fc39',
    'src/fvr/cone_beam_fvr.py': 'd45bae3ef64ab660863e735d9425937e979d596e932f3d66b08df9cf28215cac',
}
SUCCESS_MM = 2.0
ARM_TIMEOUT_S = 3600
SETUP_STAGES = ('imports_and_cuda_context', 'input_validation', 'loading_preprocessing_spatial_setup', 'fourier_setup',
                'spectral_setup')
SEARCH_STAGES = ('spectral_candidate_search_s', 'screen_s')  # the stages where the two SDS arms differ only in renderer
SPEEDUPS = ('hybrid_vs_spatial', 'control_vs_spatial', 'renderer', 'renderer_registration', 'renderer_search_warm',
            'hybrid_vs_spatial_in_process', 'control_vs_spatial_in_process', 'renderer_in_process')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def write(path, value):
    with Path(path).open('x', encoding='utf-8') as f:
        json.dump(value, f, indent=1, allow_nan=False)


def cases():
    """The EMBC bone cohort: the six DeepFluoro pairs of the dfviews evidence, then femur subjects 01-05."""
    pelvis = [c['id'] for c in json.loads((ROOT / DFVIEWS).read_text(encoding='utf-8'))['deepfluoro_extra_views']['cases']]
    if len(pelvis) != 6 or not all(c.startswith('deepfluoro_') for c in pelvis):
        raise ValueError('dfviews evidence does not list the six DeepFluoro pairs')
    return pelvis + list(FEMUR_CASES)


def input_names(case):
    """The files of one case that the worker reads and hashes and the payload fetches, relative to its subject folder."""
    return ['volume.nii.gz', 'fiducials.pt'] + [f'xrays/{v}.{e}' for v in case['views'] for e in ('pt', 'dcm')]


def arm_order(index):
    """Latin-square rotation of the three arms over the cohort."""
    k = index % len(ARMS)
    return ARMS[k:] + ARMS[:k]


def source_digest(name):
    return hashlib.sha256((ROOT / name).read_bytes().replace(b'\r\n', b'\n')).hexdigest()


def exp54_protocol():
    """exp54's protocol, refused if it or exp54's sources drifted from the ones exp54 ran."""
    drift = sorted(n for n, d in EXP54_SOURCES.items() if source_digest(n) != d)
    if drift:
        raise ValueError(f'exp54 sources differ from the ones exp54 ran: {drift}')
    from experiments.exp54_success_levers import protocol
    P = protocol(False)
    if P['sha256'] != EXP54_PROTOCOL_SHA256:
        raise ValueError('exp54 protocol differs from the one exp54 recorded')
    if exp67.active_study():
        return exp67.configure(P, exp67.active_study())
    if os.environ.get('DFVR_EXP66_CAPTURE') == '1':
        bounded, wide = P['tiers']
        P['tiers'] = [('near', 0.02, 3.0, *bounded[3:]), bounded, wide, ('far', 0.30, 30.0, *wide[3:])]
        P['capture_seed_offset'] = 10000
    elif os.environ.get('DFVR_EXP66_XVR') == '1':
        starts = ROOT / 'docs/plans/2026-12-19-xvr-biplanar-starts.json'
        _, wide = P['tiers']
        P['tiers'] = [('native', *wide[1:]), ('fourier', *wide[1:])]
        P['inits_per_tier'] = 1
        P['learned_roster_sha256'] = hashlib.sha256(starts.read_bytes()).hexdigest()
    return P


def start_seeds(case, tier_index, init_index, study=None):
    """exp54's seeds for one start of a bone case (exp54 worker: seed_base = case['seed'], index from the subject).
    `study`: the exp67 settings of the running protocol, which continue the sweep's tiers."""
    offset = int(case['subject'].removeprefix('subject')) * 100 + tier_index * 20 + init_index
    if study:
        offset = exp67.seed_offset(case['subject'], tier_index, init_index, study)
    elif os.environ.get('DFVR_EXP66_CAPTURE') == '1':
        offset += 10000
    return dict(start=case['seed'] + offset, candidates=case['seed'] + 3000 + offset)


def protocol_identity(parameters):
    """The plan (line endings normalized, as the payload archive stores it) and exp54's protocol, together."""
    plan = hashlib.sha256((ROOT / PLAN).read_bytes().replace(b'\r\n', b'\n')).hexdigest()
    extra = json.dumps([parameters['tiers'], parameters['capture_seed_offset']]) if 'capture_seed_offset' in parameters else ''
    extra += parameters.get('learned_roster_sha256', '')
    return hashlib.sha256((plan + parameters['sha256'] + extra).encode()).hexdigest()


def planned_starts(P, smoke):
    starts = [(tier[0], i + 1) for tier in P['tiers'] for i in range(P['inits_per_tier'])]
    return starts[:1] if smoke else starts


def version(name):
    import importlib.metadata
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def worker(a):
    stages = {}
    sync = lambda: None  # noqa: E731 - replaced by the CUDA barrier once torch is imported

    @contextmanager
    def stage(name):
        sync()
        start = time.perf_counter()
        try:
            yield
        finally:
            sync()
            stages[name] = stages.get(name, 0.) + time.perf_counter() - start

    with stage('imports_and_cuda_context'):
        import numpy as np
        import torch
        from diffdrr.data import read
        from diffdrr.pose import RigidTransform, convert
        from experiments.exp32_reviewer_rebuttal_gpu import (_biplanar_edge_loss, _compute_mtre, _diff_pose_to_nano_rt,
                                                             _load_deepfluoro_view, _sample_multistart_theta, _se3_exp)
        from experiments.exp33_softspot_fixes_gpu import _calibrate_nanodrr_pair, _optimize_multistart_topk
        from experiments.exp52_refinement_budget import load_case
        from experiments.learning_protocol import verify_development_inputs
        from experiments.refinement_policies import budgeted_polish
        from experiments.spectral_search import rotation_grid, spectral_pool
        from experiments.success_search import screen_chunked
        from src.fvr.cone_beam_fvr import PerspectiveSlabFVR
        if not torch.cuda.is_available() or 'T4' not in torch.cuda.get_device_name(0):
            raise RuntimeError('exp66 measures on a Tesla T4')
        sync = torch.cuda.synchronize
        torch.manual_seed(20261205)
        device = torch.device('cuda:0')
        P = exp54_protocol()
        p, S = P['parameters'], P['sds']
    a.output.mkdir(parents=True, exist_ok=False)
    dataset = a.case_id.split('_', 1)[0]
    if dataset not in ('deepfluoro', 'femur'):  # exp54's bone path: no micro-batching, seed_base = case['seed']
        raise ValueError('exp66 runs bone cases only')
    with stage('input_validation'):
        case, learned = exp67.view_case(a.case_id) if exp67.active_study() == 'views' else (load_case(dataset, a.case_id), {})
        folder = a.data_root / dataset / case['subject']
        verify_development_inputs(a.data_root, dataset, case['subject'], case['views'])
        inputs = {n: sha(folder / n) for n in input_names(case)}
    volume = str(folder / 'volume.nii.gz')
    linear = (dataset, case['subject']) == ('femur', 'subject04')  # its X-rays are stored linearized (exp54)
    vA, vB = case['views']
    with stage('loading_preprocessing_spatial_setup'):
        subject = read(volume, orientation='AP')
        fids = torch.load(folder / 'fiducials.pt', weights_only=True, map_location='cpu').to(device=device, dtype=torch.float32)
        poseA, xA, dA, intrA = _load_deepfluoro_view(subject, str(folder), vA, H=P['height'], device=device, already_linearized=linear)
        poseB, xB, dB, intrB = _load_deepfluoro_view(subject, str(folder), vB, H=P['height'], device=device, already_linearized=linear)
        relative = poseA.matrix.inverse() @ poseB.matrix
        fixed = torch.tensor(P['canonical_poses'], device=device, dtype=torch.float32)
        canonical = convert(fixed[:, :3], fixed[:, 3:], parameterization='euler_angles', convention='ZYX')
        canonA, canonB = RigidTransform(canonical.matrix[:1]), RigidTransform(canonical.matrix[1:])
        nano_subject, unused, nanoA, nanoB, iso, ncc = _calibrate_nanodrr_pair(volume, dA, canonA, intrA, dB, canonB, intrB, device,
                                                                               min_ncc=p['calibration_min_ncc'])
        del unused
        calibration = dict(canonical_ncc=float(ncc))
    with stage('fourier_setup'):
        if a.arm == 'hybrid-SDS-SH80':
            pou = PerspectiveSlabFVR.from_diffdrr_subject(subject, grid_blocks=tuple(p['screen_grid']), block_res=p['block_res'],
                                                          pad_mult=p['padding'], use_triton=True).to(device)
            pou.to_precision(torch.bfloat16)
            latA, latB = pou.cache_diffdrr_geometry(dA, P['height']), pou.cache_diffdrr_geometry(dB, P['height'])
    with stage('spectral_setup'):
        if a.arm not in exp67.SPATIAL_ARMS:  # exp54's search resolution: the same loader and preprocessing at H/2
            H_s = P['height'] // S['height_div']
            unused_pa, xA_s, dA_s, intrA_s = _load_deepfluoro_view(subject, str(folder), vA, H=H_s, device=device, already_linearized=linear)
            unused_pb, xB_s, dB_s, intrB_s = _load_deepfluoro_view(subject, str(folder), vB, H=H_s, device=device, already_linearized=linear)
            if a.arm == 'hybrid-SDS-SH80':
                latA_s, latB_s = pou.cache_diffdrr_geometry(dA_s, H_s), pou.cache_diffdrr_geometry(dB_s, H_s)
            else:
                unused_f32, unused_bf16, nanoA_s, nanoB_s, iso_s, ncc_s = _calibrate_nanodrr_pair(
                    volume, dA_s, canonA, intrA_s, dB_s, canonB, intrB_s, device, min_ncc=p['calibration_min_ncc'])
                del unused_f32, unused_bf16
                calibration['half_resolution_ncc'] = float(ncc_s)
            del dA_s, dB_s, unused_pa, unused_pb
            grid = rotation_grid(S['rotation_deg'], S['step_deg'], device=device)
        del dA, dB  # NanoDRR and the lattices render from here on (exp54 frees the DiffDRR detectors too)
        torch.cuda.empty_cache()

    def nano(nA, nB, iso_, dT, centre, centreB):
        return (nA(nano_subject, _diff_pose_to_nano_rt(dT @ centre, iso_), n_samples=P['nano_samples'], backend='auto'),
                nB(nano_subject, _diff_pose_to_nano_rt(dT @ centreB, iso_), n_samples=P['nano_samples'], backend='auto'))

    lr = dict(lr_rot=p['lr_rotation'], lr_trans=p['lr_translation'])
    pol_lr = dict(lr_rot=p['polish_lr_rotation'], lr_trans=p['polish_lr_translation'])

    def solve(centre, seeds):
        details = {}
        centreB = centre @ relative

        def timed(name, fn):
            sync()
            start = time.perf_counter()
            value = fn()
            sync()
            details[name] = time.perf_counter() - start
            return value

        def spatial(dT):
            return nano(nanoA, nanoB, iso, dT, centre, centreB)
        if a.arm in exp67.SPATIAL_ARMS:
            theta, loss = timed('spatial_search_s', lambda: _optimize_multistart_topk(spatial, seeds, xA, xB, P['steps']['spatial'], **lr))
            return _se3_exp(theta[:1]) @ centre, float(loss[0]), details, dict(spatial=len(seeds))
        if a.arm == 'hybrid-SDS-SH80':
            def search_render(theta):
                dT = _se3_exp(theta)
                return pou._forward_from_lattice(dT @ centre, latA_s), pou._forward_from_lattice(dT @ centreB, latB_s)

            def screen_render(dT):
                return pou._forward_from_lattice(dT @ centre, latA), pou._forward_from_lattice(dT @ centreB, latB)
        else:
            def search_render(theta):
                return nano(nanoA_s, nanoB_s, iso_s, _se3_exp(theta), centre, centreB)
            screen_render = spatial
        pool = timed('spectral_candidate_search_s', lambda: spectral_pool(
            search_render, (xA_s, xB_s), lambda ims: _biplanar_edge_loss(ims[0], ims[1], xA_s, xB_s), grid, (0.0,),
            peaks=S['peaks'], keep=S['keep'], chunk=S['chunk'], delta_mm=S['delta_mm'], rot_tol=math.radians(S['rot_tol_deg']),
            trans_tol_mm=S['trans_tol_mm'], translation_iters=S['translation_iters']))
        screened, unused_loss = timed('screen_s', lambda: screen_chunked(
            lambda chunk, k: _optimize_multistart_topk(screen_render, chunk, xA, xB, P['steps']['screen'], top_k=k, **lr),
            pool.theta[:P['candidates']], top_k=P['screen_pool'], chunk=P['screen_chunk']))
        polished = timed('spatial_refinement_s', lambda: budgeted_polish(spatial, screened[:P['polish']['survivors']], xA, xB,
                                                                        P['polish']['schedule'], micro_batch=None, **pol_lr))
        counts = dict(spectral=len(pool.theta), screened=min(len(pool.theta), P['candidates']),
                      refined=min(len(screened), P['polish']['survivors']), spectral_renders=pool.renders)
        return _se3_exp(polished.theta[:1]) @ centre, float(polished.losses[0]), details, counts

    starts = exp67.arm_starts(P, a.arm, a.smoke)
    if 'learned_roster_sha256' in P:
        learned = json.loads((ROOT / 'docs/plans/2026-12-19-xvr-biplanar-starts.json').read_bytes())['starts'][case['id']]
    rows = []
    with (a.output / 'trials.jsonl').open('x', encoding='utf-8') as journal:
        for tier_index, (tier, rlim, tlim, _, _) in enumerate(P['tiers']):
            box_deg, box_mm, keep_start = exp67.candidate_box(P, a.arm, tier)
            for init_index in range(P['inits_per_tier']):
                if (tier, init_index + 1) not in starts:
                    continue
                with stage('start_generation'):  # exp54's starts and candidate seeds
                    seed = start_seeds(case, tier_index, init_index, P.get('exp67'))
                    rng = np.random.default_rng(seed['start'])
                    delta = np.concatenate([rng.uniform(-rlim, rlim, (1, 3)), rng.uniform(-tlim, tlim, (1, 3))], axis=1)
                    perturb = torch.tensor(delta, device=device, dtype=torch.float32)
                    initial = convert(perturb[:, :3], perturb[:, 3:], parameterization='euler_angles', convention='ZYX').matrix @ poseA.matrix
                    if learned:
                        archived = learned[tier]
                        if archived['view'] != vA:
                            raise ValueError('XVR prediction does not belong to the first acquired view')
                        initial = torch.tensor(archived['initial_pose'],device=device,dtype=torch.float32).reshape(1,4,4)
                        measured = _compute_mtre(RigidTransform(initial),poseA,fids)
                        if not math.isclose(measured, archived['init_mtre_mm'], rel_tol=0, abs_tol=.02):
                            raise ValueError('Archived XVR prediction differs in the biplanar frame')
                        delta = initial.detach().cpu().numpy()
                    seeds = (_sample_multistart_theta(P['candidates'], device, seed['candidates'], box_deg, box_mm, keep_zero=keep_start)
                             if a.arm in exp67.SPATIAL_ARMS else None)
                    row = dict(case_id=case['id'], arm=a.arm, tier=tier, init_idx=init_index + 1, seeds=seed, initial_delta=delta.tolist(),
                               candidate_box=[box_deg, box_mm, keep_start] if a.arm in exp67.SPATIAL_ARMS else None,
                               init_mtre_mm=float(_compute_mtre(RigidTransform(initial), poseA, fids)))
                try:
                    with stage('registration'):
                        pose, loss, details, counts = solve(initial, seeds)
                    with stage('final_evaluation'):
                        error = float(_compute_mtre(RigidTransform(pose), poseA, fids))
                        if not (math.isfinite(error) and error >= 0 and math.isfinite(loss)):
                            raise ValueError('Nonfinite registration outcome')
                        row.update(status='complete', final_mtre_mm=error, final_edge_loss=loss, final_pose=pose[0].detach().cpu().tolist(),
                                   candidate_counts=counts, stage_times=details)
                        if seeds is not None:
                            row['candidate_sha256'] = hashlib.sha256(seeds.detach().cpu().numpy().tobytes()).hexdigest()
                except Exception as exc:  # aqg: top-level boundary - a failed start stays in the denominator
                    row.update(status='failed', final_mtre_mm=None, error=f'{type(exc).__name__}: {exc}')
                rows.append(row)
                journal.write(json.dumps(row, allow_nan=False) + '\n')
                journal.flush()
                print('BONE_START', case['id'], a.arm, tier, init_index + 1, row['status'], row['final_mtre_mm'], flush=True)
    sync()
    pipeline_s = time.perf_counter() - STARTED
    software = {n: version(n) for n in ('torch', 'triton', 'diffdrr', 'nanodrr', 'numpy')}
    software.update(python=sys.version, cuda=torch.version.cuda)
    write(a.output / 'result.json', dict(
        schema=SCHEMA, case=case, arm=a.arm, smoke=a.smoke, rows=rows, stages=stages, pipeline_s=pipeline_s,
        protocol_sha256=protocol_identity(P), protocol=P, source_archive_sha256=os.environ.get('DFVR_SOURCE_SHA256'),
        input_sha256=inputs, calibration=calibration, gpu_uuid=str(torch.cuda.get_device_properties(0).uuid),
        gpu_name=torch.cuda.get_device_name(0), software=software,
        status='complete' if all(r['status'] == 'complete' for r in rows) else 'completed_with_failures',
        warmup='none: the first start includes compilation',
        limitations=['reference-centred synthetic starts with known relative biplanar geometry (exp54)',
                     'one T4; never pool times across GPUs', 'development cohort; no autonomous initializer']))


def finite(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def check_arm(value, telemetry, result_path, expected, source_sha):
    """A worker's result against its resource record, the protocol and the executed source."""
    if telemetry.get('status') != 'ok' or telemetry.get('returncode') != 0:
        raise ValueError('Invalid worker or resource record')
    if telemetry.get('result_sha256') != sha(result_path):
        raise ValueError('Worker result digest differs from the profiled result')
    if not source_sha or value.get('source_archive_sha256') != source_sha or value.get('protocol_sha256') != expected:
        raise ValueError('Worker source or protocol differs from the run')
    if str(value.get('gpu_uuid', '')).removeprefix('GPU-') != str(telemetry['gpu_identity']['uuid']).removeprefix('GPU-'):
        raise ValueError('Worker GPU differs from the profiled GPU')


def validate_case(results, expected, smoke=False):
    """The three arms of one case: same inputs, GPU, source and starts. Returns per-arm outcomes and time ratios."""
    if set(results) != set(ARMS):
        raise ValueError('A case needs all three arms')
    first = results[ARMS[0]]
    for arm, v in results.items():
        if v.get('schema') != SCHEMA or v.get('arm') != arm or v.get('protocol_sha256') != expected or v.get('smoke') != smoke:
            raise ValueError(f'{arm}: not a {SCHEMA} result of this protocol and mode')
        for key in ('case', 'input_sha256', 'gpu_uuid', 'source_archive_sha256', 'software'):
            if v.get(key) != first.get(key):
                raise ValueError(f'{arm}: {key} differs between arms')
    P = exp54_protocol()
    starts = planned_starts(P, smoke)
    tier_index = {tier[0]: i for i, tier in enumerate(P['tiers'])}
    rows = {}
    for arm, v in results.items():
        rows[arm] = {(r['tier'], r['init_idx']): r for r in v['rows']}
        if sorted(rows[arm]) != sorted(starts) or len(rows[arm]) != len(v['rows']):
            raise ValueError(f'{arm}: starts differ from the plan')
        for (tier, init), r in rows[arm].items():
            if r.get('seeds') != start_seeds(first['case'], tier_index[tier], init - 1):
                raise ValueError(f'{arm} {tier} {init}: seeds differ from exp54')
            if r.get('status') == 'complete':
                if not (finite(r.get('final_mtre_mm')) and r['final_mtre_mm'] >= 0 and finite(r.get('final_edge_loss'))):
                    raise ValueError(f'{arm} {tier} {init}: complete start without a finite outcome')
            elif r.get('status') != 'failed':
                raise ValueError(f'{arm} {tier} {init}: unknown start status')
        if v.get('status') != ('complete' if all(r['status'] == 'complete' for r in v['rows']) else 'completed_with_failures'):
            raise ValueError(f'{arm}: arm status differs from its starts')
    for start in starts:
        if len({json.dumps(rows[arm][start]['initial_delta']) for arm in ARMS}) != 1:
            raise ValueError(f'{start}: arms started from different poses')
    arms = {}
    for arm, v in results.items():
        if not all(finite(v.get(k)) and v[k] > 0 for k in ('pipeline_s', 'worker_wall_s')):
            raise ValueError(f'{arm}: invalid times')
        later = [rows[arm][s] for s in starts[1:]]  # after the first start, whose time includes compilation
        arms[arm] = dict(status=v['status'], pipeline_s=v['pipeline_s'], worker_wall_s=v['worker_wall_s'], stages=v['stages'],
                         setup_s=sum(v['stages'].get(k, 0.) for k in SETUP_STAGES), registration_s=v['stages'].get('registration', 0.),
                         search_warm_s=sum(r.get('stage_times', {}).get(k, 0.) for r in later for k in SEARCH_STAGES),
                         success=[rows[arm][s]['status'] == 'complete' and rows[arm][s]['final_mtre_mm'] < SUCCESS_MM for s in starts],
                         mtre_mm=[rows[arm][s]['final_mtre_mm'] for s in starts])
    eligible = all(r['status'] == 'complete' for v in results.values() for r in v['rows'])
    C, H, N = 'spatial-C64', 'hybrid-SDS-SH80', 'spatial-SDS-SH80'

    def ratios(key, suffix=''):
        t = {arm: arms[arm][key] for arm in ARMS}
        return {f'hybrid_vs_spatial{suffix}': t[C] / t[H], f'control_vs_spatial{suffix}': t[C] / t[N], f'renderer{suffix}': t[N] / t[H]}
    speedup = None
    if eligible:  # ratios only from cases whose every start ran to the end in all three arms
        speedup = dict(ratios('worker_wall_s'), **ratios('pipeline_s', '_in_process'),
                       renderer_registration=arms[N]['registration_s'] / arms[H]['registration_s'],
                       renderer_search_warm=arms[N]['search_warm_s'] / arms[H]['search_warm_s'] if arms[H]['search_warm_s'] > 0 else None)
    return dict(timing_eligible=eligible, starts=[list(s) for s in starts], gpu_name=first['gpu_name'], gpu_uuid=first['gpu_uuid'],
                arms=arms, speedup=speedup)


def run(a):
    """Every arm of every case in its own profiled cold process, with cold compilation caches."""
    import subprocess
    from experiments.allocator_training_protocol import CACHES
    from experiments import process_resources
    roster = cases()
    chosen = a.case_id or roster
    if not set(chosen) <= set(roster) or len(set(chosen)) != len(chosen):
        raise ValueError('Cases outside the exp66 cohort or repeated')
    expected = protocol_identity(exp54_protocol())
    source_sha = os.environ.get('DFVR_SOURCE_SHA256')
    if not source_sha:
        raise ValueError('DFVR_SOURCE_SHA256 must name the executed source archive')
    a.output.mkdir(parents=True, exist_ok=True)
    failures = []
    for case_id in chosen:
        folder = a.output / case_id
        if a.deadline_s and time.perf_counter() - STARTED > a.deadline_s:
            failures.append(case_id)
            print('NOT_RUN', case_id, 'session deadline', flush=True)
            continue
        folder.mkdir(exist_ok=False)
        order = arm_order(roster.index(case_id))
        results, attempts = {}, []
        for arm in order:
            env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(ROOT), str(ROOT / 'src')]), CUDA_VISIBLE_DEVICES=str(a.gpu_index))
            attempt = dict(arm=arm, status='failed')
            try:
                for key in CACHES:
                    cache = a.cache_root / case_id / arm / key  # outside the results: never uploaded
                    cache.mkdir(parents=True, exist_ok=False)
                    env[key] = str(cache)
                cmd = [sys.executable, '-u', '-m', 'experiments.exp66_bone_pipeline', 'worker', '--case-id', case_id, '--arm', arm,
                       '--data-root', str(a.data_root), '--output', str(folder / arm)] + (['--smoke'] if a.smoke else [])
                with (folder / f'{arm}.log').open('x', encoding='utf-8') as log:
                    telemetry = process_resources.run_profiled(cmd, folder / f'{arm}-resources.json', gpu_required=True, gpu_index=a.gpu_index, stdout=log,
                                             env=env, result_path=folder / arm / 'result.json', timeout_s=ARM_TIMEOUT_S,
                                             protocol_sha256=expected)
                attempt['telemetry'] = telemetry
                value = json.loads((folder / arm / 'result.json').read_text(encoding='utf-8'))
                check_arm(value, telemetry, folder / arm / 'result.json', expected, source_sha)
                value['worker_wall_s'] = telemetry['worker_wall_s']
                results[arm] = value
                attempt['status'] = 'complete'
            except (OSError, ValueError, KeyError, subprocess.SubprocessError) as exc:
                attempt['error'] = f'{type(exc).__name__}: {exc}'
            attempts.append(attempt)
        record = dict(schema=SCHEMA, case_id=case_id, order=list(order), smoke=a.smoke, attempts=attempts, status='incomplete')
        if len(results) == len(ARMS):
            try:
                pair = validate_case(results, expected, a.smoke)
                record.update(status='complete', case=pair)  # a failed start counts as a failure; timing uses timing_eligible
            except (ValueError, KeyError, TypeError) as exc:
                record.update(status='invalid', error=f'{type(exc).__name__}: {exc}')
        write(folder / 'complete.json', record)
        print('BONE_CASE', case_id, record['status'], flush=True)
        if record['status'] != 'complete' or (a.smoke and not record['case']['timing_eligible']):
            failures.append(case_id)  # a smoke start that raised stops the launch before the cohort
    if failures:
        raise SystemExit(f'Incomplete cases retained with their logs: {failures}')


def load_case_folder(folder, expected, source_sha):
    """One case re-validated from its raw worker results and resource records, against the launch's source archive."""
    record = json.loads((folder / 'complete.json').read_text(encoding='utf-8'))
    if record.get('schema') != SCHEMA or record.get('status') != 'complete' or record.get('smoke'):
        raise ValueError(f'{folder}: not a complete full exp66 case')
    results = {}
    for attempt in record['attempts']:
        path = folder / attempt['arm'] / 'result.json'
        value = json.loads(path.read_text(encoding='utf-8'))
        check_arm(value, attempt['telemetry'], path, expected, source_sha)
        value['worker_wall_s'] = attempt['telemetry']['worker_wall_s']
        results[attempt['arm']] = value
    return validate_case(results, expected), results[ARMS[0]]['case']


def spread(values):
    values = [v for v in values if v is not None]
    return dict(median=statistics.median(values), min=min(values), max=max(values), values=values) if values else None


def cohort(entries):
    """Success counts and paired gains over all of one cohort's valid cases; time ratios and medians over its cases whose
    every start completed (timing_eligible), since a start that raised did not run its whole pipeline."""
    uuids = {c['gpu_uuid'] for c in entries}
    if len(uuids) > 1:  # one physical GPU: never pool times across devices, even of the same model
        raise ValueError(f'Times from more than one GPU: {sorted(uuids)}')

    def paired(new, old):
        pairs = [(o, n) for c in entries for o, n in zip(c['arms'][old]['success'], c['arms'][new]['success'])]
        return dict(gained=sum(n and not o for o, n in pairs), lost=sum(o and not n for o, n in pairs))

    def median(key):
        return {arm: statistics.median(c['arms'][arm][key] for c in timed) if timed else None for arm in ARMS}
    wide = {arm: sum(ok for c in entries for s, ok in zip(c['starts'], c['arms'][arm]['success']) if s[0] == 'wide') for arm in ARMS}
    timed = [c for c in entries if c['timing_eligible']]
    return dict(n_cases=len(entries), n_starts=sum(len(c['starts']) for c in entries), n_timed_cases=len(timed),
                gpu=entries[0]['gpu_name'] if entries else None, gpu_uuid=next(iter(uuids), None),
                success={arm: sum(sum(c['arms'][arm]['success']) for c in entries) for arm in ARMS}, wide_success=wide,
                paired=dict(hybrid_vs_spatial=paired('hybrid-SDS-SH80', 'spatial-C64'),
                            control_vs_spatial=paired('spatial-SDS-SH80', 'spatial-C64'),
                            hybrid_vs_control=paired('hybrid-SDS-SH80', 'spatial-SDS-SH80')),
                speedup={k: spread([c['speedup'][k] for c in timed]) for k in SPEEDUPS},
                median_wall_s=median('worker_wall_s'), median_pipeline_s=median('pipeline_s'), median_setup_s=median('setup_s'),
                median_registration_s=median('registration_s'))


def aggregate(a):
    """Every case folder given, plus the cohort cases without one. A case without three valid arms is listed with its
    cause and kept out of the endpoints (plan: Reporting); results must come from the launch's source archive."""
    expected = protocol_identity(exp54_protocol())
    roster = cases()
    found, excluded = {}, {}
    for folder in a.results:
        record = json.loads((folder / 'complete.json').read_text(encoding='utf-8'))
        case_id = record.get('case_id')
        if case_id not in roster or case_id in found or case_id in excluded:
            raise ValueError(f'{folder}: case outside the cohort or given twice')
        if record.get('schema') != SCHEMA or record.get('smoke') is not False:
            raise ValueError(f'{folder}: not a full exp66 case')
        if record.get('status') != 'complete':
            excluded[case_id] = dict(status=record.get('status'), error=record.get('error'),
                                     arms={t.get('arm'): t.get('error', t.get('status')) for t in record.get('attempts', [])})
            continue
        entry, case = load_case_folder(folder, expected, a.source_sha256)
        if case['id'] != case_id:
            raise ValueError(f'{folder}: results name another case')
        found[case_id] = dict(entry, id=case_id, dataset=case['dataset'])
    for case_id in roster:
        if case_id not in found and case_id not in excluded:
            excluded[case_id] = dict(status='not_run', error='no case folder: not started in the session or not retained')
    entries = [found[c] for c in roster if c in found]
    out = dict(schema=SCHEMA + '-SUMMARY', protocol_sha256=expected, source_archive_sha256=a.source_sha256, cases=roster,
               excluded=excluded, deepfluoro=cohort([e for e in entries if e['dataset'] == 'deepfluoro']),
               femur=cohort([e for e in entries if e['dataset'] == 'femur']), pooled=cohort(entries),
               per_case=[dict(id=e['id'], timing_eligible=e['timing_eligible'], speedup=e['speedup'],
                              success={arm: sum(e['arms'][arm]['success']) for arm in ARMS},
                              wall_s={arm: e['arms'][arm]['worker_wall_s'] for arm in ARMS}) for e in entries])
    a.out.mkdir(parents=True, exist_ok=False)
    write(a.out / 'summary.json', out)

    def show(v):
        return f"{v['median']:.2f} ({v['min']:.2f}-{v['max']:.2f})" if v else 'n/a'
    columns = ('hybrid_vs_spatial', 'control_vs_spatial', 'renderer', 'renderer_registration', 'renderer_search_warm')
    lines = ['# exp66 bone complete pipeline (T4, cold process per arm)', '',
             '| cohort | cases | starts | spatial-C64 | hybrid-SDS-SH80 | spatial-SDS-SH80 | timed cases | C64 / hybrid | C64 / control '
             '| control / hybrid | control / hybrid, registration | control / hybrid, search after start 1 |', '|' + '---|' * 12]
    for name in ('deepfluoro', 'femur', 'pooled'):
        c = out[name]
        lines.append(f"| {name} | {c['n_cases']} | {c['n_starts']} | " + ' | '.join(str(c['success'][arm]) for arm in ARMS)
                     + f" | {c['n_timed_cases']}/{c['n_cases']} | " + ' | '.join(show(c['speedup'][k]) for k in columns) + ' |')
    lines += ['', 'Success: starts with final mTRE below 2 mm; a start that raised counts as a failure. Timed cases: cases whose '
              'every start completed in all three arms; ratios and medians use only those. Ratios are median (range) of per-case '
              'time(numerator arm) / time(denominator arm) as named, from the profiled process wall clock (process start to exit); '
              'registration = the registration stage only; search after start 1 = the spectral search and screen stages of '
              'starts 2-4, where the two SDS arms differ only in renderer and compilation is done. In-process ratios are in summary.json.',
              '', f'Excluded cases ({len(excluded)}): ' + ('; '.join(f"{k}: {v['status']}" for k, v in excluded.items()) or 'none')]
    (a.out / 'report.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)
    w = sub.add_parser('worker')
    w.add_argument('--case-id', required=True)
    w.add_argument('--arm', choices=(*ARMS, exp67.MATCHED), required=True)
    w.add_argument('--data-root', type=Path, required=True)
    w.add_argument('--output', type=Path, required=True)
    w.add_argument('--smoke', action='store_true', help='the first start only, with the full protocol')
    r = sub.add_parser('run')
    r.add_argument('--case-id', action='append', help='default: the whole cohort')
    r.add_argument('--data-root', type=Path, required=True)
    r.add_argument('--output', type=Path, required=True)
    r.add_argument('--cache-root', type=Path, required=True, help='cold compilation caches, one empty folder per arm')
    r.add_argument('--smoke', action='store_true')
    r.add_argument('--gpu-index', type=int, default=0)
    r.add_argument('--deadline-s', type=float, help='start no case after this many seconds')
    g = sub.add_parser('aggregate')
    g.add_argument('--results', type=Path, nargs='+', required=True, help='case folders, each with complete.json')
    g.add_argument('--source-sha256', required=True, help="the launch's source archive digest (launch-status.json)")
    g.add_argument('--out', type=Path, required=True)
    a = p.parse_args(argv)
    if a.command == 'worker' and a.case_id not in (exp67.study_cases(exp67.active_study()) if exp67.active_study() else cases()):
        p.error('case outside the cohort of this experiment')
    dict(worker=worker, run=run, aggregate=aggregate)[a.command](a)


if __name__ == '__main__':
    main()
