"""Behavior locks for exp66: cohort, arms and starts, fail-closed validation, the run loop and aggregation.
CPU only: synthetic worker results stand in for GPU runs; no CT, image or GPU is touched."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

DELTAS = {('bounded', 1): [[0.01, 0, 0, 1, 0, 0]], ('bounded', 2): [[0.02, 0, 0, 2, 0, 0]],
          ('wide', 1): [[0.03, 0, 0, 3, 0, 0]], ('wide', 2): [[0.04, 0, 0, 4, 0, 0]]}


def result(arm, case_id='femur_subject01_04-19', pipeline=100., registration=60., mtre=(1., 3., 1.5, 5.), smoke=False,
           gpu='GPU-1', source='archive', status='complete', search=0.):
    """A worker result.json as exp66's worker writes it, without the GPU."""
    from experiments.exp52_refinement_budget import load_case
    from experiments.exp54_success_levers import protocol
    from experiments.exp66_bone_pipeline import SCHEMA, planned_starts, protocol_identity, start_seeds
    P = protocol(False)
    case = load_case(case_id.split('_', 1)[0], case_id)
    tiers = [tier[0] for tier in P['tiers']]
    rows = [dict(case_id=case_id, arm=arm, tier=t, init_idx=i, seeds=start_seeds(case, tiers.index(t), i - 1), initial_delta=DELTAS[(t, i)],
                 status='complete', final_mtre_mm=m, final_edge_loss=0.5, stage_times=dict(spectral_candidate_search_s=search, screen_s=search))
            for (t, i), m in zip(planned_starts(P, smoke), mtre)]
    return dict(schema=SCHEMA, case=case, arm=arm, smoke=smoke, rows=rows,
                stages=dict(imports_and_cuda_context=5., loading_preprocessing_spatial_setup=10., registration=registration),
                pipeline_s=pipeline, protocol_sha256=protocol_identity(P), source_archive_sha256=source,
                input_sha256={'volume.nii.gz': 'v'}, gpu_uuid=gpu, gpu_name='Tesla T4', software=dict(torch='2.x'), status=status)


# arm: (profiled process wall clock, in-process pipeline, registration stage, search stages of one start)
TIMES = {'spatial-C64': (300., 160., 150., 0.), 'hybrid-SDS-SH80': (100., 80., 60., 10.), 'spatial-SDS-SH80': (200., 128., 150., 40.)}


def arms(**changes):
    out = {}
    for arm, (wall, pipeline, registration, search) in TIMES.items():
        value = result(arm, pipeline=pipeline, registration=registration, search=search, **changes)
        value['worker_wall_s'] = wall
        out[arm] = value
    return out


def write_case(root, case_id, gpu='GPU-1', mtre=None, failed_start=False):
    """One case folder as run() leaves it: complete.json, per-arm result.json and the profiled record."""
    from experiments.exp66_bone_pipeline import SCHEMA, arm_order, cases, protocol_identity, validate_case
    from experiments.exp54_success_levers import protocol
    folder = root / case_id
    results, attempts = {}, []
    for arm, (wall, pipeline, registration, search) in TIMES.items():
        value = result(arm, case_id=case_id, pipeline=pipeline, registration=registration, search=search, gpu=gpu,
                       **({'mtre': mtre[arm]} if mtre else {}))
        if failed_start and arm == 'hybrid-SDS-SH80':
            value['rows'][0].update(status='failed', final_mtre_mm=None)
            value['status'] = 'completed_with_failures'
        (folder / arm).mkdir(parents=True)
        path = folder / arm / 'result.json'
        path.write_text(json.dumps(value), encoding='utf-8')
        telemetry = dict(status='ok', returncode=0, worker_wall_s=wall, result_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                         gpu_identity=dict(uuid=gpu))
        attempts.append(dict(arm=arm, status='complete', telemetry=telemetry))
        results[arm] = dict(value, worker_wall_s=wall)
    pair = validate_case(results, protocol_identity(protocol(False)))
    order = arm_order(cases().index(case_id))
    (folder / 'complete.json').write_text(json.dumps(dict(schema=SCHEMA, case_id=case_id, order=list(order), smoke=False,
                                                          attempts=attempts, status='complete', case=pair)), encoding='utf-8')
    return folder


class Plan(unittest.TestCase):
    def test_the_cohort_is_the_embc_bone_cohort(self):
        from experiments.exp66_bone_pipeline import cases
        dfviews = json.loads(Path('docs/evidence/2026-12-02-dfviews.json').read_text(encoding='utf-8'))
        pelvis = [c['id'] for c in dfviews['deepfluoro_extra_views']['cases']]
        self.assertEqual(cases(), pelvis + ['femur_subject01_04-19', 'femur_subject02_06-17', 'femur_subject03_09-20',
                                            'femur_subject04_08-21', 'femur_subject05_09-24'])
        self.assertEqual(len(pelvis), 6)

    def test_arm_order_is_a_latin_square(self):
        from experiments.exp66_bone_pipeline import ARMS, arm_order
        square = [arm_order(i) for i in range(3)]
        for position in range(3):
            self.assertEqual(sorted(order[position] for order in square), sorted(ARMS))
        self.assertEqual(arm_order(3), arm_order(0))

    def test_arms_start_from_exp54s_protocol_and_starts(self):
        from experiments.exp54_success_levers import protocol
        from experiments.exp66_bone_pipeline import EXP54_PROTOCOL_SHA256, planned_starts
        P = protocol(False)
        self.assertEqual(P['sha256'], EXP54_PROTOCOL_SHA256)  # the protocol exp54 recorded
        self.assertEqual(planned_starts(P, False), [('bounded', 1), ('bounded', 2), ('wide', 1), ('wide', 2)])
        self.assertEqual(planned_starts(P, True), [('bounded', 1)])

    def test_runs_exp54s_sources(self):
        from experiments import exp66_bone_pipeline as m
        m.exp54_protocol()  # the sources as they stand are the ones exp54 recorded
        with mock.patch.dict(m.EXP54_SOURCES, {'experiments/success_search.py': '0' * 64}), self.assertRaisesRegex(ValueError, 'success_search'):
            m.exp54_protocol()

    def test_starts_and_candidates_are_exp54s(self):
        """Digests of the 44 starts and candidate sets exp54 recorded for the 11 cases (bone-exp54 trials.jsonl:
        initial_delta as float32, candidate_sha256), in cohort order."""
        import numpy as np
        import torch
        from experiments.exp32_reviewer_rebuttal_gpu import _sample_multistart_theta
        from experiments.exp52_refinement_budget import load_case
        from experiments.exp66_bone_pipeline import cases, exp54_protocol, start_seeds
        P = exp54_protocol()
        deltas, candidates = [], []
        for case_id in cases():
            case = load_case(case_id.split('_', 1)[0], case_id)
            for ti, (tier, rlim, tlim, sr, st) in enumerate(P['tiers']):
                for ii in range(P['inits_per_tier']):
                    seed = start_seeds(case, ti, ii)
                    rng = np.random.default_rng(seed['start'])
                    delta = np.concatenate([rng.uniform(-rlim, rlim, (1, 3)), rng.uniform(-tlim, tlim, (1, 3))], axis=1)
                    deltas.append(torch.tensor(delta, dtype=torch.float32).tolist())
                    theta = _sample_multistart_theta(P['candidates'], torch.device('cpu'), seed['candidates'], sr, st, keep_zero=tier == 'bounded')
                    candidates.append(hashlib.sha256(theta.numpy().tobytes()).hexdigest())
        self.assertEqual(hashlib.sha256(json.dumps(deltas).encode()).hexdigest(), 'e97d3e38fa22738cec55f24ea5f084e6047067677dfff6f5ca325dba72826645')
        self.assertEqual(hashlib.sha256(json.dumps(candidates).encode()).hexdigest(), '656d92a1947ea3e6695c81c052496a9032b9d8078b628d4dd34c9983156401ea')

    def test_every_input_the_worker_reads_is_in_the_catalog(self):
        from experiments.exp52_refinement_budget import load_case
        from experiments.exp66_bone_pipeline import cases, input_names
        catalog = {e['path'] for e in json.loads(Path('outputs/coverage-20261130/acquisition-v4/catalog.json').read_text())['files']}
        roster = {c['id']: c for c in json.loads(Path('outputs/coverage-20261130/acquisition-v4/roster.json').read_text())['cases']}
        for case_id in cases():
            case = load_case(case_id.split('_', 1)[0], case_id)
            self.assertEqual(case, roster[case_id])  # the payload fetches by the roster, the worker reads by load_case
            self.assertLessEqual({f"{case['dataset']}/{case['subject']}/{n}" for n in input_names(case)}, catalog)
            self.assertEqual(len(input_names(case)), 6)

    def test_worker_refuses_a_case_outside_the_cohort(self):
        from experiments.exp66_bone_pipeline import main
        with self.assertRaises(SystemExit), mock.patch('sys.stderr'):
            main(['worker', '--case-id', 'deepfluoro_subject01_000-001', '--arm', 'spatial-C64', '--data-root', 'x', '--output', 'y'])


class CaseValidation(unittest.TestCase):
    def expected(self):
        from experiments.exp54_success_levers import protocol
        from experiments.exp66_bone_pipeline import protocol_identity
        return protocol_identity(protocol(False))

    def test_ratios_and_successes_of_one_case(self):
        from experiments.exp66_bone_pipeline import validate_case
        case = validate_case(arms(), self.expected())
        self.assertTrue(case['timing_eligible'])
        self.assertEqual(case['speedup'], dict(hybrid_vs_spatial=3.0, control_vs_spatial=1.5, renderer=2.0,  # process wall clock
                                               hybrid_vs_spatial_in_process=2.0, control_vs_spatial_in_process=1.25, renderer_in_process=1.6,
                                               renderer_registration=2.5, renderer_search_warm=4.0))
        self.assertEqual(case['gpu_uuid'], 'GPU-1')
        self.assertEqual(case['arms']['hybrid-SDS-SH80']['success'], [True, False, True, False])
        self.assertEqual(case['arms']['spatial-C64']['setup_s'], 15.0)

    def test_rejects_arms_that_differ(self):
        from experiments.exp66_bone_pipeline import validate_case
        expected = self.expected()
        for name, edit in (('start pose', lambda r: r['spatial-SDS-SH80']['rows'][2].update(initial_delta=[[9, 9, 9, 9, 9, 9]])),
                           ('gpu', lambda r: r['spatial-C64'].update(gpu_uuid='GPU-2')),
                           ('inputs', lambda r: r['hybrid-SDS-SH80'].update(input_sha256={'volume.nii.gz': 'w'})),
                           ('source', lambda r: r['hybrid-SDS-SH80'].update(source_archive_sha256='other')),
                           ('protocol', lambda r: r['spatial-C64'].update(protocol_sha256='other')),
                           ('missing start', lambda r: r['spatial-C64']['rows'].pop()),
                           ('missing arm', lambda r: r.pop('spatial-SDS-SH80')),
                           ('smoke', lambda r: r['spatial-C64'].update(smoke=True)),
                           ('seeds', lambda r: r['spatial-C64']['rows'][1]['seeds'].update(start=1)),
                           ('nonfinite loss', lambda r: r['hybrid-SDS-SH80']['rows'][0].update(final_edge_loss=float('nan'))),
                           ('no mtre', lambda r: r['hybrid-SDS-SH80']['rows'][0].update(final_mtre_mm=None)),
                           ('arm status', lambda r: r['spatial-C64'].update(status='completed_with_failures')),
                           ('start status', lambda r: r['spatial-C64']['rows'][0].update(status='skipped'))):
            results = arms()
            edit(results)
            with self.subTest(name), self.assertRaises(ValueError):
                validate_case(results, expected)

    def test_a_failed_start_stays_in_the_denominator(self):
        from experiments.exp66_bone_pipeline import validate_case
        results = arms()
        results['hybrid-SDS-SH80']['rows'][0].update(status='failed', final_mtre_mm=None)
        results['hybrid-SDS-SH80']['status'] = 'completed_with_failures'
        case = validate_case(results, self.expected())
        self.assertEqual(case['arms']['hybrid-SDS-SH80']['success'], [False, False, True, False])
        self.assertFalse(case['timing_eligible'])
        self.assertIsNone(case['speedup'])  # a start that raised did not run its whole pipeline

    def test_worker_record_must_match_its_resource_record(self):
        from experiments.exp66_bone_pipeline import check_arm
        expected = self.expected()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'result.json'
            value = result('spatial-C64')
            path.write_text(json.dumps(value))
            good = dict(status='ok', returncode=0, result_sha256=hashlib.sha256(path.read_bytes()).hexdigest(), gpu_identity=dict(uuid='GPU-1'))
            check_arm(value, good, path, expected, 'archive')
            for name, telemetry, source in (('digest', dict(good, result_sha256='0'), 'archive'), ('source', good, 'other'),
                                            ('gpu', dict(good, gpu_identity=dict(uuid='GPU-9')), 'archive'),
                                            ('status', dict(good, status='invalid'), 'archive'), ('no source', good, None)):
                with self.subTest(name), self.assertRaises(ValueError):
                    check_arm(value, telemetry, path, expected, source)


class Run(unittest.TestCase):
    def args(self, tmp, **changes):
        a = dict(case_id=['femur_subject01_04-19'], data_root=Path(tmp) / 'data', output=Path(tmp) / 'out', cache_root=Path(tmp) / 'caches',
                 smoke=False, gpu_index=0, deadline_s=None)
        a.update(changes)
        return argparse.Namespace(**a)

    def fake_profiled(self, launched, fail_arm=None):
        def run_profiled(cmd, output, *, result_path, env, **kw):
            from experiments.allocator_training_protocol import CACHES
            arm, case_id = cmd[cmd.index('--arm') + 1], cmd[cmd.index('--case-id') + 1]
            for key in CACHES:  # cold, empty and outside the results
                self.assertEqual(os.listdir(env[key]), [])
                self.assertNotIn(str(Path(cmd[cmd.index('--output') + 1]).parents[1]), env[key])
            launched.append(arm)
            Path(result_path).parent.mkdir(parents=True)
            value = result(arm, case_id=case_id, smoke='--smoke' in cmd)
            if arm == fail_arm:
                value['rows'][0].update(status='failed', final_mtre_mm=None)
                value['status'] = 'completed_with_failures'
            Path(result_path).write_text(json.dumps(value))
            Path(output).write_text('{}')
            return dict(status='ok', returncode=0, worker_wall_s=50., gpu_identity=dict(uuid='GPU-1'),
                        result_sha256=hashlib.sha256(Path(result_path).read_bytes()).hexdigest())
        return run_profiled

    def test_runs_each_arm_cold_and_validates_the_case(self):
        from experiments.exp66_bone_pipeline import arm_order, cases, run
        launched = []
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(os.environ, DFVR_SOURCE_SHA256='archive'), \
                mock.patch('experiments.process_resources.run_profiled', self.fake_profiled(launched)):
            run(self.args(tmp, smoke=True))
            record = json.loads((Path(tmp) / 'out' / 'femur_subject01_04-19' / 'complete.json').read_text())
            self.assertFalse((Path(tmp) / 'out' / 'femur_subject01_04-19' / 'caches').exists())
        self.assertEqual(launched, list(arm_order(cases().index('femur_subject01_04-19'))))
        self.assertEqual((record['status'], record['smoke'], record['case']['starts']), ('complete', True, [['bounded', 1]]))

    def test_a_smoke_start_that_raises_stops_the_launch(self):
        from experiments.exp66_bone_pipeline import run
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(os.environ, DFVR_SOURCE_SHA256='archive'), \
                mock.patch('experiments.process_resources.run_profiled', self.fake_profiled([], fail_arm='spatial-SDS-SH80')):
            with self.assertRaises(SystemExit):
                run(self.args(tmp, smoke=True))
            record = json.loads((Path(tmp) / 'out' / 'femur_subject01_04-19' / 'complete.json').read_text())
        self.assertEqual((record['status'], record['case']['timing_eligible']), ('complete', False))

    def test_refuses_without_source_digest_or_outside_the_cohort(self):
        from experiments.exp66_bone_pipeline import run
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.dict(os.environ, {}, clear=True), self.assertRaisesRegex(ValueError, 'DFVR_SOURCE_SHA256'):
                run(self.args(tmp))
            with mock.patch.dict(os.environ, DFVR_SOURCE_SHA256='archive'), self.assertRaisesRegex(ValueError, 'cohort'):
                run(self.args(tmp, case_id=['femur_subject09_01-02']))

    def test_a_failed_arm_or_a_late_case_is_recorded_not_dropped(self):
        from experiments.exp66_bone_pipeline import run

        def broken(cmd, output, **kw):
            Path(output).write_text('{}')
            return dict(status='invalid', returncode=1, error='worker crashed')
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(os.environ, DFVR_SOURCE_SHA256='archive'):
            with mock.patch('experiments.process_resources.run_profiled', broken), self.assertRaises(SystemExit):
                run(self.args(tmp))
            record = json.loads((Path(tmp) / 'out' / 'femur_subject01_04-19' / 'complete.json').read_text())
            self.assertEqual(record['status'], 'incomplete')
            self.assertEqual([a['status'] for a in record['attempts']], ['failed'] * 3)
            with self.assertRaises(SystemExit) as stop:
                run(self.args(tmp, output=Path(tmp) / 'late', deadline_s=1e-9))
            self.assertIn('femur_subject01_04-19', str(stop.exception))
            self.assertFalse((Path(tmp) / 'late' / 'femur_subject01_04-19').exists())


class Aggregate(unittest.TestCase):
    def aggregate(self, folders, out, source='archive'):
        from experiments.exp66_bone_pipeline import aggregate
        aggregate(argparse.Namespace(results=folders, out=out, source_sha256=source))
        return json.loads((out / 'summary.json').read_text()), (out / 'report.md').read_text()

    def test_summarises_the_whole_cohort(self):
        from experiments.exp66_bone_pipeline import ARMS, cases
        mtre = {'spatial-C64': (1., 3., 1.5, 5.), 'hybrid-SDS-SH80': (1., 1., 3., 5.), 'spatial-SDS-SH80': (3., 1., 1., 1.)}
        with tempfile.TemporaryDirectory() as tmp:
            summary, report = self.aggregate([write_case(Path(tmp) / 'runs', c, mtre=mtre) for c in cases()], Path(tmp) / 'final')
        pooled = summary['pooled']
        self.assertEqual((pooled['n_cases'], pooled['n_starts'], summary['femur']['n_starts']), (11, 44, 20))
        self.assertEqual(pooled['success'], {'spatial-C64': 22, 'hybrid-SDS-SH80': 22, 'spatial-SDS-SH80': 33})
        self.assertEqual(pooled['paired']['hybrid_vs_spatial'], dict(gained=11, lost=11))
        self.assertEqual((pooled['speedup']['renderer']['median'], pooled['speedup']['renderer_in_process']['median']), (2.0, 1.6))
        self.assertEqual(pooled['median_wall_s'], {'spatial-C64': 300., 'hybrid-SDS-SH80': 100., 'spatial-SDS-SH80': 200.})
        self.assertEqual(set(pooled['median_pipeline_s']), set(ARMS))
        self.assertEqual((pooled['n_timed_cases'], pooled['gpu_uuid'], summary['excluded']), (11, 'GPU-1', {}))
        self.assertIn('| pooled | 11 | 44 |', report)
        self.assertIn('time(numerator arm) / time(denominator arm)', report)
        self.assertIn('Excluded cases (0): none', report)

    def test_a_failed_start_counts_as_a_failure_and_its_case_leaves_the_timing(self):
        from experiments.exp66_bone_pipeline import cases
        with tempfile.TemporaryDirectory() as tmp:
            summary = self.aggregate([write_case(Path(tmp) / 'runs', c, failed_start=i == 0) for i, c in enumerate(cases())],
                                     Path(tmp) / 'final')[0]
        self.assertEqual((summary['pooled']['n_cases'], summary['pooled']['n_timed_cases'], summary['deepfluoro']['n_timed_cases']), (11, 10, 5))
        self.assertEqual(summary['pooled']['success']['hybrid-SDS-SH80'], 21)  # 11 x 2 successes, minus the start that raised
        self.assertEqual(len(summary['pooled']['speedup']['renderer']['values']), 10)
        self.assertIsNone(summary['per_case'][0]['speedup'])

    def test_lists_cases_without_three_valid_arms_and_leaves_them_out(self):
        from experiments.exp66_bone_pipeline import SCHEMA, cases
        with tempfile.TemporaryDirectory() as tmp:
            folders = [write_case(Path(tmp) / 'runs', c) for c in cases()[:2]]
            broken = Path(tmp) / 'runs' / cases()[2]
            broken.mkdir()
            (broken / 'complete.json').write_text(json.dumps(dict(schema=SCHEMA, case_id=cases()[2], smoke=False, status='incomplete',
                                                                  attempts=[dict(arm='spatial-C64', status='failed', error='OSError: x')])))
            summary, report = self.aggregate(folders + [broken], Path(tmp) / 'final')
        self.assertEqual((summary['pooled']['n_cases'], summary['femur']['n_cases'], summary['femur']['speedup']['renderer']), (2, 0, None))
        self.assertEqual(summary['excluded'][cases()[2]]['status'], 'incomplete')
        self.assertEqual(summary['excluded'][cases()[2]]['arms'], {'spatial-C64': 'OSError: x'})
        self.assertEqual(sorted(k for k, v in summary['excluded'].items() if v['status'] == 'not_run'), sorted(cases()[3:]))
        self.assertIn('Excluded cases (9)', report)

    def test_refuses_mixed_gpus_another_source_or_a_repeated_case(self):
        from experiments.exp66_bone_pipeline import cases
        with tempfile.TemporaryDirectory() as tmp:
            mixed = [write_case(Path(tmp) / 'mixed', c, gpu='GPU-2' if i == 3 else 'GPU-1') for i, c in enumerate(cases())]
            with self.assertRaisesRegex(ValueError, 'more than one GPU'):  # two T4s are still two GPUs
                self.aggregate(mixed, Path(tmp) / 'a')
            folders = [write_case(Path(tmp) / 'runs', c) for c in cases()]
            with self.assertRaisesRegex(ValueError, 'source'):
                self.aggregate(folders, Path(tmp) / 'b', source='other')
            with self.assertRaisesRegex(ValueError, 'twice'):
                self.aggregate(folders + folders[:1], Path(tmp) / 'c')


class Payload(unittest.TestCase):
    def test_payload_carries_the_driver_and_runs_smoke_before_the_cohort(self):
        from experiments.remote_exp66 import BODY, build
        with tempfile.TemporaryDirectory() as tmp:
            receipt = build(Path(tmp) / 'out', user='someone', slug='dfvr-exp66-t4', session_limit_s=43200, allow_dirty=True)
            code = (Path(tmp) / 'out' / 'dfvr-exp66-t4.py').read_text()
        meta = json.loads(json.loads(code.split('\n', 3)[2].removeprefix('META=json.loads(').removesuffix(')')))
        for name in ('experiments/exp66_bone_pipeline.py', 'experiments/exp54_success_levers.py', 'docs/plans/2026-12-15-exp66-bone-pipeline.md',
                     'docs/evidence/2026-12-02-dfviews.json', 'tests/test_exp66_bone_pipeline.py'):
            self.assertIn(name, meta['files'])
        self.assertEqual(meta['smoke'], ['femur_subject01_04-19', 'deepfluoro_subject01_009-069'])  # both loaders before the cohort
        self.assertEqual(receipt['archive_sha256'], meta['archive_sha256'])
        cohort = BODY[BODY.rindex("for case in META['cases']:"):]  # the cohort loop, after the input fetch
        self.assertLess(BODY.index("exp66('smoke'"), BODY.index(cohort))  # smoke first, cohort after
        self.assertLess(cohort.index('may_start('), cohort.index("exp66('full'"))  # every case checks the session time
        self.assertEqual([line for line in BODY.splitlines() if line.strip().startswith('assert ')], [])
        self.assertIn("input_names(roster[case])", BODY)  # fetches exactly what the worker reads
        self.assertIn("for x in ('--case-id', c)", BODY)  # every smoke case, one cold process per arm each
        self.assertIn("commit_archive(root, META['files']", BODY)  # never `git add -A`: the controller's own imports leave .pyc files
        self.assertNotIn("'add', '-A'", BODY)
        controller = [line.strip() for line in BODY.splitlines()]  # torch runs only in child processes (the GPU gate, the workers)
        self.assertFalse([line for line in controller if line.startswith(('import torch', 'from torch'))])  # NVML rejects shared GPUs

    def test_rejects_out_of_plan_settings(self):
        from experiments.remote_exp66 import build
        for changes in (dict(slug='Bad Slug'), dict(session_limit_s=50000), dict(session_limit_s=3600)):
            args = dict(user='someone', slug='dfvr-exp66-t4', session_limit_s=43200, allow_dirty=True)
            args.update(changes)
            with self.subTest(changes), tempfile.TemporaryDirectory() as tmp, self.assertRaises(ValueError):
                build(Path(tmp) / 'out', **args)


if __name__ == '__main__':
    unittest.main()
