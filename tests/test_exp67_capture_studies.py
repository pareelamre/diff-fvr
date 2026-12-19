"""Behavior locks for exp67: archived protocols kept, planned starts and boxes, the frozen roster, fail-closed cases and
the payload. CPU only: synthetic worker results stand in for GPU runs; no CT, image or GPU is touched."""
import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from experiments import exp67_capture_studies as m

CASES = {'views': 'femur_subject02_04-17', 'range': 'femur_subject02_06-17', 'vessel-range': 'subject02'}
_protocols = {}


def protocol_of(study):
    if study not in _protocols:
        _protocols[study] = m.study_protocol(study)
    return _protocols[study]


def results(study, mtre=1.0, smoke=False):
    """The arms of one case as the workers write them, without the GPU."""
    case_id = CASES[study]
    P, identity = protocol_of(study)
    case = m.load_study_case(study, case_id)
    out = {}
    for arm in m.STUDIES[study]['arms']:
        rows = []
        for tier, init in m.arm_starts(P, arm, smoke):
            start = m.view_case(case_id)[1][tier]['init_mtre_mm'] if study == 'views' else 30.0
            delta = m.expected_delta(study, case, P, tier, init)
            box = list(m.candidate_box(P, arm, tier)) if arm in m.SPATIAL_ARMS else None
            rows.append({'candidate_box': box, 'tier': tier, 'init_idx': init, 'initial_delta': delta, 'status': 'complete', 'final_mtre_mm': mtre,
                         'initial_mtre_mm' if study == 'vessel-range' else 'init_mtre_mm': start})
        out[arm] = dict(arm=arm, rows=rows, protocol_sha256=identity, source_archive_sha256='archive', input_sha256={'ct': 'a'}, gpu_uuid='G',
                        software={'torch': '2'}, smoke=smoke, **({'subject': case_id} if study == 'vessel-range' else {'case': case}))
    return out


class ProtocolTests(unittest.TestCase):
    def test_archived_protocols_are_unchanged_without_a_study(self):
        from experiments import exp66_bone_pipeline as bone, vessel_pipeline_run as vessel
        off = dict(DFVR_EXP67='', DFVR_EXP66_XVR='0')
        with mock.patch.dict(os.environ, off, DFVR_EXP66_CAPTURE='1', DFVR_VESSEL_CAPTURE='1'):
            P = bone.exp54_protocol()
            self.assertEqual(bone.protocol_identity(P), 'e78d8dc6a12c385f99be17938e0d8a3de3c4b63e5636aa042e26c06a81a85874')
            self.assertEqual(vessel.protocol_identity(vessel.registration_protocol()),
                             '1170eea9ada92a252a3176cd13d78fc6b2450a55db49a2f15b1750b08edcbfc2')
            for arm in bone.ARMS:  # the worker's start list and box are the old ones
                self.assertEqual(m.arm_starts(P, arm), bone.planned_starts(P, False))
            self.assertEqual([m.candidate_box(P, 'spatial-C64', t[0]) for t in P['tiers']], [(*t[3:], t[0] == 'bounded') for t in P['tiers']])

    def test_a_study_changes_only_starts_and_boxes(self):
        from experiments.exp54_success_levers import protocol
        base = protocol(False)
        for study in m.STUDIES:
            P, identity = protocol_of(study)
            same = {k: v for k, v in P.items() if k not in ('tiers', 'inits_per_tier', 'exp67', 'sha256')}
            self.assertEqual(same, {k: v for k, v in base.items() if k in same})
            self.assertEqual(set(base) - set(same), {'tiers', 'inits_per_tier', 'sha256'})
        self.assertEqual(len({protocol_of(s)[1] for s in m.STUDIES}), 3)

    def test_use_study_restores_the_environment(self):
        with mock.patch.dict(os.environ, DFVR_EXP67=''):
            with self.assertRaises(KeyError), m.use_study('range'):
                self.assertEqual(m.active_study(), 'range')
                raise KeyError
            self.assertIsNone(m.active_study())
        with mock.patch.dict(os.environ, DFVR_EXP67='typo'), self.assertRaises(ValueError):
            m.active_study()

    def test_the_far_tier_repeats_the_sweeps_starts(self):
        from experiments.exp66_bone_pipeline import start_seeds
        case = m.load_study_case('range', CASES['range'])
        config = protocol_of('range')[0]['exp67']
        with mock.patch.dict(os.environ, DFVR_EXP66_CAPTURE='1', DFVR_EXP67=''):
            sweep = [start_seeds(case, 3, i) for i in range(2)]
        self.assertEqual(sweep, [start_seeds(case, 0, i, config) for i in range(2)])
        seeds = {start_seeds(case, t, i, config)['start'] for t in range(3) for i in range(4)}
        self.assertEqual(len(seeds), 12)

    def test_planned_starts_and_boxes(self):
        P = protocol_of('range')[0]
        self.assertEqual([len(m.arm_starts(P, a)) for a in (m.HYBRID, m.MATCHED)], [12, 12])
        V = protocol_of('vessel-range')[0]
        self.assertEqual([len(m.arm_starts(V, a)) for a in (m.HYBRID, m.MATCHED)], [6, 2])
        self.assertEqual(len(m.arm_starts(V, m.HYBRID, smoke=True)), 1)
        for tier, rot, trans in m.TIERS:  # the wide tier's margin over the perturbation
            deg, mm, keep = m.candidate_box(P, m.MATCHED, tier)
            self.assertTrue(keep and abs(deg - math.degrees(rot) - 4.5) < 0.5 and mm == trans + 4)
        W = protocol_of('views')[0]
        self.assertEqual(m.candidate_box(W, m.SPATIAL, 'native'), (16.0, 22.0, False))
        self.assertEqual(m.candidate_box(W, m.MATCHED, 'fourier'), (16.0, 100.0, True))
        with self.assertRaises(ValueError):
            m.candidate_box(W, m.MATCHED, 'far')
        self.assertEqual(m.planned_counts()['vessel-range'], {'ljubljana': {m.HYBRID: 54, m.MATCHED: 18}})

    def test_reference_update_inverts_the_searchs_exponential(self):
        import torch
        from experiments.exp32_reviewer_rebuttal_gpu import _se3_exp
        theta = [0.3, -0.2, 0.25, 20.0, -30.0, 10.0]
        update = m.reference_update(_se3_exp(torch.tensor([theta], dtype=torch.float64))[0].numpy())
        for got, want in zip(update, [math.degrees(x) for x in theta[:3]] + theta[3:]):
            self.assertAlmostEqual(got, want)


class RosterTests(unittest.TestCase):
    def test_every_exp65_view_once_with_the_planned_partner(self):
        from experiments.coverage import FLAGGED, case_seed
        r = m.roster()
        firsts = [(c['dataset'], c['subject'], c['views'][0]) for c in r['cases']]
        self.assertEqual((len(firsts), len(set(firsts))), (91, 91))
        expected = json.loads((m.ROOT / 'docs/plans/2026-12-07-exp64-roster.json').read_text(encoding='utf-8'))['patients']
        self.assertEqual(sorted(firsts), sorted((*k.split('/'), v) for k, p in expected.items() for v in p['views']))
        for c in r['cases']:
            axes = r['axes'][f"{c['dataset']}/{c['subject']}"]
            flagged = FLAGGED.get(c['subject'], ()) if c['dataset'] == 'deepfluoro' else ()
            second, angle, rule = m.partner(c['views'][0], axes, c['dataset'], flagged)
            self.assertEqual((second, rule), (c['views'][1], c['rule']))
            self.assertAlmostEqual(angle, c['angle_deg'])
            self.assertEqual(c['seed'], case_seed(c['dataset'], c['subject'], c['views']))
            self.assertEqual(set(c['starts']), {'native', 'fourier'})
            self.assertTrue(all(s['view'] == c['views'][0] for s in c['starts'].values()))

    def test_partner_rules(self):
        def axis(deg):
            return [math.cos(math.radians(deg)), math.sin(math.radians(deg)), 0.0]
        axes = {'a': axis(0), 'b': axis(30), 'c': axis(62), 'd': axis(90), 'e': axis(0.5)}
        self.assertEqual(m.partner('a', axes, 'femur')[0], 'd')
        self.assertEqual(m.partner('a', axes, 'deepfluoro')[0], 'c')  # two thirds of 90 degrees
        self.assertEqual(m.partner('a', axes, 'deepfluoro', excluded={'c'})[0], 'b')  # 30 and 90 tie: the lower name


class CaseTests(unittest.TestCase):
    def test_valid_cases_give_one_row_per_start(self):
        for study, starts in (('views', 2), ('range', 12), ('vessel-range', 6)):
            rows = m.validate_case(study, CASES[study], results(study), 'archive')
            self.assertEqual(len(rows), starts)
            self.assertTrue(all(r['arms'][m.HYBRID]['success'] for r in rows))
        self.assertEqual([len(r['arms']) for r in rows], [2, 2, 1, 1, 1, 1])  # vessels: the spatial arm on the far tier only

    def test_rejects_results_that_are_not_the_planned_ones(self):
        def change(study, fn):
            value = copy.deepcopy(results(study))
            fn(value)
            with self.assertRaises((ValueError, KeyError)):
                m.validate_case(study, CASES[study], value, 'archive')
        change('range', lambda v: v.pop(m.MATCHED))
        change('range', lambda v: v[m.MATCHED]['rows'].pop())
        change('range', lambda v: v[m.MATCHED].update(gpu_uuid='other'))
        change('range', lambda v: v[m.MATCHED].update(protocol_sha256='other'))
        change('range', lambda v: v[m.MATCHED].update(source_archive_sha256='other'))
        change('range', lambda v: v[m.HYBRID]['rows'][0].update(final_mtre_mm=float('nan')))
        change('range', lambda v: v[m.HYBRID]['rows'][0].update(initial_delta=[[0.0] * 6]))
        change('range', lambda v: [v[a]['rows'][0].update(initial_delta=[[0.0] * 6]) for a in v])  # equal, but not the seed's start
        change('range', lambda v: v[m.MATCHED]['rows'][0].update(candidate_box=[16.0, 22.0, False]))
        change('views', lambda v: [v[a]['rows'][0].update(init_mtre_mm=1.0) for a in v])  # not the archived prediction

        def move(v):  # another pose with the archived initial mTRE
            for a in v:
                v[a]['rows'][0]['initial_delta'][0][0][3] += 0.01
        change('views', move)
        change('vessel-range', lambda v: [v[a].update(subject='subject03') for a in v])

    def test_a_start_that_raised_is_a_failure(self):
        value = results('range')
        value[m.HYBRID]['rows'][3].update(status='failed', final_mtre_mm=None, error='x')
        rows = m.validate_case('range', CASES['range'], value, 'archive')
        d = m.describe(rows)['arms']
        self.assertEqual((d[m.HYBRID]['n'], d[m.HYBRID]['success']), (12, 11))
        self.assertEqual((d[m.MATCHED]['hybrid_gained'], d[m.MATCHED]['hybrid_lost']), (0, 1))

    def test_summary_pairs_each_arm_with_the_hybrid(self):
        value = results('views')
        for r in value[m.SPATIAL]['rows']:
            r['final_mtre_mm'] = 2.0  # not below 2 mm
        rows = m.validate_case('views', CASES['views'], value, 'archive')
        s = m.summarise(rows)['views']['femur']
        self.assertEqual(s['all']['arms'][m.SPATIAL]['hybrid_gained'], 2)
        self.assertEqual(sum(b['n'] for b in s['all']['arms'][m.HYBRID]['by_init_mtre']), 2)
        self.assertIn('xvr-single-view', s['native']['arms'])
        far = m.validate_case('range', CASES['range'], results('range'), 'archive')
        sweep = {(CASES['range'], 1): True, (CASES['range'], 2): False}
        self.assertEqual(m.summarise(far, sweep)['range']['sweep_repeat'], dict(n=2, agree=1))
        part = m.summarise(far)['range']['femur']
        self.assertEqual((part['all']['n'], part['new_starts']['n']), (12, 10))
        self.assertEqual(part['all']['arms'][m.MATCHED]['reference_in_box'], dict(n=12, success=12, success_outside=0))

    def test_box_coverage_stated_in_the_plan(self):
        for dataset, box, inside in (('deepfluoro', 22, 55), ('deepfluoro', 100, 104), ('femur', 22, 24), ('femur', 100, 54)):
            updates = [[abs(x) for x in s['reference_update']] for c in m.roster()['cases'] if c['dataset'] == dataset for s in c['starts'].values()]
            self.assertEqual(sum(max(u[:3]) <= 16 and max(u[3:]) <= box for u in updates), inside)
        for study in ('range', 'vessel-range'):
            P, _ = protocol_of(study)
            for case_id in m.study_cases(study):
                case = m.load_study_case(study, case_id)
                for tier, init in m.arm_starts(P, m.HYBRID):
                    u = [abs(x) for x in m.start_update(study, case, tier, m.expected_delta(study, case, P, tier, init))]
                    self.assertTrue(max(u[:3]) <= m.TIER_BOXES[tier][0] and max(u[3:]) <= m.TIER_BOXES[tier][1])


class RunTests(unittest.TestCase):
    def run_case(self, study, tmp, mutate=None, smoke=False):
        values = results(study, smoke=smoke)
        if mutate:
            mutate(values)
        calls = []

        def profile(cmd, output, **kw):
            calls.append((cmd, kw))
            kw['result_path'].parent.mkdir()
            kw['result_path'].write_text(json.dumps(values[cmd[cmd.index('--arm') + 1]]))
            return dict(status='ok', returncode=0, result_sha256=hashlib.sha256(kw['result_path'].read_bytes()).hexdigest())
        a = argparse.Namespace(study=study, case_id=CASES[study], data_root=Path(tmp) / 'data', output=Path(tmp) / 'full',
                               cache_root=Path(tmp) / 'lane', gpu_index=1, smoke=smoke)
        with mock.patch.dict(os.environ, DFVR_SOURCE_SHA256='archive'), mock.patch('experiments.process_resources.run_profiled', side_effect=profile):
            try:
                m.run(a)
                stopped = False
            except SystemExit:
                stopped = True
        return json.loads((a.output / study / a.case_id / 'complete.json').read_text()), calls, stopped

    def test_each_arm_runs_on_the_lanes_gpu_in_the_study(self):
        for study, module in (('views', 'experiments.exp66_bone_pipeline'), ('vessel-range', 'experiments.vessel_pipeline_run')):
            with tempfile.TemporaryDirectory() as tmp:
                record, calls, stopped = self.run_case(study, tmp)
                self.assertEqual((record['status'], stopped, len(calls)), ('complete', False, len(m.STUDIES[study]['arms'])))
                for cmd, kw in calls:
                    self.assertIn(module, cmd)
                    self.assertEqual((kw['gpu_index'], kw['env']['CUDA_VISIBLE_DEVICES'], kw['env']['DFVR_EXP67']), (1, '1', study))
                rows, missing = m.load_results(Path(tmp), 'archive')
                self.assertEqual((len(rows) > 0, missing), (True, []))

    def test_invalid_cases_and_raised_smoke_starts_stop(self):
        with tempfile.TemporaryDirectory() as tmp:
            record, _, stopped = self.run_case('range', tmp, lambda v: v[m.MATCHED].update(gpu_uuid='other'))
            self.assertEqual((record['status'], stopped), ('invalid', True))
            self.assertEqual(len(m.load_results(Path(tmp), 'archive')[1]), 1)

        def raised(v):
            v[m.HYBRID]['rows'][0].update(status='failed', final_mtre_mm=None, error='x')
        with tempfile.TemporaryDirectory() as tmp:
            self.assertTrue(self.run_case('range', tmp, raised, smoke=True)[2])

    def test_aggregate_lists_what_did_not_run_and_refuses_repeats(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'launch'
            self.run_case('range', root)
            self.run_case('vessel-range', root)
            (root / 'launch-status.json').write_text(json.dumps(dict(archive_sha256='archive')))
            a = argparse.Namespace(results=[root], sweep=None, out=Path(tmp) / 'summary.json')
            m.aggregate(a)
            out = json.loads(a.out.read_text())
            self.assertEqual((len(out['rows']), len(out['missing'])), (12 + 6, 91 + 10 + 8))
            self.assertEqual({x['status'] for x in out['missing']}, {'not_run'})
            self.assertEqual(out['summary']['vessel-range']['ljubljana']['far-60']['arms'].keys(), {m.HYBRID})
            with self.assertRaises(ValueError):
                m.aggregate(argparse.Namespace(results=[root, root], sweep=None, out=Path(tmp) / 'again.json'))


class PayloadTests(unittest.TestCase):
    def test_launch_covers_every_case_and_the_catalog_has_its_inputs(self):
        from experiments.remote_exp67 import plan_launch
        tasks, smoke, inputs = plan_launch(['views', 'range', 'vessel-range'])
        self.assertEqual(len(tasks), 91 + 11 + 9)
        self.assertEqual([s for s, _ in smoke], ['views', 'views', 'range', 'range', 'vessel-range'])
        catalog = {e['path'] for e in json.loads((m.ROOT / 'outputs/coverage-20261130/acquisition-v4/catalog.json').read_text())['files']}
        self.assertLessEqual(set(inputs), catalog)
        with self.assertRaises(ValueError):
            plan_launch(['views', 'views'])

    def test_payload_holds_source_text_only(self):
        from experiments.remote_exp67 import BODY, build
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'kernel'
            receipt = build(out, 'someone', 'exp67-test', ['range'], allow_dirty=True)
            meta = json.loads((out / 'kernel-metadata.json').read_text())
            self.assertTrue(meta['is_private'] and not meta['dataset_sources'])
            self.assertEqual(receipt['reserve_s'], {'range': 7200})
            self.assertLess((out / 'exp67-test.py').stat().st_size, 1_000_000)
        self.assertLess(BODY.index("stage('smoke'"), BODY.index("stage('full'"))
        self.assertNotIn('import torch\n', BODY)


if __name__ == '__main__':
    unittest.main()
