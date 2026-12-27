"""exp74 step 1: the frozen starts, the three search sizes, the chain and the plan's conditions, on made-up results."""
import argparse
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock
import zipfile

import numpy as np
import torch

from experiments import exp66_bone_pipeline as exp66, exp67_capture_studies as exp67, exp72_learning_ideas as exp72, exp74_short_search as exp74, remote_exp74
from experiments.refinement_policies import parse_schedule
from experiments.spectral_search import rotation_grid

CASES = exp74.planned()
MAIN = [i for i, c in CASES.items() if (c['dataset'], c['subject']) != exp72.BORDERLINE]
SECONDS = dict(full=10.0, slim=3.0, quick=2.0)


def row(name, case, final, seconds, loss=0.2, status='complete'):
    done = dict(final_mtre_mm=final, final_edge_loss=loss, stage_times=dict(a=seconds / 2, b=seconds / 2)) if status == 'complete' else dict(final_mtre_mm=None)
    return dict(tier=name, init_mtre_mm=9.0, initial_delta=[case['starts'][name]['initial_pose']], status=status, **done)


def results(final=50.0, seconds=SECONDS, first=100.0):
    """Every planned start with one result; the first start of a process is slow, as compilation makes it."""
    return {i: {s: {n: row(n, c, final, first if k == 0 else seconds[s]) for k, n in enumerate(exp74.start_names(c, s))} for s in exp74.TURNS} for i, c in CASES.items()}


def solve(r, ids, search, name, final=1.0, **kw):
    for i in ids:
        r[i][search][name] = row(name, CASES[i], final, SECONDS[search], **kw)


def passing(taught=49, control_quick=44, control_slim=44, control_full=54):
    r = results()
    for n, search, name in ((taught, 'quick', 'taught'), (control_quick, 'quick', 'control'), (control_slim, 'slim', 'control'), (control_full, 'full', 'control')):
        solve(r, MAIN[:n], search, name)
    return r


class Starts(unittest.TestCase):
    def test_the_plan_s_pairs_and_starts(self):
        archived = {c['id']: {k: v for k, v in c.items() if k != 'starts'} for c in json.loads((exp74.ROOT / exp67.ROSTER).read_text(encoding='utf-8'))['cases']}
        self.assertEqual((len(CASES), len(MAIN), sum(i.startswith('deepfluoro') for i in MAIN)), (59, 54, 36))
        self.assertEqual({(c['dataset'], c['subject']) for c in CASES.values()}, set(exp72.PATIENTS))
        registered = {}
        for k, (i, c) in enumerate(CASES.items()):
            names = list(c['starts'])
            self.assertEqual({k: v for k, v in c.items() if k != 'starts'}, archived[i])
            self.assertEqual(names[:2], ['taught', 'control'] if k % 2 == 0 else ['control', 'taught'])
            others = {n.removeprefix('registered-') for n in names[2:]}
            self.assertTrue(all(n.startswith('registered-') for n in names[2:]))
            self.assertNotIn(c['views'][0], others)  # an X-ray that taught is never tested
            registered.setdefault((c['dataset'], c['subject']), others)
            self.assertEqual(registered[c['dataset'], c['subject']], others)
            self.assertTrue(all(s['view'] == c['views'][0] and s['init_mtre_mm'] > 0 for s in c['starts'].values()))
        self.assertEqual(sum(map(len, registered.values())), 32)
        # the turns that the plan lists as known
        beyond = {n: sum(exp74.turn(CASES[i]['starts'][n]) > 7.5 for i in MAIN) for n in ('control', 'taught')}
        self.assertEqual(beyond, dict(control=11, taught=3))

    @unittest.skipUnless((exp74.ROOT / exp74.NETWORKS).is_file(), 'exp72 archive not packed')
    def test_the_frozen_starts_are_the_archived_predictions(self):
        with zipfile.ZipFile(exp74.ROOT / exp74.NETWORKS) as z:
            for c in CASES.values():
                found, view = json.loads(z.read(f"full/patient/{c['dataset']}-{c['subject']}/adapt/adapt.json")), c['views'][0]
                want = {n: found['arms'][arm]['views'][view]['pose'] for n, arm in (('taught', 'adapted'), ('control', 'control'))}
                want.update({f'registered-{v}': s['pose'] for v, s in found['labels'].items()})
                self.assertEqual({n: s['initial_pose'] for n, s in c['starts'].items()}, want)
                self.assertNotIn(view, found['labels'])

    def freeze(self, folder, shift=0.0):
        """`freeze_starts` on two made-up X-rays of one patient; X-ray 03 taught."""
        def pose(x):
            m = np.eye(4)
            m[0, 3] = x
            return m.tolist()
        case = dict(dataset='femur', subject='subject02', angle_deg=1.0, rule='r', seed=1)
        roster = dict(cases=[dict(case, id=f'femur_subject02_{v}-09', views=[v, '09'], starts={}) for v in ('01', '02', '03')])
        found = dict(labels={'03': dict(pose=pose(30.0), mtre_mm=0.1)}, arms={arm: dict(views={v: dict(pose=pose(x), mtre_mm=x + shift) for v in ('01', '02')})
                                                                           for arm, x in (('adapted', 5.0), ('control', 20.0))})
        (folder / 'femur/subject02/xrays').mkdir(parents=True)
        torch.save(torch.tensor([[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]]), folder / 'femur/subject02/fiducials.pt')
        for v in ('01', '02'):
            torch.save(dict(pose=torch.eye(4)[None]), folder / f'femur/subject02/xrays/{v}.pt')
        with zipfile.ZipFile(folder / 'a.zip', 'w') as z:
            z.writestr('full/patient/femur-subject02/adapt/adapt.json', json.dumps(found))
        with mock.patch.object(exp72, 'PATIENTS', (('femur', 'subject02'),)), mock.patch.object(exp72, 'read_json', lambda path: roster):
            return exp74.freeze_starts(folder / 'a.zip', folder)

    def test_freezing_measures_every_start_against_the_reference(self):
        with tempfile.TemporaryDirectory() as t:
            cases = self.freeze(Path(t))['cases']
        self.assertEqual([(c['id'][-5:], list(c['starts'])) for c in cases], [('01-09', ['taught', 'control', 'registered-03']), ('02-09', ['control', 'taught', 'registered-03'])])
        self.assertEqual({n: round(s['init_mtre_mm'], 6) for n, s in cases[0]['starts'].items()}, {'taught': 5.0, 'control': 20.0, 'registered-03': 30.0})
        self.assertAlmostEqual(cases[0]['starts']['registered-03']['reference_update'][3], -30.0)

    def test_a_start_that_does_not_measure_as_archived_is_refused(self):
        with tempfile.TemporaryDirectory() as t, self.assertRaises(ValueError):
            self.freeze(Path(t), shift=0.05)


class Search(unittest.TestCase):
    def setUp(self):
        with exp67.use_study('views'):
            self.P = exp66.exp54_protocol()

    def test_only_the_planned_sizes_change(self):
        same = ('tiers', 'sha256')
        full, slim, quick = (exp74.sized(self.P, s, ['taught', 'control']) for s in ('full', 'slim', 'quick'))
        self.assertEqual({k: v for k, v in full.items() if k not in same}, {k: v for k, v in self.P.items() if k not in same})
        self.assertEqual((full['candidates'], full['screen_pool'], full['polish']['schedule'], full['sds']['rotation_deg']), (64, 8, [(8, 20), (4, 20), (2, 40)], 15.0))
        for P, turn in ((slim, 15.0), (quick, 5.0)):
            self.assertEqual({k for k in P if P[k] != self.P[k]} - set(same), {'candidates', 'screen_pool', 'polish'} | ({'sds'} if turn == 5.0 else set()))
            self.assertEqual((P['candidates'], P['screen_pool'], P['polish']['survivors'], P['polish']['schedule']), (8, 2, 2, [(2, 40), (1, 40)]))
            self.assertEqual(P['sds'], dict(self.P['sds'], rotation_deg=turn))
            self.assertEqual(sum(steps for _, steps in parse_schedule(P['polish']['schedule'], P['polish']['survivors'])), 80)
        self.assertEqual([len(rotation_grid(P['sds']['rotation_deg'], P['sds']['step_deg'])) for P in (full, slim, quick)], [343, 343, 27])
        self.assertEqual(len({P['sha256'] for P in (self.P, full, slim, quick)}), 4)

    def test_the_worker_gets_the_frozen_starts_and_the_size(self):
        case, seen = CASES[MAIN[0]], {}

        def worker(a):
            P = exp66.exp54_protocol()
            seen[a.case_id] = (P, exp67.arm_starts(P, a.arm), exp67.view_case(a.case_id), a)
        for search in exp74.TURNS:
            with mock.patch.dict('os.environ'), mock.patch.object(exp66, 'worker', worker), mock.patch.object(exp66, 'exp54_protocol', exp66.exp54_protocol):
                exp74.search(argparse.Namespace(case_id=case['id'], search=search, data_root=Path('d'), output=Path('o')))
            P, starts, given, a = seen[case['id']]
            self.assertEqual(starts, [(n, 1) for n in exp74.start_names(case, search)])
            self.assertEqual(given, ({k: v for k, v in case.items() if k != 'starts'}, case['starts']))
            self.assertEqual((a.arm, a.smoke, P['sds']['rotation_deg']), (exp67.HYBRID, False, dict(full=15.0, slim=15.0, quick=5.0)[search]))
            self.assertEqual(json.loads(json.dumps(P)), exp74.expected_protocol(case, search))

    def test_only_slim_starts_from_registered_x_rays(self):
        for c in CASES.values():
            self.assertEqual(exp74.start_names(c, 'slim'), list(c['starts']))
            self.assertEqual([exp74.start_names(c, s) for s in ('full', 'quick')], [list(c['starts'])[:2]] * 2)


class Chain(unittest.TestCase):
    def run_chain(self, smoke, fail=None, pair=MAIN[0]):
        calls = []

        def child(args, command, output, *extra, module):
            calls.append((command, output.name, args.smoke, module, extra))
            return int(output.name == fail)
        with tempfile.TemporaryDirectory() as t, mock.patch.object(exp72, 'child', child):
            args = argparse.Namespace(study='short', case_id=pair, smoke=smoke, output=Path(t), data_root=Path(t), gpu_index=0, cache_root=Path(t))
            try:
                exp74.run(args)
                stopped = False
            except SystemExit:
                stopped = True
            return calls, stopped, json.loads((Path(t) / 'short' / pair / 'complete.json').read_text())

    def test_one_pair_is_three_processes(self):
        order = ('full', 'slim', 'quick')
        for smoke, k in ((True, 0), (False, 0), (False, 1), (False, 2), (False, 3)):
            pair = list(CASES)[k]
            calls, stopped, done = self.run_chain(smoke, pair=pair)
            turned = order[k % 3:] + order[:k % 3]  # every search is first, second and third equally often
            self.assertEqual([(c[0], c[1], c[4]) for c in calls], [('search', s, ('--case-id', pair, '--search', s)) for s in turned])
            self.assertEqual({(c[2], c[3]) for c in calls}, {(False, exp74.MODULE)})  # the small run is not a shortened search
            self.assertEqual((stopped, done['smoke'], done['codes']), (False, smoke, dict(full=0, slim=0, quick=0)))

    def test_a_failed_search_is_an_error_but_the_others_still_run(self):
        calls, stopped, done = self.run_chain(False, 'full')
        self.assertEqual((len(calls), stopped, done['codes']['full']), (3, True, 1))


class Conditions(unittest.TestCase):
    def test_each_condition_decides_alone(self):
        out = exp74.judge(passing())
        self.assertEqual((out['step2'], out['conditions']), (True, dict(enough=True, over_control_quick=True, over_control_slim=True, half_the_time=True)))
        for change, name in ((dict(taught=48, control_quick=43, control_slim=43), 'enough'), (dict(control_quick=45), 'over_control_quick'), (dict(control_slim=45), 'over_control_slim')):
            out = exp74.judge(passing(**change))
            self.assertEqual((out['step2'], [k for k, ok in out['conditions'].items() if not ok]), (False, [name]))
        for seconds, ok in ((5.0, True), (5.01, False)):
            r = passing()
            for i in MAIN:
                for n in exp74.ARMS:
                    r[i]['quick'][n]['stage_times'] = dict(a=seconds)
            self.assertEqual(exp74.judge(r)['step2'], ok)

    def test_the_first_start_of_a_process_is_not_timed(self):
        out = exp74.judge(results(first=1000.0))
        self.assertEqual((out['seconds'], out['timed_pairs']), (dict(SECONDS), dict(full=54, slim=54, quick=54, registered=54)))
        r = results()
        for i in MAIN:  # a failed second start leaves no time
            second = exp74.start_names(CASES[i], 'quick')[1]
            r[i]['quick'][second] = row(second, CASES[i], None, 0, status='failed')
        with self.assertRaises(ValueError):
            exp74.judge(r)

    def test_subject04_is_apart(self):
        r = results()
        apart = [i for i in CASES if i not in MAIN]
        solve(r, apart, 'quick', 'taught')
        out = exp74.judge(r)
        self.assertEqual((out['main']['taught-quick'], out['borderline']['taught-quick'], out['borderline']['n'], out['main']['n']), (0, 5, 5, 54))

    def test_success_is_strictly_below_two_mm(self):
        out = exp74.judge(results(2.0))
        self.assertEqual((out['main']['taught-quick'], out['main']['registered-slim']), (0, 0))

    def test_the_image_decides_among_the_registered_x_rays(self):
        r, i = results(), MAIN[0]
        names = exp74.start_names(CASES[i], 'slim')[2:]
        solve(r, [i], 'slim', names[0], 1.0, loss=0.15)
        solve(r, [i], 'slim', names[1], 60.0, loss=0.10)
        out = exp74.judge(r)
        self.assertEqual((out['main']['registered-slim'], out['main']['registered-any']), (0, 1))
        solve(r, [i], 'slim', names[1], 60.0, loss=0.18)
        self.assertEqual(exp74.judge(r)['main']['registered-slim'], 1)
        solve(r, [i], 'slim', 'taught', 60.0, loss=0.01)  # a network's result is never a registered one
        self.assertEqual(exp74.judge(r)['main']['registered-slim'], 1)

    def test_all_registered_searches_count_towards_the_time(self):
        four = sum(len(CASES[i]['starts']) == 6 for i in MAIN) > len(MAIN) / 2
        self.assertEqual(exp74.judge(results())['registered_seconds'], SECONDS['slim'] * (4 if four else 2))

    def test_a_failed_search_leaves_no_time_and_is_counted(self):
        r = results()
        for i in MAIN[:40]:  # these pairs would otherwise look faster, not slower
            name = exp74.start_names(CASES[i], 'slim')[2]
            r[i]['slim'][name] = row(name, CASES[i], None, 0, status='failed')
        second = exp74.start_names(CASES[MAIN[0]], 'full')[1]
        r[MAIN[0]]['full'][second] = row(second, CASES[MAIN[0]], None, 0, status='failed')
        out = exp74.judge(r)
        self.assertEqual(out['timed_pairs'], dict(full=53, slim=54, quick=54, registered=14))
        self.assertIn(out['registered_seconds'], (6.0, 9.0, 12.0))
        for i in MAIN:
            name = exp74.start_names(CASES[i], 'slim')[2]
            r[i]['slim'][name] = row(name, CASES[i], None, 0, status='failed')
        self.assertIsNone(exp74.judge(r)['registered_seconds'])

    def test_other_groups_than_the_plan_s_are_refused(self):
        swapped = {i: dict(c, dataset='femur', subject='subject02') if i == MAIN[0] else c for i, c in CASES.items()}
        with mock.patch.object(exp74, 'planned', lambda: swapped), self.assertRaises(ValueError):
            exp74.judge(results())

    def test_the_second_result_needs_as_many_pairs_in_half_the_time(self):
        for quick, slim, want in ((52, 51, ['quick']), (51, 52, ['slim']), (54, 54, ['slim', 'quick']), (10, 10, [])):
            out = exp74.judge(passing(control_quick=quick, control_slim=slim, control_full=54))
            self.assertEqual(out['shorter_without_teaching'], want)
        r = passing(control_quick=54, control_slim=54)
        for i in MAIN:
            for n in exp74.ARMS:
                r[i]['slim'][n]['stage_times'] = dict(a=5.5)
        self.assertEqual(exp74.judge(r)['shorter_without_teaching'], ['quick'])

    def test_missing_or_extra_results_are_refused(self):
        for change in (lambda r: r.pop(MAIN[0]), lambda r: r[MAIN[0]].pop('slim'), lambda r: r[MAIN[0]]['full'].pop('taught'), lambda r: r.update(other=r[MAIN[0]]),
                       lambda r: r[MAIN[0]]['quick'].update(extra=r[MAIN[0]]['quick']['taught'])):
            r = results()
            change(r)
            with self.assertRaises(ValueError):
                exp74.judge(r)


class Aggregate(unittest.TestCase):
    def archive(self, path, change=lambda name, value: value, twice=False):
        made = results(1.0)
        with zipfile.ZipFile(path, 'w') as z:
            for i, c in CASES.items():
                for s in exp74.TURNS:
                    value = dict(case={k: v for k, v in c.items() if k != 'starts'}, arm=exp67.HYBRID, smoke=False, protocol=exp74.expected_protocol(c, s), rows=list(made[i][s].values()),
                                 gpu_uuid='g', source_archive_sha256='x')
                    text = json.dumps(change((i, s), json.loads(json.dumps(value))))
                    for folder in ('full/short', *(['full/again'] if twice and (i, s) == (MAIN[1], 'quick') else [])):
                        z.writestr(f'{folder}/{i}/{s}/result.json', text)
            z.writestr('smoke/short/x/full/result.json', '{}')

    def test_from_the_archive_to_the_verdict(self):
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            self.archive(t / 'r.zip')
            out = exp74.aggregate(argparse.Namespace(results=t / 'r.zip', out=t / 'o.json', source_sha256='x'))
            self.assertEqual((out['main']['taught-quick'], out['step2'], out['gpus'], out['failed_starts'], len(out['rows'])), (54, False, 1, 0, 59))
            self.assertEqual(json.loads((t / 'o.json').read_text(encoding='utf-8'))['seconds'], SECONDS)
            self.assertEqual(sum(p['n'] for p in out['patients'].values()), 59)
            self.assertEqual(set(out['rows'][MAIN[0]]['quick']['taught']), {'start_mm', 'turn_deg', 'final_mm', 'loss', 's'})

    def test_a_repeated_result_is_refused(self):
        with tempfile.TemporaryDirectory() as t:
            self.archive(Path(t) / 'r.zip', twice=True)
            with self.assertRaises(ValueError):
                exp74.aggregate(argparse.Namespace(results=Path(t) / 'r.zip', out=Path(t) / 'o.json', source_sha256='x'))

    def test_results_of_another_source_are_refused(self):
        with tempfile.TemporaryDirectory() as t:
            self.archive(Path(t) / 'r.zip')
            with self.assertRaises(ValueError):
                exp74.aggregate(argparse.Namespace(results=Path(t) / 'r.zip', out=Path(t) / 'o.json', source_sha256='another'))

    def test_other_searches_starts_and_sources_are_refused(self):
        def moved(v):
            v['rows'][0]['initial_delta'][0][0][3] += 0.5

        def turned(v):
            v['rows'].reverse()
        changes = dict(protocol=lambda v: v['protocol']['sds'].update(rotation_deg=10.0), polish=lambda v: v['protocol']['polish'].update(survivors=4), arm=lambda v: v.update(arm='spatial-C64'),
                       smoke=lambda v: v.update(smoke=True), start=moved, order=turned, source=lambda v: v.update(source_archive_sha256='y'), case=lambda v: v['case'].update(views=['1', '2']))
        for name, edit in changes.items():
            def change(where, value, edit=edit):
                if where == (MAIN[1], 'quick'):
                    edit(value)
                return value
            with self.subTest(name), tempfile.TemporaryDirectory() as t:
                self.archive(Path(t) / 'r.zip', change)
                with self.assertRaises(ValueError):
                    exp74.aggregate(argparse.Namespace(results=Path(t) / 'r.zip', out=Path(t) / 'o.json', source_sha256='x'))


class Launch(unittest.TestCase):
    def test_the_payload_runs_every_pair_privately(self):
        self.assertNotIn('experiments.exp67_capture_studies', remote_exp74.BODY)
        self.assertIn(f"'{exp74.MODULE}', 'run'", remote_exp74.BODY)
        self.assertEqual([p for _, p in remote_exp74.tasks()], list(CASES))
        self.assertEqual({s for s, _ in remote_exp74.tasks()}, set(remote_exp74.RESERVE_S))
        self.assertTrue(set(remote_exp74.SMOKE) < set(CASES))
        self.assertEqual({CASES[p]['dataset'] for p in remote_exp74.SMOKE}, {'deepfluoro', 'femur'})
        for name in remote_exp74.EXTRAS:
            self.assertTrue((exp74.ROOT / name).is_file(), name)
            self.assertFalse(name.endswith(('.pt', '.pth', '.dcm', '.gz', '.png', '.zip')), name)

    def test_the_inputs_are_what_the_worker_reads(self):
        names = remote_exp74.inputs()
        self.assertEqual(set(names), {f"{c['dataset']}/{c['subject']}/{n}" for c in CASES.values() for n in exp66.input_names(c)})
        catalog = {f['path'] for f in json.loads((exp74.ROOT / 'outputs/coverage-20261130/acquisition-v4/catalog.json').read_text(encoding='utf-8'))['files']}
        self.assertLessEqual(set(names), catalog)


if __name__ == '__main__':
    unittest.main()
