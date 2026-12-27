"""exp75: the choice of the new X-rays, the starts, the order of the searches, the chain and the plan's rule, on made-up results."""
import argparse
from collections import Counter
from contextlib import nullcontext
import itertools
import json
import math
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock
import zipfile

import numpy as np
import torch

from experiments import exp66_bone_pipeline as exp66, exp67_capture_studies as exp67, exp72_learning_ideas as exp72, exp73_short_training as exp73
from experiments import exp75_new_xrays as exp75, remote_exp75

CASES = exp75.planned()
MAIN = [i for i, c in CASES.items() if c['subject'] != 'subject03']
SECONDS = {'full': 7.0, 'slim': 3.0, 'nanodrr-full': 27.0, 'nanodrr-slim': 7.0}


def row(name, final, seconds, start=9.0, status='complete'):
    done = dict(final_mtre_mm=final, final_edge_loss=0.2, stage_times=dict(a=seconds / 2, b=seconds / 2)) if status == 'complete' else dict(final_mtre_mm=None)
    return dict(tier=name, init_mtre_mm=start, initial_delta=[np.eye(4).tolist()], status=status, **done)


def results(final=1.0, seconds=SECONDS, first=100.0):
    """Every planned search solved; the first start of a process is slow, as compilation makes it."""
    return {i: {r: dict(rows={n: row(n, final, first if k == 0 else seconds[r]) for k, n in enumerate(exp75.start_names(i))}, cold_s=20.0 + seconds[r]) for r in exp75.run_names(i)} for i in CASES}


def end(r, ids, run, name, final, **kw):
    for i in ids:
        r[i][run]['rows'][name] = row(name, final, SECONDS[run], **kw)


class Pairs(unittest.TestCase):
    def test_the_plan_s_pairs(self):
        frozen = exp75.frozen()
        self.assertEqual({s: len(v) for s, v in frozen['unused'].items()}, dict(subject01=73, subject02=70, subject03=13, subject04=29, subject05=34, subject06=10))
        self.assertEqual(Counter(c['subject'] for c in CASES.values()), dict(subject01=35, subject02=35, subject03=5, subject04=29, subject05=34, subject06=10))
        self.assertEqual((len(CASES), len(frozen['cases']), len(MAIN)), (148, 148, 143))
        angles = sorted(CASES[i]['angle_deg'] for i in MAIN)
        self.assertEqual([round(angles[k], 1) for k in (0, 71, 142)], [14.8, 26.1, 38.4])
        for c in CASES.values():
            self.assertEqual(c['id'], f"deepfluoro_{c['subject']}_{'-'.join(c['views'])}")
            self.assertIn(c['views'][0], frozen['unused'][c['subject']])
            self.assertEqual(c['views'][1] in frozen['unused'][c['subject']], c['subject'] != 'subject03')
            self.assertNotEqual(*c['views'])
        uses = Counter((CASES[i]['subject'], CASES[i]['views'][1]) for i in MAIN)
        self.assertLessEqual(max(uses.values()), 4)
        self.assertEqual({c['views'][1] for c in CASES.values() if c['subject'] == 'subject03'}, {'016'})

    def test_no_x_ray_of_an_earlier_pair_is_called_new(self):
        used = {(c['subject'], v) for c in exp73.pairs() if c['dataset'] == 'deepfluoro' for v in c['views']}
        self.assertFalse(used & {(s, v) for s, views in exp75.frozen()['unused'].items() for v in views})
        for subject, views in exp75.frozen()['unused'].items():
            self.assertFalse(set(views) & exp72.excluded_views('deepfluoro', subject))

    def test_the_frozen_pairs_follow_the_rule(self):
        """Once more from the viewing directions that exp67 archived (subject01 is not among them)."""
        archived = json.loads((exp75.ROOT / exp67.ROSTER).read_text(encoding='utf-8'))['axes']
        for subject in ('subject02', 'subject04', 'subject05', 'subject06'):
            axes, mine = archived[f'deepfluoro/{subject}'], [c for c in CASES.values() if c['subject'] == subject]
            chosen = [c['views'][0] for c in mine]
            self.assertEqual(chosen, sorted(set(chosen)))
            target = 2 / 3 * max(exp67.separation(axes[a], axes[b]) for a, b in itertools.combinations(chosen, 2))
            uses = Counter()
            for c in mine:
                first, second = c['views']
                miss = {v: abs(exp67.separation(axes[first], axes[v]) - target) for v in chosen if v != first and uses[v] < 4}
                self.assertLessEqual(miss[second], min(miss.values()) + 1e-9)
                self.assertAlmostEqual(c['angle_deg'], exp67.separation(axes[first], axes[second]), places=6)
                uses[second] += 1
            again = exp75.second_views(exp75.spaced(exp75.frozen()['unused'][subject], len(chosen)), axes)  # and with the code that froze them
            self.assertEqual([list(p[:2]) for p in again], [c['views'] for c in mine])

    def test_the_first_x_rays_are_evenly_spaced(self):
        for subject, views in exp75.frozen()['unused'].items():
            places = [views.index(c['views'][0]) for c in CASES.values() if c['subject'] == subject]
            self.assertEqual((places[0], places[-1]), (0, len(views) - 1))
            steps = [b - a for a, b in zip(places, places[1:], strict=False)]
            self.assertLessEqual(max(steps) - min(steps), 1)

    def freeze(self, turn=1.0):
        """`freeze_pairs` on made-up cameras that turn by ``turn`` degrees from X-ray to X-ray."""
        def camera(path):
            angle = math.radians(int(path.stem) * turn)
            return dict(axis=[math.cos(angle), math.sin(angle), 0.0])
        names = [f'{k:03}' for k in range(0, 90, 2)]
        unused = {s: [v for v in names if v not in exp72.excluded_views('deepfluoro', s)] for s in ('subject02', 'subject03')}
        with tempfile.TemporaryDirectory() as t, mock.patch('experiments.coverage.load_camera', camera):
            for s in unused:
                folder = Path(t) / 'deepfluoro' / s / 'xrays'
                folder.mkdir(parents=True)
                for k in range(90):
                    (folder / f'{k:03}.pt').touch()
            return exp75.freeze_pairs(Path(t), unused), unused

    def test_freezing(self):
        found, unused = self.freeze()
        self.assertEqual(Counter(c['subject'] for c in found['cases']), dict(subject02=35, subject03=5))
        self.assertEqual(found['unused'], unused)
        mine = [c for c in found['cases'] if c['subject'] == 'subject02']
        self.assertTrue(all(set(c['views']) <= set(unused['subject02']) for c in mine))
        self.assertLessEqual(max(Counter(c['views'][1] for c in mine).values()), 4)
        self.assertEqual(found['nanodrr'], [mine[0]['id'], mine[17]['id']])  # none of the patient that is reported apart

    def test_a_flagged_x_ray_is_refused(self):
        with mock.patch.object(exp72, 'excluded_views', side_effect=lambda dataset, subject: {'004'}), self.assertRaises(ValueError):
            exp75.freeze_pairs(Path('nowhere'), dict(subject02=['002', '004']))

    def test_ten_pairs_run_with_nanodrr_too(self):
        chosen = exp75.frozen()['nanodrr']
        self.assertEqual((len(chosen), Counter(CASES[i]['subject'] for i in chosen)), (10, {s: 2 for s in ('subject01', 'subject02', 'subject04', 'subject05', 'subject06')}))
        for s in ('subject01', 'subject02', 'subject04', 'subject05', 'subject06'):
            mine = [i for i in CASES if CASES[i]['subject'] == s]
            self.assertEqual([i for i in chosen if i in mine], [mine[0], mine[len(mine) // 2]])

    def test_every_order_occurs_equally_often(self):
        orders = Counter((exp75.start_names(i)[0], exp75.run_names(i)[0]) for i in MAIN)
        self.assertEqual(set(orders), {(n, r) for n in ('trained', 'public') for r in ('full', 'slim')})
        self.assertLessEqual(max(orders.values()) - min(orders.values()), 3)
        for i in CASES:
            self.assertEqual(sorted(exp75.start_names(i)), ['public', 'trained'])
            self.assertEqual(sorted(exp75.run_names(i)), ['full', 'nanodrr-full', 'nanodrr-slim', 'slim'] if i in exp75.frozen()['nanodrr'] else ['full', 'slim'])
            self.assertEqual(sorted(exp75.run_names(i, everything=True)), ['full', 'nanodrr-full', 'nanodrr-slim', 'slim'])


class Starts(unittest.TestCase):
    def network(self, losses=lambda k: 1.0):
        """`network` with XVR, the network and the GPU replaced."""
        log = []

        class Fake:
            def __init__(self, args):
                self.dataset, self.subject = args.case_id.split('-')
                self.folder, self.module, self.density = args.data_root, None, None
                self.views = sorted(c['views'][0] for c in CASES.values() if c['subject'] == self.subject)

            def trainer(self, updates):
                log.append(('trainer', updates))
                made = SimpleNamespace(count=0)

                def step(k, _):
                    made.count += 1
                    return [dict(dgeo=losses(k))]
                made.step = step
                return made

            def predict(self, trainer, views):
                log.append(('predict', trainer.count, tuple(views)))
                pose = np.eye(4)
                pose[0, 3] = 1.0 if trainer.count else 30.0
                return {v: dict(pose=pose.tolist(), mtre_mm=float(pose[0, 3])) for v in views}
        with tempfile.TemporaryDirectory() as t, mock.patch.object(exp75, 'NewXrays', Fake), mock.patch.object(exp72, 'seed_all', lambda seed: log.append(('seed', seed))), \
                mock.patch('experiments.native_density_cache.density_patch', lambda *a: nullcontext()):
            (Path(t) / 'xrays').mkdir()
            for c in CASES.values():
                torch.save(dict(pose=torch.eye(4)[None]), Path(t) / f"xrays/{c['views'][0]}.pt")
            exp75.network(argparse.Namespace(case_id='deepfluoro-subject06', output=Path(t) / 'out', data_root=Path(t)))
            return log, json.loads((Path(t) / 'out/roster.json').read_text()), json.loads((Path(t) / 'out/network.json').read_text())

    def test_both_starts_of_every_pair(self):
        log, roster, record = self.network()
        views = tuple(c['views'][0] for c in CASES.values() if c['subject'] == 'subject06')
        self.assertEqual(log, [('seed', 20261227), ('trainer', 0), ('predict', 0, views), ('seed', 20261227), ('trainer', 500), ('predict', 500, views)])
        self.assertEqual([{k: v for k, v in c.items() if k != 'starts'} for c in roster['cases']], [c for c in CASES.values() if c['subject'] == 'subject06'])
        for c in roster['cases']:
            self.assertEqual(list(c['starts']), list(exp75.start_names(c['id'])))
            self.assertEqual({n: (s['view'], s['init_mtre_mm'], s['initial_pose'][0][3]) for n, s in c['starts'].items()},
                             dict(trained=(c['views'][0], 1.0, 1.0), public=(c['views'][0], 30.0, 30.0)))
            self.assertAlmostEqual(c['starts']['public']['reference_update'][3], -30.0)
        self.assertEqual((record['trained']['updates'], record['public']['updates'], record['patient']), (500, 0, 'deepfluoro-subject06'))

    def test_a_training_that_diverges_is_refused(self):
        with self.assertRaises(ValueError):  # even if it recovers
            self.network(lambda k: float('nan') if k == 3 else 1.0)

    def test_the_network_sees_only_the_first_x_rays(self):
        patient = object.__new__(exp75.NewXrays)
        patient.dataset, patient.subject, patient.folder = 'deepfluoro', 'subject04', Path('x')
        with mock.patch('experiments.learning_protocol.verify_development_inputs') as inputs, mock.patch('experiments.learning_protocol.verify_warp') as warp:
            views = patient.checked_views(Path('d'))
        self.assertEqual(views, [c['views'][0] for c in CASES.values() if c['subject'] == 'subject04'])
        inputs.assert_called_once_with(Path('d'), 'deepfluoro', 'subject04', views)
        warp.assert_called_once_with(Path('x/warp.txt'), 'deepfluoro', 'subject04')


def roster_of(subject, start=9.0):
    """What `network` writes for one patient, with made-up poses."""
    found = {n: {c['views'][0]: dict(pose=np.eye(4).tolist(), mtre_mm=start, update=[0.0] * 6) for c in CASES.values()} for n in exp75.STARTS}
    return exp75.roster([c for c in CASES.values() if c['subject'] == subject], found)


class Search(unittest.TestCase):
    def test_the_worker_gets_the_roster_the_size_and_the_renderer(self):
        case, want = CASES[MAIN[0]], {'full': (exp67.HYBRID, 64), 'slim': (exp67.HYBRID, 8), 'nanodrr-full': ('spatial-SDS-SH80', 64), 'nanodrr-slim': ('spatial-SDS-SH80', 8)}
        for run, (arm, candidates) in want.items():
            seen = {}

            def worker(a, seen=seen):
                P = exp66.exp54_protocol()
                seen.update(P=P, starts=exp67.arm_starts(P, a.arm), case=exp67.view_case(a.case_id), a=a)
            with tempfile.TemporaryDirectory() as t, mock.patch.dict('os.environ'), mock.patch.object(exp66, 'worker', worker), mock.patch.object(exp66, 'exp54_protocol', exp66.exp54_protocol):
                path = Path(t) / 'roster.json'
                path.write_text(json.dumps(roster_of('subject01')))
                exp75.search(argparse.Namespace(case_id=case['id'], run=run, roster=path, data_root=Path('d'), output=Path('o')))
            self.assertEqual((seen['a'].arm, seen['a'].smoke, seen['P']['candidates'], seen['P']['sds']['rotation_deg']), (arm, False, candidates, 15.0))
            self.assertEqual(seen['starts'], [(n, 1) for n in exp75.start_names(case['id'])])
            self.assertEqual(seen['case'][0], case)
            self.assertEqual(exp73.comparable(seen['P']), exp75.expected_protocol(run, exp75.start_names(case['id'])))


class Chain(unittest.TestCase):
    def run_chain(self, study, case_id, smoke=False, fail=None, times=9):
        """``fail``: the search whose first ``times`` processes stop with an error."""
        calls = []

        def child(args, command, output, *extra, module):
            calls.append((command, output.name, args.smoke, module, dict(zip(extra[::2], extra[1::2], strict=True)), output.parent.name))
            return int(output.name == fail and sum(c[1] == fail for c in calls) <= times)
        with tempfile.TemporaryDirectory() as t, mock.patch.object(exp72, 'child', child), mock.patch.object(exp72, 'fetch_shared') as fetched:
            args = argparse.Namespace(study=study, case_id=case_id, smoke=smoke, output=Path(t) / 'out', data_root=Path(t) / 'data', gpu_index=0, cache_root=Path(t))
            try:
                exp75.run(args)
                stopped = False
            except SystemExit:
                stopped = True
            return calls, stopped, fetched.called, json.loads((Path(t) / 'out' / study / case_id / 'complete.json').read_text()), Path(t)

    def test_a_network_task(self):
        for smoke in (True, False):
            calls, stopped, fetched, done, t = self.run_chain('network', 'deepfluoro-subject03', smoke)
            self.assertEqual([c[:4] for c in calls], [('network', 'network', False, exp75.MODULE)])  # the small run trains as long as the full one
            self.assertEqual((stopped, fetched, done['smoke']), (False, smoke, smoke))
            self.assertEqual(calls[0][4]['--shared'], t / 'exp75-shared')
        self.assertNotEqual(*(self.run_chain('network', 'deepfluoro-subject03', s)[0][0][4]['--private'].name for s in (True, False)))

    def test_a_pair_is_one_process_per_search_from_its_patient_s_network(self):
        for case_id in (MAIN[0], MAIN[1], MAIN[2], MAIN[60]):
            calls, stopped, _, _, t = self.run_chain('pair', case_id)
            self.assertEqual([(c[0], c[1], c[4]['--run']) for c in calls], [('search', r, r) for r in exp75.run_names(case_id)])
            self.assertEqual({(c[4]['--case-id'], c[4]['--roster']) for c in calls}, {(case_id, t / 'out/network' / f"deepfluoro-{CASES[case_id]['subject']}" / 'network/roster.json')})
            self.assertFalse(stopped)
        self.assertEqual(len(self.run_chain('pair', remote_exp75.SMOKE[1][1], smoke=True)[0]), 4)  # the small run includes NanoDRR

    def test_a_pair_with_a_stopped_process_runs_once_more(self):
        calls, stopped, _, done, _ = self.run_chain('pair', MAIN[0], fail='full', times=1)
        self.assertEqual([(c[1], c[5]) for c in calls], [(r, where) for where in (MAIN[0], 'again') for r in exp75.run_names(MAIN[0])])  # every search, not only the stopped one
        self.assertEqual((stopped, [a['full'] for a in done['attempts']]), (False, [1, 0]))
        self.assertEqual(len(self.run_chain('pair', MAIN[0])[3]['attempts']), 1)

    def test_a_process_that_stops_twice_is_an_error(self):
        calls, stopped, _, done, _ = self.run_chain('pair', MAIN[0], fail='full')
        self.assertEqual((len(calls), stopped, done['attempts']), (8, True, [{r: int(r == 'full') for r in exp75.run_names(MAIN[0])}] * 2))
        calls, stopped, _, done, _ = self.run_chain('network', 'deepfluoro-subject03', fail='network')
        self.assertEqual((len(calls), stopped), (1, True))  # a network is not repeated: nothing could be compared without it


class Rule(unittest.TestCase):
    def test_all_three_conditions_are_needed(self):
        out = exp75.judge(results())
        self.assertEqual({n: out['starts'][n]['passed'] for n in exp75.STARTS}, dict(trained=True, public=True))
        for name, other in (('trained', 'public'), ('public', 'trained')):
            for lost, solved, slim_s, failed in ((2, 143, 3.5, []), (3, 143, 3.5, ['few_lost']), (2, 124, 3.5, []), (2, 123, 3.5, ['full_solves']), (0, 143, 3.51, ['half_the_time'])):
                r = results()
                end(r, MAIN[:lost], 'slim', name, 5.0)
                for run in ('full', 'slim'):
                    end(r, MAIN[solved:], run, name, 5.0)
                for i in MAIN:
                    r[i]['slim']['rows'][name]['stage_times'] = dict(a=slim_s / 2, b=slim_s / 2)
                out = exp75.judge(r)
                self.assertEqual([k for k, ok in out['starts'][name]['conditions'].items() if not ok], failed)
                self.assertEqual((out['starts'][name]['passed'], out['starts'][other]['passed']), (not failed, True))

    def test_what_counts_as_lost(self):
        for full, slim, lost in ((1.0, 1.0, 0), (1.0, 2.0, 1), (1.99, 2.0, 1), (0.3, 0.8, 0), (0.3, 0.81, 1), (0.3, None, 1), (2.0, 9.0, 0), (None, 1.0, 0), (None, None, 0), (5.0, 1.0, 0), (1.5, 0.2, 0)):
            r = results()
            for run, final in (('full', full), ('slim', slim)):
                end(r, MAIN[:1], run, 'trained', final, status='complete' if final is not None else 'failed')
            self.assertEqual(exp75.judge(r)['starts']['trained']['main']['lost'], lost, (full, slim))

    def test_pairs_that_only_the_short_search_solves_do_not_make_up_for_lost_ones(self):
        r = results()
        end(r, MAIN[:3], 'slim', 'trained', 5.0)
        end(r, MAIN[3:9], 'full', 'trained', 5.0)
        out = exp75.judge(r)['starts']['trained']
        self.assertEqual((out['main'], out['passed']), (dict(n=143, full=137, slim=140, lost=3, only_slim=6), False))

    def test_subject03_is_apart(self):
        r = results()
        end(r, [i for i in CASES if i not in MAIN], 'slim', 'trained', 5.0)
        out = exp75.judge(r)['starts']['trained']
        self.assertEqual((out['apart'], out['main']['lost'], out['passed']), (dict(n=5, full=5, slim=0, lost=5, only_slim=0), 0, True))

    def test_the_time_is_that_of_the_second_start(self):
        out = exp75.judge(results(first=1000.0))
        for name in exp75.STARTS:
            self.assertEqual(out['starts'][name]['seconds'], dict(full=7.0, slim=3.0))
        self.assertEqual(sum(out['starts'][n]['timed_pairs'] for n in exp75.STARTS), 143)
        self.assertEqual(out['cold_seconds'], dict(full=27.0, slim=23.0))

    def test_nanodrr_is_compared_on_the_same_pairs(self):
        r = results()
        others = [i for i in MAIN if i not in exp75.frozen()['nanodrr']]
        for i in others:  # the pairs without NanoDRR have no part in the comparison
            for n in exp75.STARTS:
                r[i]['full']['rows'][n]['stage_times'] = dict(a=70.0)
        end(r, exp75.frozen()['nanodrr'][:4], 'nanodrr-slim', 'public', 5.0)
        out = exp75.judge(r)['nanodrr']
        self.assertEqual((out['n'], out['seconds']), (10, SECONDS))
        self.assertAlmostEqual(out['times_faster']['full'], 27 / 7)
        self.assertAlmostEqual(out['times_faster']['slim'], 7 / 3)
        self.assertEqual(out['solved']['nanodrr-slim'], dict(trained=10, public=6))

    def test_groups_by_patient_start_and_angle(self):
        r = results()
        for run, final in (('full', 1.0), ('slim', 5.0)):
            end(r, [i for i in MAIN if CASES[i]['subject'] == 'subject05'][:2], run, 'trained', final, start=70.0)
        out = exp75.judge(r)['starts']['trained']
        self.assertEqual((out['patients']['subject05']['lost'], out['patients']['subject06']['lost']), (2, 0))
        self.assertEqual({k: v['n'] for k, v in out['by_start_mm'].items()}, {'0-20': 141, '60-100': 2})
        self.assertEqual(sum(v['n'] for v in out['by_angle_deg'].values()), 143)
        self.assertEqual((out['lost_pairs'], len(out['ends_differ'])), (sorted([i for i in MAIN if CASES[i]['subject'] == 'subject05'][:2]), 2))
        self.assertEqual(out['patients_resampled']['draws'], 5 ** 5)
        self.assertTrue(2 / 143 < out['patients_resampled']['share'] < 2 / 34)  # wider than the whole group, narrower than the one patient

    def test_searches_that_end_apart_are_listed_even_if_none_is_lost(self):
        r = results()
        end(r, MAIN[:1], 'slim', 'trained', 0.4)
        end(r, MAIN[1:2], 'full', 'trained', 60.0)
        end(r, MAIN[2:3], 'full', 'trained', None, status='failed')
        out = exp75.judge(r)['starts']['trained']
        self.assertEqual((sorted(out['ends_differ']), out['main']['lost']), (sorted(MAIN[:3]), 0))

    def test_the_limit_behind_the_plan_s_numbers(self):
        self.assertLess(exp75.limit(2, 124), 0.05)
        self.assertGreater(exp75.limit(2, 123), 0.05)
        self.assertAlmostEqual(exp75.limit(0, 100), 1 - 0.05 ** 0.01, places=6)
        self.assertEqual(exp75.judge(results())['starts']['trained']['lost_share_limit'], exp75.limit(0, 143))

    def test_only_pairs_that_both_searches_completed_are_timed(self):
        r = results()
        mine = [i for i in MAIN if exp75.start_names(i)[1] == 'trained']
        for i in mine[:40]:  # `full` fails here, and `slim` is slow: these pairs would make `slim` look slow alone
            r[i]['full']['rows']['trained'] = row('trained', None, 0, status='failed')
            r[i]['slim']['rows']['trained']['stage_times'] = dict(a=30.0, b=30.0)
        out = exp75.judge(r)['starts']['trained']
        self.assertEqual((out['seconds'], out['timed_pairs']), (dict(full=7.0, slim=3.0), len(mine) - 40))

    def test_searches_that_all_fail_still_give_a_verdict(self):
        r = results()
        end(r, MAIN, 'full', 'trained', None, status='failed')
        end(r, exp75.frozen()['nanodrr'], 'nanodrr-slim', 'trained', None, status='failed')
        end(r, exp75.frozen()['nanodrr'], 'nanodrr-slim', 'public', None, status='failed')
        out = exp75.judge(r)
        self.assertEqual((out['starts']['trained']['passed'], out['starts']['trained']['conditions'], out['starts']['trained']['seconds']),
                         (False, dict(few_lost=True, full_solves=False, half_the_time=False), dict(full=None, slim=None)))
        self.assertEqual((out['nanodrr']['seconds']['nanodrr-slim'], out['nanodrr']['times_faster']['slim'], out['nanodrr']['solved']['nanodrr-slim']), (None, None, dict(trained=0, public=0)))
        self.assertAlmostEqual(out['nanodrr']['seconds']['nanodrr-full'], 27.0)

    def test_the_limits_belong_to_143_pairs(self):
        fewer = {i: c for i, c in CASES.items() if i != MAIN[-1]}
        r = results()
        r.pop(MAIN[-1])
        with mock.patch.object(exp75, 'planned', lambda: fewer), self.assertRaises(ValueError):
            exp75.judge(r)

    def test_missing_or_extra_results_are_refused(self):
        for change in (lambda r: r.pop(MAIN[0]), lambda r: r[MAIN[0]].pop('slim'), lambda r: r[MAIN[0]].pop('nanodrr-full'), lambda r: r[MAIN[1]]['full']['rows'].pop('public'),
                       lambda r: r.update(other=r[MAIN[0]]), lambda r: r[MAIN[1]].update({'nanodrr-full': r[MAIN[0]]['nanodrr-full']})):
            r = results()
            change(r)
            with self.assertRaises(ValueError):
                exp75.judge(r)


class Aggregate(unittest.TestCase):
    def archive(self, path, change=lambda where, value: value, codes=lambda i: [{r: 0 for r in exp75.run_names(i)}], twice=False):
        """``codes``: the exit codes of a pair's attempts. A process that stopped leaves no result."""
        made = results()
        with zipfile.ZipFile(path, 'w') as z:
            digests = {}
            for s in sorted({c['subject'] for c in CASES.values()}):
                text = json.dumps(change(('network', s), json.loads(json.dumps(roster_of(s)))))
                z.writestr(f'full/network/deepfluoro-{s}/network/roster.json', text)
                digests[s] = exp75.hashlib.sha256(text.encode()).hexdigest()
            for i, c in CASES.items():
                attempts = codes(i)
                for folder in ('full/pair', *(['full/more'] if twice and i == MAIN[1] else [])):
                    if attempts:
                        z.writestr(f'{folder}/{i}/complete.json', json.dumps(dict(case_id=i, attempts=attempts)))
                    for k, attempt in enumerate(attempts):
                        for r in (r for r, code in attempt.items() if not code):
                            P = json.loads(json.dumps(exp75.expected_protocol(r, exp75.start_names(i))))
                            P['exp67']['roster_sha256'], P['sha256'] = digests[c['subject']], 'depends on the roster'
                            value = dict(case=c, arm=exp75.RUNS[r][0], smoke=False, protocol=P, rows=list(made[i][r]['rows'].values()), gpu_uuid='g', source_archive_sha256='x', pipeline_s=120.0)
                            z.writestr(f"{folder}/{i}/{'again/' if k else ''}{r}/result.json", json.dumps(change((i, r), json.loads(json.dumps(value)))))
            z.writestr('smoke/pair/x/full/result.json', '{}')
            z.writestr('smoke/pair/x/complete.json', '{}')
            z.writestr('smoke/network/deepfluoro-subject03/network/roster.json', '{}')

    def read(self, t):
        return exp75.aggregate(argparse.Namespace(results=Path(t) / 'r.zip', out=Path(t) / 'o.json', source_sha256='x'))

    def test_from_the_archive_to_the_verdict(self):
        with tempfile.TemporaryDirectory() as t:
            self.archive(Path(t) / 'r.zip')
            out = self.read(t)
            self.assertEqual((out['starts']['trained']['passed'], out['gpus'], out['failed_starts'], len(out['rows'])), (True, 1, 0, 148))
            self.assertEqual(json.loads((Path(t) / 'o.json').read_text(encoding='utf-8'))['starts']['public']['main']['full'], 143)
            self.assertEqual(out['cold_seconds'], dict(full=113.0, slim=117.0))  # 120 s without the second start
            self.assertEqual(set(out['rows'][MAIN[0]]['nanodrr-slim']['trained']), {'start_mm', 'turn_deg', 'final_mm', 's'})

    def read_with(self, codes, change=lambda where, value: value):
        with tempfile.TemporaryDirectory() as t:
            self.archive(Path(t) / 'r.zip', change, codes)
            return self.read(t)

    def test_the_second_attempt_counts_after_a_stopped_process(self):
        def codes(i):
            good = {r: 0 for r in exp75.run_names(i)}
            return [dict(good, slim=1), good] if i == MAIN[1] else [good]
        seen = []

        def change(where, value):  # the first attempt's `full` ends elsewhere: it must not be mixed with the second attempt
            if where == (MAIN[1], 'full'):
                seen.append(where)
                if len(seen) == 1:
                    value['rows'][0]['final_mtre_mm'] = 50.0
            return value
        out = self.read_with(codes, change)
        self.assertEqual((len(seen), out['repeated'], out['stopped'], out['starts']['trained']['main']['full'], out['starts']['public']['main']['full']), (2, [MAIN[1]], {}, 143, 143))

    def test_a_process_that_stops_twice_is_unsolved_and_reported(self):
        def codes(i):
            good = {r: 0 for r in exp75.run_names(i)}
            return [dict(good, slim=1)] * 2 if i == MAIN[1] else [good]
        out = self.read_with(codes)
        self.assertEqual((out['stopped'], out['repeated'], out['failed_starts']), ({MAIN[1]: ['slim']}, [MAIN[1]], 2))
        for name in exp75.STARTS:
            self.assertEqual((out['starts'][name]['main']['slim'], out['starts'][name]['lost_pairs']), (142, [MAIN[1]]))
        self.assertIsNone(out['rows'][MAIN[1]]['slim']['trained']['final_mm'])

    def test_a_pair_without_a_finished_task_is_refused(self):
        with self.assertRaises(ValueError):  # the session ended before or during this pair
            self.read_with(lambda i: [] if i == MAIN[1] else [{r: 0 for r in exp75.run_names(i)}])

    def test_a_repeated_result_is_refused(self):
        with tempfile.TemporaryDirectory() as t:
            self.archive(Path(t) / 'r.zip', twice=True)
            with self.assertRaises(ValueError):
                self.read(t)

    def test_other_searches_starts_and_sources_are_refused(self):
        def moved(v):
            v['rows'][0]['initial_delta'][0][0][3] += 0.5

        changes = dict(size=lambda v: v['protocol'].update(candidates=16), renderer=lambda v: v.update(arm='spatial-SDS-SH80'), roster=lambda v: v['protocol']['exp67'].update(roster_sha256='0'),
                       smoke=lambda v: v.update(smoke=True), start=moved, order=lambda v: v['rows'].reverse(), source=lambda v: v.update(source_archive_sha256='y'),
                       case=lambda v: v['case'].update(views=['1', '2']), gpu=lambda v: v.update(gpu_uuid='h'))
        for name, edit in changes.items():
            def change(where, value, edit=edit):
                if where == (MAIN[1], 'slim'):
                    edit(value)
                return value
            with self.subTest(name), tempfile.TemporaryDirectory() as t:
                self.archive(Path(t) / 'r.zip', change)
                with self.assertRaises(ValueError):
                    self.read(t)

    def test_another_list_of_pairs_is_refused(self):
        first = next(i for i, c in CASES.items() if c['subject'] == 'subject06')

        def change(where, value):  # the network and the searches agree with each other, but not with the plan
            if where == ('network', 'subject06'):
                value['cases'][0]['seed'] += 1
            elif where[0] == first:
                value['case']['seed'] += 1
            return value
        with tempfile.TemporaryDirectory() as t:
            self.archive(Path(t) / 'r.zip', change)
            with self.assertRaises(ValueError):
                self.read(t)


class Launch(unittest.TestCase):
    def test_the_payload_trains_first_and_runs_every_pair(self):
        self.assertNotIn('experiments.exp67_capture_studies', remote_exp75.BODY)
        self.assertIn(f"'{exp75.MODULE}', 'run'", remote_exp75.BODY)
        tasks = remote_exp75.tasks()
        self.assertEqual(tasks[:6], [('network', f'deepfluoro-subject0{k}') for k in range(1, 7)])
        self.assertEqual(sorted(i for s, i in tasks[6:]), sorted(CASES))
        self.assertEqual({s for s, _ in tasks}, set(remote_exp75.RESERVE_S))

    def test_the_small_run_shows_nothing_of_the_main_group(self):
        network, pair = remote_exp75.SMOKE
        self.assertEqual((network, pair[0], CASES[pair[1]]['subject']), (('network', 'deepfluoro-subject03'), 'pair', 'subject03'))

    def test_the_payload_holds_no_images_networks_or_credentials(self):
        for name in remote_exp75.EXTRAS:
            self.assertTrue((exp75.ROOT / name).is_file(), name)
            self.assertFalse(name.endswith(('.pt', '.pth', '.dcm', '.gz', '.png', '.zip')), name)

    def test_the_inputs_are_what_the_steps_read(self):
        names = set(remote_exp75.inputs())
        self.assertEqual(names, {f"deepfluoro/{c['subject']}/{n}" for c in CASES.values() for n in ['warp.txt', *exp66.input_names(c)]})
        catalog = {f['path'] for f in json.loads((exp75.ROOT / 'outputs/coverage-20261130/acquisition-v4/catalog.json').read_text(encoding='utf-8'))['files']}
        self.assertLessEqual(names, catalog)


if __name__ == '__main__':
    unittest.main()
