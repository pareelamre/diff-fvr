"""Selection, exclusion and counting checks behind the learning-centred EMBC 2027 figures (synthetic inputs). covers: R1, R2, R3"""
import io
import json
import unittest
from unittest import mock
import zipfile

import numpy as np

from experiments import make_embc2027_learning_figures as lf

H, C, M = lf.HYBRID, lf.BASE, lf.MATCHED
SHARED = lf.SHARED_WITH_ARRAY
KEY = ('femur', 'subject02')


def run(native=10.0, fourier=5.0, source='a', key=KEY, streams=('s', 's')):
    return dict(key=key, source=source, arms={
        'native': dict(training_s=native, samples=streams[0]), 'fourier': dict(training_s=fourier, samples=streams[1])})


REPORTED = {KEY: dict(archive_sha256='a', training_s=dict(native=10.0, fourier=5.0))}


class Select(unittest.TestCase):
    def test_takes_the_run_behind_the_reported_times(self):
        superseded = run(native=11.0, source='b')
        self.assertEqual(lf.select_runs([superseded, run()], REPORTED), {KEY: run()['arms']})

    def test_refuses_no_match_and_two_matches(self):
        for found in ([], [run(native=11.0)], [run(source='b')], [run(), run()]):
            with self.assertRaisesRegex(ValueError, 'femur subject02'):
                lf.select_runs(found, REPORTED)

    def test_refuses_arms_trained_on_different_samples(self):
        with self.assertRaisesRegex(ValueError, 'samples'):
            lf.select_runs([run(streams=('s', 't'))], REPORTED)


def row(case='femur_subject02_06-17', tier='native', init=30.0, xvr=5.0, dataset='femur', study='views', **arms):
    return dict(study=study, dataset=dataset, case_id=case, tier=tier, init_mtre_mm=init, xvr_single_view_mtre_mm=xvr,
                arms={a: dict(success=ok) for a, ok in arms.items()})


class Exclude(unittest.TestCase):
    def pair(self):
        return [row(SHARED, t, dataset='deepfluoro', **{H: True, C: True, M: True}) for t in ('native', 'fourier')]

    def test_drops_both_starts_of_the_shared_pair_only(self):
        other = row(**{H: True, C: False, M: False})
        self.assertEqual(lf.without_shared(self.pair() + [other]), [other])

    def test_refuses_when_the_pair_is_not_there_exactly_once_per_initializer(self):
        for rows in ([], self.pair()[:1], self.pair() + self.pair()[:1]):
            with self.assertRaisesRegex(ValueError, SHARED):
                lf.without_shared(rows)


class Bins(unittest.TestCase):
    def test_counts_every_start_once_with_its_own_denominator(self):
        rows = [row(init=0.0, xvr=1.0, **{H: True, C: True, M: False}), row(init=20.0, **{H: True, C: False, M: False}),
                row(init=500.0, **{H: False, C: False, M: False})]
        bins = lf.error_bins(rows, (0, 20, 40, np.inf))
        self.assertEqual([b['n'] for b in bins], [1, 1, 1])
        self.assertEqual([b['success'][H] for b in bins], [1, 1, 0])
        self.assertEqual([b['success'][lf.XVR] for b in bins], [1, 0, 0])

    def test_figure_groups_every_start_from_40_mm_as_the_text_does(self):
        bins = lf.error_bins([row(init=i, **{H: True, C: False, M: False}) for i in (19.9, 20.0, 40.0, 80.0, 500.0)])
        self.assertEqual([(b['low'], b['high'], b['n']) for b in bins], [(0, 20, 1), (20, 40, 1), (40, np.inf, 3)])

    def test_refuses_a_start_outside_the_bins(self):
        with self.assertRaisesRegex(ValueError, 'outside'):
            lf.error_bins([row(init=50.0, **{H: True, C: True, M: True})], (0, 20, 40))


class Cost(unittest.TestCase):
    def log(self, prediction):
        n = 40
        return dict(seconds=np.full(n, 1.0), target=np.full(n, 0.4), network=np.full(n, 0.01), prediction=np.full(n, prediction))

    def test_rest_is_the_median_of_each_update_s_remainder(self):
        log = self.log(0.3)
        log['seconds'], log['prediction'] = np.tile([1.0, 1.2, 1.4], 14)[:40], np.tile([0.3, 0.1, 0.2], 14)[:40]  # remainders 0.29, 0.69, 0.79
        self.assertAlmostEqual(lf.update_cost([log])['rest'], 0.69)

    def test_segments_sum_to_the_update_and_skip_the_first_updates(self):
        slow = self.log(0.3)
        slow['prediction'][:lf.SKIP] = 0.9
        cost = lf.update_cost([slow, slow, slow])
        self.assertAlmostEqual(cost['prediction'], 0.3)
        self.assertAlmostEqual(sum(cost[k] for k in lf.SEGMENTS), cost['update'])


class Curve(unittest.TestCase):
    def test_time_is_cumulative_and_the_value_a_running_median(self):  # R1
        logs = [dict(seconds=np.full(200, 9.0), pose=np.r_[np.full(199, 5.0), 1000.0]) for _ in range(3)]
        minutes, mid, low, high = lf.curve(logs, [1.0, 2.0, 7.0])  # the median specimen's time, not the logs' own
        self.assertAlmostEqual(minutes[-1], 200 * 2.0 / 60)
        self.assertTrue(np.all(np.diff(minutes) > 0))
        self.assertTrue(np.allclose(mid, 5.0) and np.allclose(low, 5.0) and np.allclose(high, 5.0))


class Times(unittest.TestCase):  # R1
    def record(self):
        cost = dict(target=.4, network=.01, prediction=.3, rest=.29, update=1.0, setup=10.)
        new = dict(target=.05, network=.02, prediction=.05, rest=.2, update=.3, setup=15.)
        return dict(schema='DFVR-EXP77-TRAINING-TIME-1', formula_within_limit=True, keep_claim=True, cost={'cached': new, 'fourier2': dict(new, prediction=.01)},
                    per_specimen={'femur/subject02': {'cached': new, 'fourier2': dict(new, update=.2)}},
                    budgets={'2000': dict(old_cost={'cached': cost, 'fourier2': cost})})

    def load(self, record):
        log = {k: np.full(40, v) for k, v in dict(seconds=1.0, target=.4, network=.01, prediction=.3).items()}
        return lf.training_times(record, {('femur', 'subject02'): {a: dict(log=log) for a in lf.TRAINERS}})

    def test_reads_the_cost_and_each_specimen_s_update(self):
        cost, seconds = self.load(self.record())
        self.assertEqual((cost['native']['prediction'], cost['fourier']['prediction']), (.05, .01))
        self.assertEqual(seconds, dict(native=[.3], fourier=[.2]))

    def test_refuses_times_of_other_runs_or_without_a_passed_check(self):
        for key, value, message in (('schema', 'x', 'schema'), ('formula_within_limit', False, 'check')):
            with self.assertRaisesRegex(ValueError, message):
                self.load({**self.record(), key: value})
        other = self.record()
        other['budgets']['2000']['old_cost']['cached']['update'] = 1.1
        with self.assertRaisesRegex(ValueError, 'other runs'):
            self.load(other)


class Gate(unittest.TestCase):
    def native(self, n):
        rows = [dict(rotation_cosine=0.4, translation_cosine=-0.5)] * n
        other = dict(blocks=2, precision='bfloat16', rows=[])
        return dict(datasets=[dict(dataset='femur', qualification=dict(configurations=[other, dict(blocks=2, precision='float32', rows=rows)]))])

    def test_keeps_the_sign_and_requires_every_probe(self):
        self.assertEqual(lf.gate(self.native(lf.rf.PROBES)), dict(femur=(0.4, -0.5)))
        with self.assertRaisesRegex(ValueError, 'probes'):
            lf.gate(self.native(lf.rf.PROBES - 1))


class Misses(unittest.TestCase):
    """covers: R2"""

    def errors(self, final=(1.9, 2.51), other=0.4):
        mine = [dict(dataset='femur', subject='subject04', ok=mm < 2, final_mm=mm, init_mm=5.5 + 40 * n, rotation_deg=3.0) for n, mm in enumerate(final)]
        return mine + [dict(dataset='femur', subject='subject05', ok=other < 2, final_mm=other, init_mm=92.6, rotation_deg=24.6),
                       dict(dataset='deepfluoro', subject='subject02', ok=True, final_mm=0.3, init_mm=10.0, rotation_deg=3.0)]

    def test_reports_the_specimen_with_all_misses_and_rounds_the_bound_up(self):
        self.assertEqual(lf.misses(self.errors()), dict(
            LearnMissed='1', LearnWorst='2.6', LearnHardH='1/2', LearnHardInit='6--46', LearnHardFinal='1.9--2.5',
            LearnKept='2/2', LearnKeptInit='93', LearnKeptRot='25'))

    def test_refuses_when_another_specimen_misses_or_none_does(self):
        for errors in (self.errors(other=2.1), self.errors(final=(1.8, 1.9))):
            with self.assertRaisesRegex(ValueError, 'Femur04'):
                lf.misses(errors)


class Repeat(unittest.TestCase):
    """covers: R1, R3. Femur04's repeat (exp71) as archived in this repository."""

    @classmethod
    def setUpClass(cls):
        cls.rows = [r for r in json.loads((lf.RUNS / 'femur04-repeat/final/exp67-summary.json').read_text(encoding='utf-8'))['rows'] if r['study'] == 'views']

    def test_rotation_errors_come_from_the_starts_that_were_run(self):
        mine = [r for r in self.rows if lf.is_patient(r)]
        errors = lf.learned_errors(mine + [r for r in self.rows if not lf.is_patient(r)][:4])
        self.assertEqual(len(errors), 22)
        self.assertLess(max(e['rotation_deg'] for e in errors[:18]), 9)  # the invalid starts were 15 to 85 degrees off
        with self.assertRaisesRegex(ValueError, 'another start'):
            lf.cf.start_errors(mine)

    def test_the_wider_cloud_covers_every_pelvic_reference(self):
        self.assertEqual(lf.cloud_coverage(self.rows), dict(LearnFemurBox='70 of 78'))
        pelvic = next(r for r in self.rows if r['dataset'] == 'deepfluoro')
        outside = dict(pelvic, arms=dict(pelvic['arms'], **{M: dict(pelvic['arms'][M], reference_in_box=False)}))
        with self.assertRaisesRegex(ValueError, 'pelvic'):
            lf.cloud_coverage([outside])

    def test_both_starts_of_a_pair_are_compared_by_mean_landmark_distance(self):
        def archive(*shifts, tiers=('native', 'fourier')):
            z = zipfile.ZipFile(io.BytesIO(), 'w')
            for n, shift in enumerate(shifts):
                a, b = np.eye(4), np.eye(4)
                b[0, 3] = shift
                rows = [dict(tier=t, final_pose=p.tolist()) for t, p in zip(tiers, (a, b))]
                z.writestr(f'full/views/pair{n}/{H}/result.json', json.dumps(dict(rows=rows)))
            return z
        points = np.array([[0.0, 0, 0], [10, 20, 30]])
        self.assertAlmostEqual(lf.pose_spread(archive(0.1, 0.3), points, 2), 0.3)
        for z, n in ((archive(0.1), 2), (archive(0.1, tiers=('native', 'native')), 1)):
            with self.assertRaisesRegex(ValueError, 'pairs'):
                lf.pose_spread(z, points, n)

    def test_reference_starts_are_the_published_ones_without_their_archives(self):
        table, control, _ = lf.reference_results(None, [])
        published = json.loads(lf.REFERENCE.read_text(encoding='utf-8'))['macros']
        m = lf.reference_macros(table)
        self.assertEqual(m, {k: published[k] for k in m})
        self.assertEqual(control['success'], {C: 29, lf.cf.CONTROL: 36, H: 36})


class Closer(unittest.TestCase):
    def test_counts_views_and_specimens_where_fourier_training_starts_closer(self):
        starts = {('femur', 'subject02', '06'): (30.0, 20.0), ('femur', 'subject02', '07'): (30.0, 10.0), ('femur', 'subject03', '01'): (10.0, 20.0)}
        self.assertEqual(lf.closer(starts), dict(views=(2, 3), specimens=(1, 2), median=(30.0, 20.0)))


def drawn(draw, *args):
    """The figure that a drawing function would save, laid out."""
    with mock.patch.object(lf, 'save') as save:
        plt = lf.style()
        with mock.patch.object(plt, 'close'):
            draw(plt, *args, 'unused.pdf')
    fig = save.call_args.args[0]
    fig.canvas.draw()
    return plt, fig


def boxes(texts):
    return [(t.get_text(), t.get_window_extent()) for t in texts if t.get_text()]


class Layout(unittest.TestCase):
    """covers: R4, R5"""

    def check(self, fig, texts):
        found = boxes(texts)
        for name, b in found:
            self.assertTrue(b.x0 >= 0 and b.y0 >= 0 and b.x1 <= fig.bbox.width and b.y1 <= fig.bbox.height, f'{name!r} leaves the figure')
        for i, (a, p) in enumerate(found):
            for b, q in found[i + 1:]:
                width, height = min(p.x1, q.x1) - max(p.x0, q.x0), min(p.y1, q.y1) - max(p.y0, q.y0)
                self.assertFalse(width > 1 and height > 1, f'{a!r} covers {b!r}')

    def test_method_figure_shows_the_whole_registration_above_training(self):
        image, dots = np.random.default_rng(0).random((16, 16)), np.linspace(20, 230, 8).reshape(4, 2)
        stage = dict(xray=image, drr_reference=image, contrast=[image] * 3, slices=[image] * 3)
        row = dict(init_mtre_mm=31.71, final_mtre_mm=1.21, candidate_counts=dict(spectral=158, screened=64, refined=8),
                   stage_times=dict(spectral_candidate_search_s=0.8, screen_s=3.4, spatial_refinement_s=3.0))
        plt, fig = drawn(lf.draw_method, stage, row, [dots, dots + 9, dots], 0.45)
        texts = [t for ax in fig.axes for t in ax.texts]
        words = [t.get_text() for t in texts]
        self.assertEqual([w for w in words if w in ('(a)', '(b)', '(c)', '(d)')], ['(a)', '(b)', '(c)', '(d)'])
        panels = [next(t for t in texts if t.get_text().startswith(start)).get_position()[1] for start in ('Registration:', 'Training:', 'Two cached')]
        self.assertEqual(panels, sorted(panels), 'registration is the main result and comes first')
        for expected in ('Spectral proposals', 'Fourier screening', 'Successive halving', '158 proposals, 0.8 s', '8 kept, 3.4 s', '31.7 mm mTRE', '1.2 mm mTRE'):
            self.assertIn(expected, words)
        self.check(fig, texts)
        sheet = fig.axes[0]
        rules = [sheet.transData.transform((0, line.get_ydata()[0]))[1] for line in sheet.lines if line.get_color() == lf.RULE and len(set(line.get_ydata())) == 1]
        self.assertEqual(len(rules), 2)
        for y in rules:
            for name, b in boxes(texts):
                self.assertFalse(b.y0 - 0.02 * fig.dpi < y < b.y1 + 0.02 * fig.dpi, f'a dividing line touches {name!r}')
        plt.close(fig)

    def test_training_figure_names_both_networks_and_how_often_each_is_closer(self):
        cost = {arm: dict(target=0.047, network=0.016, prediction=p, rest=r) for arm, p, r in (('native', 0.053, 0.222), ('fourier', 0.007, 0.127))}
        minutes = np.linspace(1, 11, 5)
        curves = {arm: (minutes, 100 / minutes + 30, 90 / minutes + 30, 110 / minutes + 30) for arm in cost}
        starts = {('deepfluoro', 'subject02', '01'): (30.0, 10.0), ('deepfluoro', 'subject02', '02'): (40.0, 20.0), ('femur', 'subject02', '06'): (5.0, 20.0)}
        plt, fig = drawn(lf.draw_results, cost, curves, starts)
        left, middle, right = fig.axes
        self.assertEqual([t.get_text() for t in middle.texts], ['Native, 11 min', 'PoU-FVR, 11 min'])
        self.assertEqual(len({t.get_position()[1] for t in middle.texts}), 1, 'the two times stand on different lines')
        self.assertEqual([t.get_text() for t in left.texts if t.get_text().isdigit()], ['47', '53', '222', '47', '7', '127'])
        names = [t for t in left.texts if not t.get_text().isdigit()]
        self.assertEqual([t.get_text().split('\n')[0] for t in names], ['Target', 'Prediction', 'Backward pass'])  # the words of Fig. 1(b)
        for a, b in zip(names, names[1:]):
            self.assertGreaterEqual(b.get_window_extent().x0 - a.get_window_extent().x1, 0.03 * fig.dpi, 'the names of two parts touch')
        self.check(fig, left.texts)
        self.assertEqual((right.get_xlabel(), right.get_ylabel()), ('Native-trained (mm)', 'PoU-FVR-trained (mm)'))
        words = [t.get_text().replace('\n', ' ') for t in right.texts]
        self.assertIn('PoU-FVR closer: 2 of 3', words)
        self.assertIn('Native closer: 1 of 3', words)
        points = {(x, y): line.get_color() for line in right.lines if line.get_marker() in ('o', '^') for x, y in zip(*line.get_data())}
        self.assertEqual(points, {(30.0, 10.0): lf.COLORS[H], (40.0, 20.0): lf.COLORS[H], (5.0, 20.0): lf.COLORS[C]})
        self.assertIsNone(right.get_legend())  # the caption explains circles and triangles
        self.check(fig, right.texts)
        plt.close(fig)

    def test_training_figure_refuses_a_tie_that_no_count_would_show(self):
        with self.assertRaisesRegex(ValueError, 'equally close'):
            lf.draw_predictions(None, {('femur', 'subject02', '06'): (5.0, 5.0)})

    def test_registration_figure_fits_one_column(self):
        rows = [row(init=i, xvr=1.0, **{H: True, C: i < 40, M: False}) for i in (10.0, 30.0, 50.0, 90.0)]
        plt, fig = drawn(lf.draw_registration, {'Pelvis': lf.error_bins(rows), 'Femur': lf.error_bins(rows)})
        self.assertAlmostEqual(fig.get_figwidth(), 3.45)
        self.assertEqual(len(fig.legends[0].get_texts()), 4)
        self.check(fig, [*(t for ax in fig.axes for t in ((*ax.texts, *ax.get_xticklabels(), *ax.get_yticklabels()) if ax.axison else ax.texts)), *fig.legends[0].get_texts()])
        plt.close(fig)


if __name__ == '__main__':
    unittest.main()
