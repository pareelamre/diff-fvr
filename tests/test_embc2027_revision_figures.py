"""Selection, pose, binning and loss-slice checks behind the EMBC 2027 revision figures (synthetic inputs)."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from experiments import make_embc2027_revision_figures as rf


def start(tier='wide', init_idx=1, status='complete', **kw):
    return dict(tier=tier, init_idx=init_idx, status=status, **kw)


class ExampleStart(unittest.TestCase):
    def test_takes_the_first_wide_start(self):
        rows = [start('bounded'), start(init_idx=2, a=2), start(a=1)]
        self.assertEqual(rf.first_wide(rows)['a'], 1)

    def test_refuses_missing_repeated_or_failed_start(self):
        for rows in ([start('bounded')], [start(), start()], [start(status='failed')]):
            with self.assertRaisesRegex(ValueError, 'first wide start'):
                rf.first_wide(rows)


class SharedStart(unittest.TestCase):
    def test_refuses_arms_that_began_elsewhere(self):
        a, b = start(initial_delta=[0.1] * 6), start(initial_delta=[0.1] * 5 + [-0.1])
        self.assertIs(rf.shared_start(dict(x=a, y=dict(a))), a)
        with self.assertRaisesRegex(ValueError, 'start pose'):
            rf.shared_start(dict(x=a, y=b))


class PoseError(unittest.TestCase):
    def setUp(self):
        self.points = np.array([[0., 0, 0], [10, 0, 0], [0, 10, 5]])
        self.ref = np.eye(4)
        self.pose = np.eye(4)
        self.pose[:3, 3] = (3, 4, 0)  # 5 mm for every point

    def test_accepts_the_archived_error(self):
        self.assertAlmostEqual(rf.checked_mtre('x', self.pose, self.ref, self.points, 5.01), 5.0)

    def test_refuses_another_error(self):
        with self.assertRaisesRegex(ValueError, 'x.*5.0'):
            rf.checked_mtre('x', self.pose, self.ref, self.points, 5.1)


class CaptureBins(unittest.TestCase):
    def cases(self):
        a = {('bounded', 1): (4.0, True), ('wide', 1): (12.0, False)}
        b = {('bounded', 1): (4.0, True), ('wide', 1): (12.0, True)}
        c = {('bounded', 1): (10.0, False), ('wide', 1): (30.0, False)}
        return {'s1': {'base': a, 'new': b}, 's2': {'base': c, 'new': c}}

    def test_counts_the_same_starts_in_every_arm(self):
        bins = rf.capture_bins(self.cases(), ('base', 'new'), (0, 5, 10, 20, np.inf))
        self.assertEqual([b['n'] for b in bins], [1, 0, 2, 1])  # 10.0 belongs to the 10-20 bin
        self.assertEqual([b['success']['base'] for b in bins], [1, 0, 0, 0])
        self.assertEqual([b['success']['new'] for b in bins], [1, 0, 1, 0])

    def test_refuses_arms_with_other_starts_or_initial_errors(self):
        cases = self.cases()
        cases['s1']['new'] = {('bounded', 1): (4.0, True)}
        with self.assertRaisesRegex(ValueError, 's1'):
            rf.capture_bins(cases, ('base', 'new'), (0, 5, np.inf))
        cases = self.cases()
        cases['s2']['new'] = {('bounded', 1): (10.0, True), ('wide', 1): (30.5, True)}
        with self.assertRaisesRegex(ValueError, 's2'):
            rf.capture_bins(cases, ('base', 'new'), (0, 5, np.inf))
        cases = self.cases()
        del cases['s1']['new']
        with self.assertRaisesRegex(ValueError, 's1'):
            rf.capture_bins(cases, ('base', 'new'), (0, 5, np.inf))


class WideCounts(unittest.TestCase):
    def test_counts_only_wide_starts(self):
        cases = {'s1': {'a': {('wide', 1): (9.0, True), ('bounded', 1): (3.0, True)}},
                 's2': {'a': {('wide', 1): (9.0, False), ('bounded', 1): (3.0, True)}}}
        self.assertEqual(rf.wide_counts(cases, ('a',)), dict(n=2, success=dict(a=1)))


class LossSlice(unittest.TestCase):
    def samples(self):
        out = [dict(offset=None, score=9.0, mtre_mm=1.0)]  # optimised pose, off the grid
        for t in rf.SLICE_MM:
            for r in rf.SLICE_DEG:
                out.append(dict(offset=[0.0, float(t), 0.0, float(r), 0.0, 0.0], score=1 - 0.01 * abs(t) - 0.1 * abs(r),
                                mtre_mm=abs(t)))
        out.append(dict(offset=[1.0, 0.0, 0.0, 0.0, 0.0, 0.0], score=5.0, mtre_mm=1.0))  # another axis
        return out

    def test_is_relative_to_the_manual_pose(self):
        grid = rf.loss_slice(self.samples(), 1.0)
        self.assertEqual(grid.shape, (len(rf.SLICE_DEG), len(rf.SLICE_MM)))
        self.assertEqual(grid[rf.SLICE_DEG.index(0), rf.SLICE_MM.index(0)], 0.0)
        self.assertAlmostEqual(grid[rf.SLICE_DEG.index(2), rf.SLICE_MM.index(-8)], -0.28)

    def test_best_sample_names_its_axes(self):
        grid = rf.loss_slice(self.samples(), 1.0)
        grid[rf.SLICE_DEG.index(-4), rf.SLICE_MM.index(8)] = 0.5
        self.assertEqual(rf.best_sample(grid), dict(depth_mm=8, tilt_deg=-4, score_minus_manual=0.5))

    def test_refuses_missing_or_unscored_poses(self):
        samples = self.samples()
        del samples[5]
        with self.assertRaisesRegex(ValueError, 'loss slice'):
            rf.loss_slice(samples, 1.0)
        samples = self.samples()
        samples[5]['score'] = None
        with self.assertRaisesRegex(ValueError, 'loss slice'):
            rf.loss_slice(samples, 1.0)


class PinnedInputs(unittest.TestCase):
    def test_refuses_a_changed_file(self):
        path = Path(tempfile.mkdtemp()) / 'a.zip'
        path.write_bytes(b'x')
        self.assertEqual(rf.pinned(path, rf.sha256(path)), path)
        with self.assertRaisesRegex(ValueError, 'a.zip'):
            rf.pinned(path, '0' * 64)


if __name__ == '__main__':
    unittest.main()
