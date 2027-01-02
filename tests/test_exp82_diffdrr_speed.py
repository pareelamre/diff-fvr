"""exp82: DiffDRR's faster settings draw the same place, and the plan's rule. No GPU and no patient data."""
import json
from pathlib import Path
import unittest

try:
    import torch
    import diffdrr  # noqa: F401
except ModuleNotFoundError:
    torch = None

if torch is not None:
    from experiments import exp82_diffdrr_speed as exp82

ROOT = Path(__file__).resolve().parents[1]


def blobs(shape=(42, 50, 46), spacing=4.):
    """A small CT of smooth blobs off its centre, with the numbers of voxels not divisible by two everywhere."""
    from diffdrr.data import read
    import torchio as tio
    shape = (shape[0] + 1, *shape[1:])
    at = torch.stack(torch.meshgrid(*[torch.arange(n, dtype=torch.float32) for n in shape], indexing='ij'), -1)
    ct = sum(w * torch.exp(-((at - torch.tensor(c)) ** 2).sum(-1) / (2 * s ** 2)) for c, s, w in (((12., 30., 15.), 4., 1500.), ((30., 15., 30.), 5., 1200.), ((20., 35., 34.), 3.5, 1800.)))
    affine = torch.diag(torch.tensor([spacing, spacing, spacing, 1.])).numpy()
    return read(tio.ScalarImage(tensor=ct[None], affine=affine), orientation='AP')


@unittest.skipUnless(torch, 'needs PyTorch and DiffDRR')
class Drawings(unittest.TestCase):
    def test_a_coarser_ct_stays_at_its_place(self):
        from diffdrr.drr import DRR
        from diffdrr.pose import convert
        subject = blobs()
        pose = convert(torch.tensor([[.3, .2, -.1], [1.2, -.3, .4]]), torch.tensor([[5., 850., -8.], [-6., 850., 4.]]), parameterization='euler_angles', convention='ZYX').matrix
        for shift in (.5, 0.):
            drr = DRR(subject, sdd=1020., height=64, delx=5., renderer='trilinear', voxel_shift=shift)
            before = drr.density.shape, drr._affine_inverse.clone()
            full, coarse = exp82.DiffDrawings(drr, 1, 300)(pose), exp82.DiffDrawings(drr, 2, 300)(pose)
            a, b = (x[:, 0] / x.sum((1, 2, 3))[:, None, None] for x in (full, coarse))
            for axis in (1, 2):  # the centres of mass differ by less than 0.02 pixels; half a voxel would be 0.48
                grid = torch.arange(64.)
                middle = [(x.sum(3 - axis) * grid).sum(1) for x in (a, b)]
                self.assertLess(float((middle[0] - middle[1]).abs().max()), .02, shift)
            self.assertGreater(exp82.agreement(full, coarse), .98)
            self.assertEqual(drr.density.shape, before[0])
            self.assertTrue(torch.equal(drr._affine_inverse, before[1]))

    def test_usual_settings_are_diffdrr_itself(self):
        from diffdrr.drr import DRR
        from diffdrr.pose import RigidTransform, convert
        subject = blobs()
        pose = convert(torch.tensor([[.3, .2, -.1]]), torch.tensor([[5., 850., -8.]]), parameterization='euler_angles', convention='ZYX').matrix
        drr = DRR(subject, sdd=1020., height=32, delx=10., renderer='trilinear')
        siddon = DRR(subject, sdd=1020., height=32, delx=10.)
        expected = drr(RigidTransform(pose))
        self.assertTrue(torch.equal(exp82.DiffDrawings(siddon, *exp82.SETTINGS[exp82.USUAL])(pose), expected))

    def test_parts_change_nothing(self):
        draw = lambda P: P.square().sum((1, 2))[:, None]
        P = torch.rand(7, 4, 4)
        self.assertTrue(torch.equal(exp82.DiffSearch.in_parts(draw, 3)(P), draw(P)))
        self.assertEqual([exp82.batch(256 ** 2, 64), exp82.batch(256 ** 2, 500), exp82.batch(128 ** 2, 64), exp82.batch(4000 ** 2, 500)], [16, 2, 64, 1])

    def test_the_stopwatch_returns_every_image(self):
        ms, images = exp82.stopwatch(lambda t: t[:, :1, None, None] * torch.ones(1, 1, 8, 8), torch.rand(5, 6), True, 2)
        self.assertEqual(tuple(images.shape), (5, 1, 8, 8))
        self.assertGreater(ms, 0)


@unittest.skipUnless(torch, 'needs PyTorch and DiffDRR')
class Rule(unittest.TestCase):
    def setUp(self):
        self.cases = json.loads((ROOT / exp82.STARTS).read_text(encoding='utf-8'))['cases']
        seconds = {'fourier': 1., exp82.FAST: 1.3, exp82.USUAL: 10.}
        self.rows = [dict(id=c['id'], dataset=c['dataset'], arm=arm, size=size, search_s=seconds[arm], times=[dict(total=seconds[arm])], loss=.2, error_mm=1.) for c, arm in exp82.runs(self.cases) for size in exp82.SIZES]

    def change(self, arm, size, dataset, **new):
        for r in self.rows:
            if (r['arm'], r['size'], r['dataset']) == (arm, size, dataset):
                r.update(new)

    def test_the_planned_runs(self):
        runs = exp82.runs(self.cases)
        count = {(d, arm): sum(c['dataset'] == d and x == arm for c, x in runs) for d in ('deepfluoro', 'femur') for arm in ('fourier', exp82.FAST, exp82.USUAL)}
        self.assertEqual(list(count.values()), [5, 5, 2, 4, 4, 2])

    def test_faster_only_against_the_fast_settings_everywhere(self):
        result = exp82.judge(self.rows, self.cases)
        self.assertTrue(result['faster_without_condition'])
        self.assertAlmostEqual(result['diffdrr_over_fourier'][f'{exp82.USUAL}/full/femur']['median'], 10)
        self.change(exp82.FAST, 'short', 'femur', search_s=1.2)
        self.assertFalse(exp82.judge(self.rows, self.cases)['faster_without_condition'])

    def test_a_lost_pair_breaks_it(self):
        self.change(exp82.FAST, 'full', 'femur', error_mm=2.)
        result = exp82.judge(self.rows, self.cases)
        self.assertFalse(result['faster_without_condition'])
        self.assertEqual(result['diffdrr_over_fourier'][f'{exp82.FAST}/full/femur']['lost'], 4)

    def test_an_invalid_number_is_refused(self):
        for name in ('error_mm', 'search_s', 'loss'):
            old, self.rows[3][name] = self.rows[3][name], float('nan')
            with self.assertRaises(ValueError):
                exp82.judge(self.rows, self.cases)
            self.rows[3][name] = old

    def test_the_first_runs_are_compared_too(self):
        """DiffDRR is timed once after the memory was given back, so PoU-FVR's first run is the matching one."""
        self.change('fourier', 'full', 'femur', search_s=1., times=[dict(total=1.3), dict(total=1.), dict(total=1.)])
        cell = exp82.judge(self.rows, self.cases)['diffdrr_over_fourier'][f'{exp82.FAST}/full/femur']
        self.assertAlmostEqual(cell['median'], 1.3)
        self.assertAlmostEqual(cell['median_first_run'], 1.)

    def test_every_run_is_needed(self):
        with self.assertRaises(ValueError):
            exp82.judge(self.rows[1:], self.cases)


if __name__ == '__main__':
    unittest.main()
