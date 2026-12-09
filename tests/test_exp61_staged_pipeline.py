"""Behavior lock for exp61 (staged XVR -> DiffDRR pipeline with Fourier in either stage).

covers: R1, R2, R3, R4, R5
"""
import math
import unittest

from experiments.aggregate_exp61 import index_rows, pipeline_total, stage_tables
from experiments.exp61_staged_pipeline import (ARMS, FOURIER_ARMS, arm_order, arm_settings, charged_time, check_start,
                                               starts_for)

DF = dict(scales=[24, 12, 6], n_itrs=[500, 500, 500], patience=[10, 10, 10])
FEMUR = dict(scales=[16, 8, 4], n_itrs=[500, 250, 100], patience=[10, 10, 10])
INITS = ('fourier-R1', 'fourier-R2', 'native')


def block(views=('000', '001')):
    inits = {n: dict(checkpoint_sha256=f'ck-{n}') for n in INITS}
    preds = {f'{v}/{n}': dict(checkpoint_sha256=f'ck-{n}', initial_pose=[[1.0, 0, 0, 0]] * 4, init_mtre_mm=10.0,
                              inference_s=0.2) for v in views for n in INITS}
    return dict(views=list(views), initializers=inits, predictions=preds)


class ArmSettings(unittest.TestCase):
    """R1: the final-stage arms repeat the pyramid's last stage exactly (scale, budget, patience, learning rate)."""

    def test_final_stage_matches_last_pyramid_stage(self):
        for recipe, scale, itrs in ((DF, 6, 500), (FEMUR, 4, 100)):
            arms = arm_settings(recipe)
            self.assertEqual(set(arms), set(ARMS))
            full, last = arms['xvr-pyramid'], arms['xvr-final']
            self.assertEqual(full['scales'], recipe['scales'])
            self.assertEqual((last['scales'], last['n_itrs'], last['patience']), ([scale], [itrs], [10]))
            # pinned XVR divides the stage-s learning rate by prod(2**i, i <= s): 8 for the third stage
            self.assertAlmostEqual(last['lr_rot'], full['lr_rot'] / 8)
            self.assertAlmostEqual(last['lr_xyz'], full['lr_xyz'] / 8)
            self.assertEqual(arms['fourier-final'], last)
            self.assertEqual(arms['fourier-pyramid'], full)

    def test_malformed_recipe_rejected(self):
        with self.assertRaises(ValueError):
            arm_settings(dict(scales=[24, 12], n_itrs=[500], patience=[10, 10]))
        with self.assertRaises(ValueError):
            arm_settings(dict(scales=[], n_itrs=[], patience=[]))


class StartChecks(unittest.TestCase):
    """R2: a start is used only if XVR's own frame reproduces the recorded exp55 start error."""

    def test_tolerance(self):
        check_start(10.004, 10.0)
        for measured in (10.02, float('nan'), float('inf')):
            with self.assertRaises(ValueError):
                check_start(measured, 10.0)


class Starts(unittest.TestCase):
    """R3: starts come only from the frozen exp55 inputs, every view with all three initializers."""

    def test_all_initializers_per_view(self):
        starts = starts_for(block(), ['001', '000'])
        self.assertEqual([(v, n) for v, n, _ in starts], [(v, n) for v in ('001', '000') for n in INITS])

    def test_rejects_foreign_or_incomplete(self):
        with self.assertRaises(ValueError):
            starts_for(block(), ['999'])
        with self.assertRaises(ValueError):
            starts_for(block(), ['000', '000'])
        b = block()
        del b['predictions']['000/native']
        with self.assertRaises(ValueError):
            starts_for(b, ['000'])
        b = block()
        b['predictions']['001/fourier-R1']['checkpoint_sha256'] = 'other'
        with self.assertRaises(ValueError):
            starts_for(b, ['001'])


class Timing(unittest.TestCase):
    """R4: each start runs every arm once in a seeded order; Fourier arms are charged the shared search."""

    def test_order_and_charge(self):
        order = arm_order('000', 'native')
        self.assertEqual(sorted(order), sorted(ARMS))
        self.assertEqual(order, arm_order('000', 'native'))
        self.assertTrue(any(arm_order(v, n) != order for v in ('001', '002', '003') for n in INITS))
        self.assertEqual(charged_time('xvr-final', 5.0, 2.0), 5.0)
        for arm in FOURIER_ARMS:
            self.assertEqual(charged_time(arm, 5.0, 2.0), 7.0)
            with self.assertRaises(ValueError):
                charged_time(arm, 5.0, None)


def rows(dataset='deepfluoro'):
    """Two views x three initializers x four arms; mTRE and time chosen so the expected tallies are obvious."""
    out = []
    final = {('000', 'native'): dict(zip(ARMS, (1.0, 9.0, 1.0, 1.0))),
             ('001', 'native'): dict(zip(ARMS, (3.0, 9.0, 1.5, 1.0))),
             ('000', 'fourier-R1'): dict(zip(ARMS, (1.0, 1.0, 1.0, 1.0))),
             ('001', 'fourier-R1'): dict(zip(ARMS, (1.0, 9.0, 3.0, 1.0))),
             ('000', 'fourier-R2'): dict(zip(ARMS, (3.0, 3.0, 3.0, 3.0))),
             ('001', 'fourier-R2'): dict(zip(ARMS, (3.0, 3.0, 1.0, 3.0)))}
    times = dict(zip(ARMS, (10.0, 4.0, 6.0, 12.0)))
    for (view, init), arms in final.items():
        for arm, mtre in arms.items():
            out.append(dict(dataset=dataset, view=view, initializer=init, method=arm, final_mtre_mm=mtre,
                            init_mtre_mm=20.0, inference_s=0.5, reg_time_s=times[arm]))
    return out


SETUP = dict(deepfluoro=dict(register_s=4.0, fourier_s=3.0, fourier_view_s=[1.0, 1.0]))
TRAIN = {('deepfluoro', 'native'): 500.0, ('deepfluoro', 'fourier-R1'): 300.0, ('deepfluoro', 'fourier-R2'): 290.0}


class Aggregation(unittest.TestCase):
    """R5: paired tallies and setup-inclusive pipeline totals; incomplete pairing fails closed."""

    def test_pipeline_total(self):
        index = index_rows(rows())
        native = [index[k]['xvr-pyramid'] for k in index if k[2] == 'native']
        self.assertEqual(pipeline_total(native, 500.0, SETUP['deepfluoro'], fourier=False), 500 + 4 + 2 * (0.5 + 10))
        fr1 = [index[k]['fourier-final'] for k in index if k[2] == 'fourier-R1']
        self.assertEqual(pipeline_total(fr1, 300.0, SETUP['deepfluoro'], fourier=True), 300 + 4 + 3 + 2 + 2 * (0.5 + 6))

    def test_stage_tables(self):
        t = stage_tables(rows(), TRAIN, SETUP)['deepfluoro']
        xvr = {e['initializer']: e for e in t['xvr_stage']}
        self.assertEqual(xvr['native']['success'], 1)
        self.assertEqual((xvr['fourier-R1']['vs_native']['gained'], xvr['fourier-R1']['vs_native']['lost']), (1, 0))
        refine = {(e['initializer'], e['arm']): e for e in t['refinement_stage']}
        ff = refine[('native', 'fourier-final')]
        self.assertEqual((ff['success'], ff['vs_xvr-pyramid']['gained'], ff['vs_xvr-pyramid']['lost']), (2, 1, 0))
        self.assertAlmostEqual(ff['vs_xvr-pyramid']['median_speed_ratio'], 10.0 / 6.0)
        whole = {(e['initializer'], e['arm']): e for e in t['pipeline']}
        base, full = whole[('native', 'xvr-pyramid')], whole[('fourier-R2', 'fourier-final')]
        self.assertEqual(base['success'], 1)
        self.assertEqual((full['success'], full['vs_traditional']['gained'], full['vs_traditional']['lost']), (1, 1, 1))
        self.assertTrue(math.isclose(full['pipeline_total_s'], 290 + 4 + 3 + 2 + 2 * 6.5))

    def test_incomplete_or_duplicate_rows_rejected(self):
        broken = rows()[:-1]
        with self.assertRaises(ValueError):
            stage_tables(broken, TRAIN, SETUP)
        with self.assertRaises(ValueError):
            index_rows(rows() + rows()[:1])


if __name__ == '__main__':
    unittest.main()
