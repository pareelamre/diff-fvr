"""Behavior lock for exp77: training times without PyTorch's reproducibility mode. Needs no GPU, CT or image."""
import os
from pathlib import Path
import unittest
from unittest.mock import patch


def summary(update, setup=10., mode='native', poses='a', gpu='g', steps=110, prediction=.04):
    rows = [dict(step=i + 1, seconds=9. if i < 10 else update, gpu_intervals_s=dict(target=.04, model=.01, prediction=prediction)) for i in range(steps)]
    runtime = dict(mode=mode, algorithms=mode != 'native', cudnn_deterministic=mode != 'native')
    return dict(rows=rows, setup_s=setup, identity=dict(reproducibility=runtime), runtime_end=dict(runtime), pose_contrast_sha256=poses,
                initial_model_sha256='w', gpu_uuid=gpu, steps=steps)


class Mode(unittest.TestCase):  # R1
    def test_the_switch_belongs_to_the_training_worker_and_is_explicit(self):
        from experiments.native_reproducibility import study_mode
        with patch.dict(os.environ, DFVR_REPRO_MODE='off'):
            self.assertEqual(study_mode('fourier-resolution'), 'native')
            for study in ('native-reproducibility', 'fourier-frequency', 'contrast-cache'):
                with self.assertRaises(ValueError):
                    study_mode(study)
        with patch.dict(os.environ, DFVR_REPRO_MODE='warn'):
            self.assertEqual(study_mode('fourier-resolution'), 'warn')
        with patch.dict(os.environ):
            os.environ.pop('DFVR_REPRO_MODE', None)
            with self.assertRaises(ValueError):
                study_mode('fourier-resolution')

    def test_every_other_training_keeps_the_mode(self):
        import inspect
        from experiments import exp64_nine_patients as exp64
        self.assertEqual(inspect.signature(exp64.train).parameters['repro_mode'].default, 'warn')

    def test_runs_in_the_mode_or_with_other_samples_are_refused(self):
        from experiments.exp77_training_time import ARMS, check
        good = {arm: summary(.3) for arm in ARMS}
        check(good)
        for change in (dict(cached=summary(.3, mode='warn')), dict(fourier2=summary(.3, poses='b')), dict(pose=summary(.3, gpu='h')),
                       dict(cached=summary(.3, steps=32))):
            with self.assertRaises(ValueError):
                check({**good, **change})
        drifted = summary(.3)
        drifted['runtime_end']['algorithms'] = True
        with self.assertRaises(ValueError):
            check({**good, 'pose': drifted})
        with self.assertRaises(ValueError):
            check({k: good[k] for k in ARMS[:2]})


ARCHIVES = Path(__file__).resolve().parents[1] / 'outputs/refinement-budget-20261205/femur04-repeat/colab/long-results.zip'


class Numbers(unittest.TestCase):  # R2
    def test_training_time_is_set_up_updates_and_logging(self):
        from experiments.exp77_training_time import timing, training_s
        t = timing(summary(.3, setup=12.))
        self.assertAlmostEqual(t['update'], .3)  # the first ten updates took 9 s each
        self.assertAlmostEqual(t['rest'], .3 - .04 - .01 - .04)
        self.assertAlmostEqual(training_s(t, 500, 5), 12 + 150 + 5)

    def test_a_pose_only_update_has_no_predicted_render(self):
        from experiments.exp77_training_time import timing
        s = summary(.12)
        for r in s['rows']:
            del r['gpu_intervals_s']['prediction']
        self.assertEqual(timing(s)['prediction'], 0)

    @unittest.skipUnless(ARCHIVES.exists(), 'the result archives do not travel with the job')
    def test_the_archives_give_the_published_numbers(self):
        from experiments.exp77_training_time import archived, published
        for steps in (500, 2000):
            old = archived(steps)
            self.assertLess(max(old['formula_error'].values()), .008)
            for cohort in ('deepfluoro', 'femur', 'pooled'):
                for key in ('training_ratio', 'time_ratio'):
                    for k, v in published(steps)[cohort][key].items():
                        self.assertAlmostEqual(old['speedups'][cohort][key][k], v, places=9)

    @unittest.skipUnless(ARCHIVES.exists(), 'the result archives do not travel with the job')
    def test_the_archived_cost_is_the_paper_s(self):
        from experiments.exp77_training_time import archived, cost
        native, fourier = (cost(list(archived(2000)['timing'][arm].values())) for arm in ('cached', 'fourier2'))
        self.assertEqual([round(1000 * native[k]) for k in ('target', 'network', 'prediction', 'rest', 'update')], [376, 13, 378, 244, 1006])
        self.assertEqual([round(1000 * fourier[k]) for k in ('target', 'network', 'prediction', 'rest', 'update')], [376, 13, 7, 144, 540])


    @unittest.skipUnless(ARCHIVES.exists(), 'the result archives do not travel with the job')
    def test_nine_specimens_give_old_and_new_numbers(self):
        from experiments import exp64_nine_patients as exp64
        from experiments.exp77_training_time import analyse
        runs = {p: dict(cached=summary(.3), fourier2=summary(.2, setup=18., prediction=.007), pose=summary(.12)) for p in exp64.PATIENTS}
        out = analyse(runs)
        new = out['budgets']['2000']['new']['pooled']
        self.assertTrue(1.4 < new['training_ratio']['median'] < 1.5)  # (10 + 600 + 18) / (18 + 400 + 18)
        self.assertLess(new['time_ratio']['median'], new['training_ratio']['median'])
        self.assertTrue(out['keep_claim'] and out['formula_within_limit'])
        self.assertAlmostEqual(out['budgets']['2000']['old']['pooled']['training_ratio']['median'], 1.826, places=2)
        with self.assertRaises(ValueError):
            analyse({p: runs[p] for p in exp64.PATIENTS[1:]})


class Order(unittest.TestCase):
    def test_the_arms_take_turns(self):
        from experiments.exp77_training_time import ARMS, order
        orders = [order(i) for i in range(9)]
        for place in range(3):
            self.assertEqual({arm: sum(o[place] == arm for o in orders) for arm in ARMS}, {arm: 3 for arm in ARMS})


if __name__ == '__main__':
    unittest.main()
