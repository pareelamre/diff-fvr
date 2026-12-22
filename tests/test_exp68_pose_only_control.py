"""Behavior locks for exp68 (docs/plans/2026-12-22-exp68-pose-only-control.md). No CT, image or checkpoint is read."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
import zipfile

PATIENTS9 = [('deepfluoro', f'subject0{i}', 4) for i in range(2, 7)] + [('femur', f'subject0{i}', 3) for i in range(2, 6)]


def rows_for(outcome, initializers=('native', 'fourier', 'pose')):
    """outcome(dataset, subject, view index, initializer) -> final mTRE."""
    return [dict(dataset=d, subject=s, view=f'{v:02d}', initializer=i, method=a, final_mtre_mm=outcome(d, s, v, i),
                 init_mtre_mm=20.0, inference_s=0.1, reg_time_s=10.0)
            for d, s, n in PATIENTS9 for v in range(n) for i in initializers for a in ('xvr-pyramid', 'fourier-pyramid')]


def networks(pose=12.0, exceptions=()):
    return {(d, s): {i: dict(before_mm=200.0, held_out_mm=pose if i == 'pose' and s not in exceptions else 10.0,
                             step_s=dict(native=1.0, fourier=0.54, pose=0.5)[i])
                     for i in ('native', 'fourier', 'pose')} for d, s, _ in PATIENTS9}


class Samples(unittest.TestCase):  # R2
    def test_driver_names_the_worker_arm(self):
        from experiments.exp68_pose_only_control import INITIALIZERS
        from experiments.fourier_training_speed import POSE_ARM
        self.assertEqual(INITIALIZERS, {'pose': POSE_ARM})

    def test_reference_covers_every_patient_and_the_smoke_runs(self):
        from experiments.exp64_nine_patients import PATIENTS
        from experiments.exp68_pose_only_control import MATCHED, SMOKE, load_reference
        reference = load_reference()
        names = {f'{d}/{s}' for d, s in PATIENTS}
        self.assertEqual((set(reference['2000']), set(reference['protocol_sha256'])), (names, names))
        self.assertLessEqual({f'{d}/{s}' for d, s in SMOKE}, set(reference['32']))
        for steps in ('32', '2000'):
            for entry in reference[steps].values():
                self.assertEqual(set(entry), set(MATCHED))
        self.assertEqual(len({e['input_sha256'] for e in reference['2000'].values()}), 9)  # each patient has its own images

    def test_fingerprint_covers_recipe_and_software_but_not_paths_or_the_image_term(self):
        from experiments.exp68_pose_only_control import SAMPLES, fingerprint
        config = dict(volpath='/a/v', outpath='/a/o', ckptpath='/a/c', warp='/a/w', weight_ncc=1.0, weight_geo=0.01, lr=0.001, p_augmentation=0.333)
        base = dict({k: 'x' for k in SAMPLES}, config=config, upstream_identity=dict(commit='c'), diffdrr_source={'a.py': '1'})
        pose = dict(base, config=dict(config, volpath='/b/v', outpath='/b/o', ckptpath='/b/c', warp='/b/w', weight_ncc=0.0, geodesic_only=True))
        self.assertEqual(fingerprint(pose), fingerprint(base))
        for change, field in ((dict(config=dict(config, lr=0.01)), 'recipe_sha256'), (dict(config=dict(config, p_augmentation=0.5)), 'recipe_sha256'),
                              (dict(config=dict(config, weight_geo=1.0)), 'recipe_sha256'), (dict(diffdrr_source={'a.py': '2'}), 'software_sha256'),
                              (dict(upstream_identity=dict(commit='d')), 'software_sha256'), (dict(input_sha256='y'), 'input_sha256')):
            other = fingerprint(dict(base, **change))
            self.assertEqual([k for k in other if other[k] != fingerprint(base)[k]], [field])

    def test_any_difference_from_the_archived_run_is_named(self):
        from experiments.exp68_pose_only_control import MATCHED, differences, load_reference
        reference = load_reference()
        good = reference['2000']['femur/subject03']
        self.assertEqual(differences('femur', 'subject03', 2000, good, reference), [])
        for field in MATCHED:
            self.assertEqual(differences('femur', 'subject03', 2000, dict(good, **{field: '0' * 64}), reference), [field])
        self.assertIn('input_sha256', differences('femur', 'subject02', 2000, good, reference))
        with self.assertRaisesRegex(ValueError, 'no archived run'):
            differences('femur', 'subject03', 32, good, reference)  # femur subject03 had no smoke run

    def test_train_records_and_refuses_a_mismatch_and_stops_the_job(self):
        from argparse import Namespace
        from unittest import mock
        from experiments import exp68_pose_only_control as exp68
        reference = exp68.load_reference()
        good = reference['32']['femur/subject02']
        for observed, expected in ((good, []), (dict(good, input_sha256='0' * 64), ['input_sha256'])):
            with self.subTest(expected=expected), tempfile.TemporaryDirectory() as tmp:
                args = Namespace(output=Path(tmp) / 'smoke/femur-subject02/training', dataset='femur', subject='subject02', steps=32)

                def fake(a, order):
                    self.assertEqual(order, ('pose',))
                    folder = a.output / '32-femur-subject02-pose'
                    folder.mkdir(parents=True)
                    (folder / 'summary.json').write_text('{}')
                with mock.patch.object(exp68.exp64, 'train', fake), mock.patch.object(exp68, 'fingerprint', lambda summary: observed):
                    if expected:
                        with self.assertRaisesRegex(SystemExit, 'input_sha256'):
                            exp68.train(args)
                    else:
                        exp68.train(args)
                self.assertEqual(json.loads((args.output / 'samples.json').read_text())['differs'], expected)
                later = Namespace(**dict(vars(args), output=Path(tmp) / 'smoke/deepfluoro-subject02/training'))
                with mock.patch.object(exp68.exp64, 'train', side_effect=RuntimeError('trained')) as started:
                    with self.assertRaises(SystemExit if expected else RuntimeError):
                        exp68.train(later)
                self.assertEqual(started.called, not expected)  # an unpaired patient ends the job before the next one trains


class Decision(unittest.TestCase):  # R3
    def analyse(self, outcome, **kw):
        from experiments.exp68_pose_only_control import analyse
        return analyse(rows_for(outcome), networks(**kw))

    def test_equal_success_is_matched_and_shows_no_need_for_the_image_term(self):
        out = self.analyse(lambda d, s, v, i: 1.0 if v else 5.0)
        for baseline in ('native', 'fourier'):
            c = out['primary'][baseline]
            self.assertEqual((c['helped'], c['hurt'], c['matched'], c['difference']), (False, False, True, 0.0))
            self.assertEqual((c['success_pose'], c['success_image']), (23, 23))
        self.assertEqual(out['reading'], 'image term not shown to be needed')

    def test_a_large_loss_everywhere_means_the_image_term_helped(self):
        out = self.analyse(lambda d, s, v, i: 5.0 if i == 'pose' and v < 2 else 1.0)
        for c in out['primary'].values():
            self.assertTrue(c['helped'] and not c['matched'])
            self.assertGreater(c['difference'], 0.4)
        self.assertEqual(out['reading'], 'image term contributes, Fourier gradients provide it')

    def test_pose_only_doing_better_is_said(self):
        out = self.analyse(lambda d, s, v, i: 1.0 if i == 'pose' or v >= 2 else 5.0)
        for c in out['primary'].values():
            self.assertTrue(c['hurt'] and c['matched'] and not c['helped'])
        self.assertEqual(out['reading'], 'image term not shown to be needed; pose-only did better than native, fourier')

    def test_help_against_native_only(self):
        out = self.analyse(lambda d, s, v, i: 1.0 if i == 'native' or v >= 2 else 5.0)
        self.assertEqual((out['primary']['native']['helped'], out['primary']['fourier']['helped']), (True, False))
        self.assertEqual(out['reading'], 'image term contributes, Fourier gradients not shown to provide it')

    def test_other_patterns_make_no_claim(self):
        from experiments.exp68_pose_only_control import reading
        verdict = lambda helped, matched: dict(helped=helped, hurt=False, matched=matched)
        for native, fourier in ((verdict(False, False), verdict(False, True)), (verdict(False, True), verdict(True, True)),
                                (verdict(False, False), verdict(False, False))):
            self.assertEqual(reading(dict(native=native, fourier=fourier)), 'no claim about the image term')
        small = verdict(True, True)  # a small, consistent benefit is still a benefit
        self.assertEqual(reading(dict(native=small, fourier=small)), 'image term contributes, Fourier gradients provide it')

    def test_verdict_boundaries_are_strict(self):
        from experiments.exp68_pose_only_control import verdict
        self.assertEqual(verdict([0.0, 0.05]), dict(helped=False, hurt=False, matched=True))
        self.assertEqual(verdict([0.01, 0.10]), dict(helped=True, hurt=False, matched=False))
        self.assertEqual(verdict([-0.05, 0.0]), dict(helped=False, hurt=False, matched=True))
        self.assertEqual(verdict([-0.05, -0.01]), dict(helped=False, hurt=True, matched=True))

    def test_secondary_measures(self):
        out = self.analyse(lambda d, s, v, i: 1.0, pose=12.0)
        held = out['secondary']['held_out']['native']
        self.assertAlmostEqual(held['geometric_mean_ratio'], 1.2)
        self.assertEqual((held['patients_worse'], held['patients_better'], held['pose_only']), (9, 0, 'worse'))
        self.assertEqual(out['secondary']['median_held_out_before_mm'], dict(native=200.0, fourier=200.0, pose=200.0))
        from experiments.exp68_pose_only_control import analyse
        rows = rows_for(lambda *unused: 1.0)
        for exceptions, worse, wording in ((('subject06',), 8, 'worse'), (('subject02',), 7, 'no consistent difference')):
            held = analyse(rows, networks(exceptions=exceptions))['secondary']['held_out']['fourier']
            self.assertEqual((held['patients_worse'], held['pose_only']), (worse, wording))
        held = analyse(rows, networks(pose=8.0))['secondary']['held_out']['fourier']
        self.assertEqual((held['patients_better'], held['pose_only']), (9, 'better'))
        self.assertEqual(out['secondary']['median_step_s'], dict(native=1.0, fourier=0.54, pose=0.5))
        self.assertEqual(out['secondary']['acquired_start']['fourier'], dict(n=32, median_difference_mm=0.0, pose_closer=0, image_closer=0))

    def test_incomplete_rows_fail(self):
        from experiments.exp68_pose_only_control import analyse
        rows = rows_for(lambda *unused: 1.0)
        for bad in (rows[:-1], [r for r in rows if r['initializer'] != 'pose'], [r for r in rows if r['subject'] != 'subject05'], rows + rows[:1]):
            with self.assertRaises(ValueError):
                analyse(bad, networks())


class Archives(unittest.TestCase):  # R1, R2, R3: the comparators are exp65's published rows
    @classmethod
    def setUpClass(cls):
        from experiments.exp68_pose_only_control import ARCHIVES
        if not all(p.exists() for p in ARCHIVES):
            raise unittest.SkipTest('the exp65 archives are not part of the launch payload')

    def pose_archive(self, path, change=lambda name, value: value):
        """An exp68 results archive whose pose-only network is exp65's native network under another name."""
        from experiments.exp68_pose_only_control import ARCHIVES, patient_folders
        with zipfile.ZipFile(path, 'w') as z:
            for (d, s), folder in patient_folders(ARCHIVES).items():
                base = f'full/{d}-{s}'
                training = json.loads((folder / 'training' / 'training.json').read_text(encoding='utf-8'))
                training['jobs'] = [dict(j, arm='pose') for j in training['jobs'] if j['arm'] == 'cached']
                result = json.loads((folder / 'register' / 'result.json').read_text(encoding='utf-8'))
                result['rows'] = [dict(r, initializer='pose') for r in result['rows'] if r['initializer'] == 'native']
                result['checkpoints'] = dict(pose=result['checkpoints']['native'])
                summary = json.loads((folder / 'training' / f'2000-{d}-{s}-cached' / 'summary.json').read_text(encoding='utf-8'))
                summary = {k: v for k, v in summary.items() if k not in ('rows', 'validation_poses')}
                for name, value in (('training/training.json', training), ('register/result.json', result),
                                    (f'training/2000-{d}-{s}-pose/summary.json', summary)):
                    z.writestr(f'{base}/{name}', json.dumps(change(name, value)))
                z.writestr(f'{base}/register/trials.jsonl', ''.join(json.dumps(r) + '\n' for r in result['rows']))
        return path

    def test_reference_is_what_the_archives_say(self):
        from experiments.exp68_pose_only_control import ARCHIVES, build_reference, load_reference
        self.assertEqual(build_reference(ARCHIVES), load_reference())

    def test_aggregate_end_to_end_and_its_guards(self):
        from experiments.exp68_pose_only_control import aggregate
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            out = aggregate([self.pose_archive(tmp / 'a.zip')], tmp / 'out')
            self.assertEqual((out['primary']['native']['success_image'], out['primary']['native']['success_pose']), (54, 54))
            self.assertEqual((out['primary']['fourier']['success_image'], out['primary']['fourier']['n']), (53, 91))
            self.assertEqual(out['reading'], 'image term not shown to be needed')
            self.assertIn('54/91', (tmp / 'out' / 'report.md').read_text(encoding='utf-8'))

            def other_images(name, value):
                return dict(value, input_sha256='0' * 64) if name.endswith('summary.json') else value

            def other_recipe(name, value):
                return dict(value, config=dict(value['config'], lr=0.01)) if name.endswith('summary.json') else value

            def other_protocol(name, value):
                value = copy.deepcopy(value)
                if name.endswith('result.json'):
                    value['protocol']['sha256'] = '0' * 64
                return value
            with self.subTest('a repeated run'):  # a second run differs, but the first one counts
                again = aggregate([tmp / 'a.zip', self.pose_archive(tmp / 'c.zip', other_images)], tmp / 'again')
                self.assertEqual((again['primary'], len(again['repeated_and_not_counted'])), (out['primary'], 9))
                self.assertEqual(out['repeated_and_not_counted'], [])
            for i, (change, message) in enumerate(((other_images, 'input_sha256'), (other_recipe, 'recipe_sha256'), (other_protocol, 'protocol'))):
                with self.subTest(message), self.assertRaisesRegex(ValueError, message):
                    aggregate([self.pose_archive(tmp / f'b{i}.zip', change)], tmp / f'out{i}')


if __name__ == '__main__':
    unittest.main()
