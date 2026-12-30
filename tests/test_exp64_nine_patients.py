"""Behavior locks for exp64 (covers: R1, R2, R3, R4, R5, R6, R7, R8). Synthetic inputs only; no CT, mask or X-ray is read."""
import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch


class Roster(unittest.TestCase):  # R1
    def test_view_rule(self):
        from experiments.exp64_nine_patients import select_views
        names = [f'{i:03d}' for i in range(24)][::-1]
        self.assertEqual(select_views('deepfluoro', names), ['000', '005', '010', '015', '020'])
        self.assertEqual(select_views('femur', ['09', '04', '13']), ['04', '09', '13'])
        with self.assertRaises(ValueError):
            select_views('femur', ['04', '04'])
        with self.assertRaises(ValueError):
            select_views('deepfluoro', [])

    def test_acquired_views_need_image_and_pose(self):
        from experiments.exp64_nine_patients import acquired_views
        paths = ['femur/subject02/xrays/04.dcm', 'femur/subject02/xrays/04.pt', 'femur/subject02/xrays/06.dcm',
                 'femur/subject02/xrays/06.pt', 'femur/subject02/volume.nii.gz', 'femur/subject03/xrays/09.dcm']
        self.assertEqual(acquired_views(paths, 'femur', 'subject02'), ['04', '06'])
        with self.assertRaisesRegex(ValueError, 'images and poses'):
            acquired_views(paths[:3], 'femur', 'subject02')

    def test_frozen_roster_matches_catalog_and_plan(self):
        from experiments.exp64_nine_patients import PATIENTS, ROSTER, check_roster, load_catalog
        roster = json.loads(ROSTER.read_text(encoding='utf-8'))
        check_roster(roster, load_catalog())
        self.assertEqual(set(roster['patients']), {f'{d}/{s}' for d, s in PATIENTS})
        views = {k: len(v['views']) for k, v in roster['patients'].items()}
        self.assertEqual(sum(n for k, n in views.items() if k.startswith('deepfluoro')), 52)
        self.assertEqual(sum(n for k, n in views.items() if k.startswith('femur')), 39)

    def test_check_roster_rejects_changes(self):
        from experiments.exp64_nine_patients import ROSTER, check_roster, load_catalog
        roster, catalog = json.loads(ROSTER.read_text(encoding='utf-8')), load_catalog()
        for mutate in (lambda r: r['patients']['femur/subject02']['views'].pop(),
                       lambda r: r['patients']['deepfluoro/subject03'].__setitem__('warp_size', 1),
                       lambda r: r['patients']['femur/subject04']['mask'].__setitem__('sha256', 'x' * 64),
                       lambda r: r['patients'].pop('femur/subject05'),
                       lambda r: r.__setitem__('hf_revision', '0' * 40)):
            bad = copy.deepcopy(roster)
            mutate(bad)
            with self.assertRaises(ValueError):
                check_roster(bad, catalog)


class SubjectIdentity(unittest.TestCase):  # R2
    def test_subject01_keeps_development_pins(self):
        from experiments.learning_protocol import DEVELOPMENT_VIEWS, MASK_SHA256, WARP_SHA256, subject_identity
        for d in ('deepfluoro', 'femur'):
            self.assertEqual(subject_identity(d, 'subject01'), dict(warp_sha256=WARP_SHA256[d], warp_size=360,
                                                                   mask_sha256=MASK_SHA256[d], views=DEVELOPMENT_VIEWS[d]))

    def test_rostered_subject_and_unknown_subject(self):
        from experiments.exp64_nine_patients import ROSTER
        from experiments.learning_protocol import subject_identity
        entry = json.loads(ROSTER.read_text(encoding='utf-8'))['patients']['femur/subject02']
        self.assertEqual(subject_identity('femur', 'subject02'), dict(warp_sha256=entry['warp_sha256'], warp_size=entry['warp_size'],
                                                                      mask_sha256=entry['mask']['sha256'], views=entry['views']))
        with self.assertRaisesRegex(ValueError, 'roster'):
            subject_identity('femur', 'subject09')

    def test_warp_and_mask_checked_against_their_subject(self):
        from experiments.learning_protocol import verify_mask, verify_warp
        with tempfile.TemporaryDirectory() as tmp:
            warp, mask = Path(tmp) / 'warp.txt', Path(tmp) / 'mask.nii.gz'
            warp.write_bytes(b'x' * 357)
            mask.write_bytes(b'mask bytes')
            pinned = dict(warp_sha256=hashlib.sha256(b'x' * 357).hexdigest(), warp_size=357,
                          mask_sha256=hashlib.sha256(b'other').hexdigest(), views=['04'])
            with patch('experiments.learning_protocol.subject_identity', return_value=pinned):
                verify_warp(warp, 'femur', 'subject02')
                with self.assertRaisesRegex(ValueError, 'mask identity differs from pinned subject02'):
                    verify_mask(mask, 'femur', Path(tmp) / 'missing-volume', 'subject02')
                warp.write_bytes(b'y' * 357)
                with self.assertRaisesRegex(ValueError, 'warp identity differs from pinned subject02'):
                    verify_warp(warp, 'femur', 'subject02')
            warp.write_bytes(b'x' * 357)
            with self.assertRaisesRegex(ValueError, 'warp identity differs from pinned subject01'):
                verify_warp(warp, 'femur')


def summary(arm='cached', steps=500, subject='subject02', **changes):
    from experiments.exp50_fourier_training_speed import SCHEMA, SEED
    from experiments.learning_protocol import FOUNDATION_SHA256, subject_identity
    backend = dict(triton_slice=1, triton_warp=1, torch_slice=0, torch_warp=0) if arm == 'fourier2' else dict(triton_slice=0, triton_warp=0, torch_slice=0, torch_warp=0)
    backward = dict(triton_slice_backward=1, triton_warp_backward=1) if arm == 'fourier2' else dict(triton_slice_backward=0, triton_warp_backward=0)
    rows = [dict(step=i + 1, seconds=0.5, metrics=dict(loss=0.1), image_loss_gradient_norm=1.0, backend=backend, backward=backward)
            for i in range(steps)]
    value = dict(schema=SCHEMA, seed=SEED, status='complete', dataset='femur', subject=subject, arm=arm, repeat=0,
                 phase={32: 'pilot', 500: 'main', 2000: 'long'}[steps], steps=steps, foundation_sha256=FOUNDATION_SHA256,
                 warp_sha256=subject_identity('femur', subject)['warp_sha256'], rows=rows,
                 counts=dict(target=steps, prediction=steps, model=steps), image_to_pose_probe=dict(connected=True, norm=1.0),
                 warmup_optimizer_steps=[1.0], finite=True, kept_positive=True, parameters_changed=True,
                 config=dict(batch_size=16, n_total_itrs=2000 if steps == 2000 else 500, n_warmup_itrs=10, n_grad_accum_itrs=1,
                             n_samples=500, lr=.001, weight_ncc=1., weight_geo=.01, weight_dice=0., weight_haus=0.),
                 imports_start=dict(diffdrr_files={'a.py': '1'}), imports_end=dict(diffdrr_files={'a.py': '1'}),
                 diffdrr_source={'a.py': '1'}, gpu_uuid='GPU-1', setup_s=20.0, training_loop_s=250.0, checkpoint_sha256='c' * 64)
    if arm == 'pose':  # exp68: XVR's geodesic_only step has no predicted-pose render, no image gradient and no image term
        value['counts']['prediction'] = 0
        del value['image_to_pose_probe']
        value['config'].update(weight_ncc=0., geodesic_only=True)
        for row in rows:
            row.update(image_loss_gradient_norm=None, metrics=dict(mncc=0.0, dgeo=40.0, loss=0.4, kept=1.0))
    if arm == 'fourier2':
        value['fourier_config'] = dict(blocks=[2] * 3, block_res=64, pad_mult=2, spectra_real_imag_dtype='torch.float32')
    value.update(changes)
    return value


def receipts(pid=7, cache_files=None):
    empty = hashlib.sha256(b'{}').hexdigest()
    keys = ('TRITON_CACHE_DIR', 'CUDA_CACHE_PATH', 'TORCHINDUCTOR_CACHE_DIR')
    environment = dict(pid=pid, allocator='expandable_segments:True',
                       environment=dict(PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True', PYTORCH_ALLOC_CONF=None, CUDA_VISIBLE_DEVICES='0'),
                       cache_initial={k: dict(path=f'/c/{k}', files=cache_files or {}, sha256=empty) for k in keys})
    end = dict(pid=pid, effective_allocator=dict(backend='native', expandable_segments_observed=True))
    return environment, end


class Training(unittest.TestCase):  # R3
    def job(self, arm='cached', steps=500):
        return dict(dataset='femur', subject='subject02', arm=arm, steps=steps)

    def test_complete_jobs_validate(self):
        from experiments.exp64_nine_patients import validate_training
        for arm in ('cached', 'fourier2'):
            for steps in (32, 500):
                value = summary(arm, steps)
                validate_training(value, value['rows'], *receipts(), self.job(arm, steps), pid=7)

    def test_rejections(self):
        from experiments.exp64_nine_patients import validate_training
        cases = [
            (summary(status='failed'), None, {}),
            (summary(subject='subject03'), None, {}),
            (summary(warp_sha256='0' * 64), None, {}),
            (summary(parameters_changed=False), None, {}),
            (summary(config=dict(summary()['config'], lr=.01)), None, {}),
            (summary('fourier2', fourier_config=dict(blocks=[4] * 3, block_res=64, pad_mult=2, spectra_real_imag_dtype='torch.float32')), 'fourier2', {}),
            (summary(counts=dict(target=499, prediction=500, model=500)), None, {}),
        ]
        for value, arm, extra in cases:
            with self.subTest(value=value.get('status'), arm=arm):
                with self.assertRaises(ValueError):
                    validate_training(value, value['rows'], *receipts(), self.job(arm or 'cached'), pid=7)
        value = summary('fourier2')
        value['rows'][3]['backend'] = dict(triton_slice=0, triton_warp=1, torch_slice=1, torch_warp=0)
        with self.assertRaisesRegex(ValueError, 'Fourier backend'):
            validate_training(value, value['rows'], *receipts(), self.job('fourier2'), pid=7)
        value = summary()
        with self.assertRaisesRegex(ValueError, 'journal'):
            validate_training(value, value['rows'][:-1], *receipts(), self.job(), pid=7)
        with self.assertRaisesRegex(ValueError, 'receipt'):
            validate_training(value, value['rows'], *receipts(pid=8), self.job(), pid=7)
        with self.assertRaisesRegex(ValueError, 'cold'):
            validate_training(value, value['rows'], *receipts(cache_files={'x': '1'}), self.job(), pid=7)

    def test_pose_only_job_validates_and_fails_closed(self):
        """exp68: the pose-only job is accepted only if no update rendered or differentiated a predicted image."""
        from experiments.exp64_nine_patients import training_command, validate_training
        job = self.job('pose', 2000)
        for steps in (32, 2000):
            value = summary('pose', steps)
            validate_training(value, value['rows'], *receipts(), self.job('pose', steps), pid=7)
        text = ' '.join(training_command(job, Path('/o/x'), Path('/o/x-env.json'), LongBudget.PATHS))
        self.assertIn('--arm pose ', text)
        base = summary('pose', 2000)

        def changed_row(**values):
            return [*base['rows'][:7], dict(base['rows'][7], **values), *base['rows'][8:]]
        metrics = base['rows'][7]['metrics']
        cases = {'image term kept': dict(config=dict(base['config'], weight_ncc=1.)),
                 'not the pose-only mode': dict(config={k: v for k, v in base['config'].items() if k != 'geodesic_only'}),
                 'another pose weight': dict(config=dict(base['config'], weight_geo=1.)),
                 'prediction rendered': dict(counts=dict(target=2000, prediction=2000, model=2000)),
                 'image gradient seen': dict(rows=changed_row(image_loss_gradient_norm=0.1)),
                 'image similarity logged': dict(rows=changed_row(metrics=dict(metrics, mncc=0.5))),
                 'loss is not the pose term': dict(rows=changed_row(metrics=dict(metrics, loss=0.9))),
                 'more than the pose term with a blank sample': dict(rows=changed_row(metrics=dict(metrics, kept=0.9375, loss=0.43))),
                 'Fourier backend used': dict(rows=changed_row(backend=dict(triton_slice=1, triton_warp=0, torch_slice=0, torch_warp=0))),
                 'nonfinite update': dict(rows=changed_row(metrics=dict(metrics, dgeo=float('nan'))))}
        for name, change in cases.items():
            value = dict(base, **change)
            with self.subTest(name), self.assertRaises(ValueError):
                validate_training(value, value['rows'], *receipts(), job, pid=7)
        partly_blank = dict(base, rows=changed_row(metrics=dict(metrics, kept=0.9375, loss=0.39)))
        validate_training(partly_blank, partly_blank['rows'], *receipts(), job, pid=7)  # XVR leaves blank samples out of the loss
        value = summary('cached', 2000)
        value['config']['geodesic_only'] = True
        with self.assertRaisesRegex(ValueError, 'recipe'):  # an image-trained arm must not be a pose-only run
            validate_training(value, value['rows'], *receipts(), self.job('cached', 2000), pid=7)

    def test_order_is_counterbalanced_and_command_carries_subject(self):
        from experiments.exp64_nine_patients import training_command, training_order
        self.assertEqual(training_order(0), ('cached', 'fourier2'))
        self.assertEqual(training_order(1), ('fourier2', 'cached'))
        command = training_command(dict(dataset='femur', subject='subject03', arm='fourier2', steps=32), Path('/o/x'), Path('/o/x-env.json'),
                                   dict(data_root='/d', upstream='/u', foundation='/f.pth', warp='/w.txt', private_root='/p', archive_sha='a' * 64))
        text = ' '.join(command)
        for piece in ('--wrapped-worker', '--subject subject03', '--arm fourier2', '--steps 32', '--phase pilot', '--repeat 0', '--warp /w.txt'):
            self.assertIn(piece, text)


class Registration(unittest.TestCase):  # R4
    def test_both_arms_use_the_full_pyramid(self):
        from experiments.exp61_staged_pipeline import arm_settings as exp61_settings
        from experiments.exp64_nine_patients import ARMS, arm_settings
        recipe = dict(scales=[24, 12, 6], n_itrs=[500, 500, 500], patience=[10, 10, 10])
        self.assertEqual(ARMS, ('xvr-pyramid', 'fourier-pyramid'))
        self.assertEqual(arm_settings(recipe), {a: exp61_settings(recipe)[a] for a in ARMS})

    def test_orders_are_seeded_permutations(self):
        from experiments.exp64_nine_patients import ARMS, arm_order, initializer_order
        self.assertEqual(arm_order('femur', 'subject02', '04', 'native'), arm_order('femur', 'subject02', '04', 'native'))
        self.assertEqual(sorted(arm_order('femur', 'subject02', '04', 'native')), sorted(ARMS))
        orders = {tuple(initializer_order('deepfluoro', 'subject02', f'{v:03d}')) for v in range(0, 100, 5)}
        self.assertEqual(orders, {('native', 'fourier'), ('fourier', 'native')})


# Femur subject02 view 07, native initializer (Kaggle attempt 2): the requested start, and that start after XVR's Pose round trip
# (ZXY Euler angles + R^T t, rebuilt as R'(R^T t)) in float32. exp43's elementwise guard stopped the run on this pair.
REQUESTED_0207 = [[-0.9933082461357117, -0.029037930071353912, -0.11178300529718399, 1.3045654296875],
                  [0.0333833247423172, -0.9987501502037048, -0.037199199199676514, -827.1724853515625],
                  [-0.11056312918663025, -0.04068189859390259, 0.993036150932312, -5.060028076171875], [0.0, 0.0, 0.0, 1.0]]
EFFECTIVE_0207 = [[-0.9933083653450012, -0.029037846252322197, -0.11178302764892578, 1.3046832084655762],
                  [0.03338317945599556, -0.9987501502037048, -0.03719915449619293, -827.1725463867188],
                  [-0.11056312918663025, -0.04068189859390259, 0.993036150932312, -5.059976577758789], [0.0, 0.0, 0.0, 1.0]]


class StartGuard(unittest.TestCase):  # R7
    @staticmethod
    def pair():
        import numpy as np
        return np.array([REQUESTED_0207], dtype=np.float32), np.array([EFFECTIVE_0207], dtype=np.float32)

    def test_accepts_xvr_float32_round_trip(self):
        import numpy as np
        from experiments.exp64_nine_patients import check_native_start
        requested, effective = self.pair()
        self.assertFalse(np.allclose(requested, effective, atol=1e-4, rtol=1e-5))  # the elementwise rule that stopped the run
        check_native_start(requested, effective)

    def test_rejects_real_changes(self):
        import numpy as np
        from experiments.exp64_nine_patients import check_native_start
        requested, effective = self.pair()
        tolerance = 1e-4 + 1e-5 * float(np.linalg.norm(effective[0, :3, 3]))  # 8.4e-3 mm at |t| = 827 mm
        changes = {'translation just past the tolerance': (0, 3, 1.2 * tolerance), 'translation, large component': (1, 3, 0.05),
                   'rotation entry': (0, 1, 1e-3), 'bottom row': (3, 0, 1e-3)}
        for name, (i, j, delta) in changes.items():
            with self.subTest(name), self.assertRaisesRegex(ValueError, 'differs from the frozen learned matrix'):
                changed = effective.copy()
                changed[0, i, j] += np.float32(delta)
                check_native_start(requested, changed)
        nearly = effective.copy()
        nearly[0, 0, 3] += np.float32(0.8 * tolerance)
        check_native_start(requested, nearly)

    def test_rejects_nonfinite_entries(self):  # inf - x is inf and inf <= inf, so the tolerance alone would let inf pass
        import numpy as np
        from experiments.exp64_nine_patients import check_native_start
        requested, effective = self.pair()
        for i, j, value in ((0, 3, np.inf), (0, 1, np.inf), (2, 3, np.nan)):
            with self.subTest((i, j, value)), self.assertRaisesRegex(ValueError, 'not finite'):
                changed = effective.copy()
                changed[0, i, j] = value
                check_native_start(requested, changed)


def rows_for(patients, outcome):
    """outcome(dataset, subject, view_index, initializer, arm) -> final mTRE."""
    rows = []
    for dataset, subject, n in patients:
        for v in range(n):
            for init in ('native', 'fourier'):
                for arm in ('xvr-pyramid', 'fourier-pyramid'):
                    rows.append(dict(dataset=dataset, subject=subject, view=f'{v:02d}', initializer=init, method=arm,
                                     final_mtre_mm=outcome(dataset, subject, v, init, arm), init_mtre_mm=20.0,
                                     inference_s=0.1, reg_time_s=10.0 if arm == 'xvr-pyramid' else 12.0))
    return rows


PATIENTS9 = [('deepfluoro', f'subject0{i}', 4) for i in range(2, 7)] + [('femur', f'subject0{i}', 3) for i in range(2, 6)]


def training9(native=500.0, fourier=300.0):
    return {(d, s): dict(native=native, fourier=fourier) for d, s, _ in PATIENTS9}


def setup9():
    return {(d, s): dict(register_s=4.0, fourier_s=4.0, fourier_view_s=[0.1] * n) for d, s, n in PATIENTS9}


class Aggregation(unittest.TestCase):  # R5, R6
    def test_identical_outcomes_are_matched(self):
        from experiments.exp64_nine_patients import analyse
        rows = rows_for(PATIENTS9, lambda d, s, v, i, a: 1.0 if v else 5.0)
        out = analyse(rows, training9(), setup9())
        pipe = out['pooled']['pipeline']
        self.assertEqual((pipe['gained'], pipe['lost']), (0, 0))
        self.assertEqual(pipe['bootstrap_95'], [0.0, 0.0])
        self.assertTrue(out['decision']['matched_success'])
        self.assertFalse(out['decision']['femur_refinement_gain'])
        self.assertAlmostEqual(out['pooled']['training_ratio']['median'], 500 / 300)
        self.assertGreater(out['pooled']['pipeline']['time_ratio']['median'], 1.0)

    def test_fourier_initializer_losing_views_is_not_matched(self):
        from experiments.exp64_nine_patients import analyse
        rows = rows_for(PATIENTS9, lambda d, s, v, i, a: 5.0 if (i == 'fourier' and v < 2) else 1.0)
        out = analyse(rows, training9(), setup9())
        self.assertEqual(out['pooled']['pipeline']['lost'], 18)
        self.assertLess(out['pooled']['pipeline']['bootstrap_95'][0], -0.10)
        self.assertFalse(out['decision']['matched_success'])

    def test_femur_gain_needs_significance_and_three_patients(self):
        from experiments.exp64_nine_patients import analyse
        # fourier-pyramid rescues every femur start in all four patients: 24 gained, p < 0.05
        rows = rows_for(PATIENTS9, lambda d, s, v, i, a: 1.0 if (a == 'fourier-pyramid' or d != 'femur') else 5.0)
        out = analyse(rows, training9(), setup9())
        self.assertEqual(out['femur']['refinement']['gained'], 24)
        self.assertEqual(out['femur']['refinement']['patients_better'], 4)
        self.assertTrue(out['decision']['femur_refinement_gain'])
        # same gains concentrated in two patients: significant but not replicated across patients
        rows = rows_for(PATIENTS9, lambda d, s, v, i, a: 1.0 if (a == 'fourier-pyramid' or d != 'femur' or s in ('subject04', 'subject05')) else 5.0)
        out = analyse(rows, training9(), setup9())
        self.assertEqual(out['femur']['refinement']['patients_better'], 2)
        self.assertFalse(out['decision']['femur_refinement_gain'])

    def test_bootstrap_is_reproducible(self):
        from experiments.exp64_nine_patients import analyse
        rows = rows_for(PATIENTS9, lambda d, s, v, i, a: 5.0 if (i == 'fourier' and s == 'subject03' and v == 0) else 1.0)
        a, b = analyse(rows, training9(), setup9()), analyse(rows, training9(), setup9())
        self.assertEqual(a['pooled']['pipeline']['bootstrap_95'], b['pooled']['pipeline']['bootstrap_95'])

    def test_incomplete_or_duplicated_rows_fail_closed(self):
        from experiments.exp64_nine_patients import analyse
        rows = rows_for(PATIENTS9, lambda *unused: 1.0)
        with self.assertRaisesRegex(ValueError, 'Incomplete'):
            analyse(rows[:-1], training9(), setup9())
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            analyse(rows + rows[:1], training9(), setup9())
        with self.assertRaisesRegex(ValueError, 'patients'):
            analyse([r for r in rows if r['subject'] != 'subject05' or r['dataset'] != 'femur'], training9(), setup9())

    def test_decision_boundaries(self):
        from experiments.exp64_nine_patients import decide
        pooled, femur = dict(bootstrap_95=[-0.0999, 0.05]), dict(sign_test_p=0.049, gained=10, lost=2, patients_better=3)
        self.assertEqual(decide(pooled, femur), dict(matched_success=True, femur_refinement_gain=True))
        self.assertFalse(decide(dict(bootstrap_95=[-0.10, 0.05]), femur)['matched_success'])  # the lower end must clear -0.10
        for name, change in {'p at alpha': dict(sign_test_p=0.05), 'two patients better': dict(patients_better=2),
                             'more losses than gains': dict(gained=2, lost=10), 'no discordant starts': dict(gained=0, lost=0)}.items():
            with self.subTest(name):
                self.assertFalse(decide(pooled, dict(femur, **change))['femur_refinement_gain'])

    def test_pipeline_total_charges_training_setup_and_views(self):
        from experiments.exp64_nine_patients import pipeline_total
        rows = [dict(inference_s=0.5, reg_time_s=10.0), dict(inference_s=0.5, reg_time_s=20.0)]
        setup = dict(register_s=3.0, fourier_s=4.0, fourier_view_s=[1.0, 1.0])
        self.assertEqual(pipeline_total(rows, 100.0, setup, fourier=False), 134.0)
        self.assertEqual(pipeline_total(rows, 100.0, setup, fourier=True), 140.0)


GPU = '1dae748a-1568-ee1e-3672-a077ad5b1d70'
STAGES = [[64, 64], [128, 128], [256, 256]]


def patient_record(dataset='deepfluoro', subject='subject03'):
    """A complete synthetic training.json and result.json for a rostered patient (no CT or checkpoint)."""
    from experiments.exp64_nine_patients import SCHEMA
    from experiments.learning_protocol import subject_identity
    views, shas = subject_identity(dataset, subject)['views'], dict(native='a' * 64, fourier='b' * 64)
    rows = [dict(dataset=dataset, subject=subject, view=v, initializer=i, method=a, checkpoint_sha256=shas[i], init_mtre_mm=20.0,
                 start_mtre_mm=20.0, final_mtre_mm=1.0, inference_s=0.1, reg_time_s=10.0, blank_start=False, stage_shapes=copy.deepcopy(STAGES))
            for v in views for i in ('native', 'fourier') for a in ('xvr-pyramid', 'fourier-pyramid')]
    result = dict(schema=SCHEMA, kind='registration', status='complete', dataset=dataset, subject=subject, views=views,
                  protocol=dict(smoke=False, arms={'xvr-pyramid': dict(scales=[8, 4, 2])}), checkpoints=shas, gpu=dict(uuid=GPU),
                  setup=dict(register_s=4.0, fourier_s=4.0, view=[dict(view=v, fourier_view_s=0.1) for v in views]), rows=rows)
    training = dict(schema=SCHEMA, kind='training', status='complete', dataset=dataset, subject=subject, steps=500,
                    jobs=[dict(arm='cached', status='complete', checkpoint_sha256=shas['native'], training_s=500.0, gpu_uuid='GPU-' + GPU),
                          dict(arm='fourier2', status='complete', checkpoint_sha256=shas['fourier'], training_s=300.0, gpu_uuid='GPU-' + GPU)])
    return training, result, list(rows)


def write_patient(root, training, result, journal):
    (root / 'training').mkdir(parents=True)
    (root / 'register').mkdir()
    (root / 'training' / 'training.json').write_text(json.dumps(training), encoding='utf-8')
    (root / 'register' / 'result.json').write_text(json.dumps(result), encoding='utf-8')
    (root / 'register' / 'trials.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in journal), encoding='utf-8')
    return root


class LoadPatient(unittest.TestCase):  # R8
    def test_complete_patient_loads(self):
        from experiments.exp64_nine_patients import load_patient
        with tempfile.TemporaryDirectory() as tmp:
            key, rows, times, setup, meta = load_patient(write_patient(Path(tmp), *patient_record()))
        self.assertEqual((key, len(rows), times), (('deepfluoro', 'subject03'), 20, dict(native=500.0, fourier=300.0)))
        self.assertEqual((setup['register_s'], len(setup['fourier_view_s']), meta['protocol']['smoke']), (4.0, 5, False))

    def test_fails_closed(self):
        from experiments.exp64_nine_patients import load_patient

        def drop_view(t, r, j):
            first = r['views'][0]
            r['rows'] = [x for x in r['rows'] if x['view'] != first]
            j[:] = r['rows']

        def add(row):
            def change(t, r, j):
                r['rows'].append(dict(r['rows'][0], **row))
                j[:] = r['rows']
            return change

        def row(**values):
            def change(t, r, j):
                r['rows'][0].update(values)
                j[:] = r['rows']
            return change
        mutations = {'whole view missing': drop_view, 'unrostered view': add(dict(view='999')),
                     'unexpected arm': add(dict(method='xvr-final')), 'infinite time': row(reg_time_s=float('inf')),
                     'zero time': row(reg_time_s=0.0), 'null final mTRE': row(final_mtre_mm=None),
                     'nonfinite marker': row(nonfinite=['final_mtre_mm']), 'two stages': row(stage_shapes=STAGES[:2]),
                     'arms on different stages': row(stage_shapes=[[32, 32], [128, 128], [256, 256]]),
                     'journal differs': lambda t, r, j: j.pop(),
                     'training on another GPU': lambda t, r, j: t['jobs'][1].update(gpu_uuid='GPU-0'),
                     'nonfinite training time': lambda t, r, j: t['jobs'][0].update(training_s=float('nan')),
                     'nonfinite setup time': lambda t, r, j: r['setup'].update(fourier_s=-1.0)}
        for name, mutate in mutations.items():
            with self.subTest(name), tempfile.TemporaryDirectory() as tmp:
                training, result, journal = patient_record()
                mutate(training, result, journal)
                with self.assertRaises(ValueError):
                    load_patient(write_patient(Path(tmp), training, result, journal))

    def test_protocols_must_agree(self):
        from experiments.exp64_nine_patients import ROSTER, check_protocols
        from experiments.learning_protocol import subject_identity
        from experiments.validation_protocol import registration_recipe
        roster = hashlib.sha256(ROSTER.read_bytes().replace(b'\r\n', b'\n')).hexdigest()

        def protocol(dataset, subject, **changes):
            pinned = subject_identity(dataset, subject)
            p = dict(schema='s', dataset=dataset, subject=subject, roster_sha256=roster, recipe=registration_recipe(dataset, 'native', subject), smoke=False,
                     mask_sha256=pinned['mask_sha256'], warp_sha256=pinned['warp_sha256'], search=dict(candidates=64), sha256='x' + subject)
            return dict(p, **changes)
        good = {('deepfluoro', 'subject02'): protocol('deepfluoro', 'subject02'), ('deepfluoro', 'subject03'): protocol('deepfluoro', 'subject03'),
                ('femur', 'subject02'): protocol('femur', 'subject02'), ('femur', 'subject04'): protocol('femur', 'subject04')}
        check_protocols(good)
        bad = {'other budget': (('deepfluoro', 'subject03'), dict(recipe=dict(good['deepfluoro', 'subject03']['recipe'], n_itrs=[100, 50, 5]))),
               'subject04 linearized twice': (('femur', 'subject04'), dict(recipe=good['femur', 'subject02']['recipe'])),
               'other search': (('femur', 'subject02'), dict(search=dict(candidates=8))),
               'other roster': (('deepfluoro', 'subject02'), dict(roster_sha256='0' * 64)),
               'other mask': (('deepfluoro', 'subject02'), dict(mask_sha256='0' * 64)),
               'smoke': (('deepfluoro', 'subject02'), dict(smoke=True))}
        for name, (key, change) in bad.items():
            with self.subTest(name), self.assertRaises(ValueError):
                changed = dict(good)
                changed[key] = dict(good[key], **change)
                check_protocols(changed)


class AcquiredIntensity(unittest.TestCase):
    """XVR's scripts give femur subject04's X-rays no intensity steps, because the files are already linearized."""
    STEPS = ('linearize', 'subtract_background', 'equalize')

    def test_only_femur_subject04_skips_the_steps(self):
        from experiments.exp35_coverage import ALREADY_LINEARIZED_SUBJECTS
        from experiments.exp64_nine_patients import PATIENTS
        from experiments.validation_protocol import registration_recipe
        for dataset, subject in (*PATIENTS, ('deepfluoro', 'subject01'), ('femur', 'subject01')):
            usual, own = registration_recipe(dataset, 'native', 'subject01'), registration_recipe(dataset, 'native', subject)
            stored_linear = (dataset, subject) == ('femur', 'subject04')
            self.assertEqual(stored_linear, (dataset, subject) in ALREADY_LINEARIZED_SUBJECTS)
            self.assertEqual(own, dict(usual, **dict.fromkeys(self.STEPS, False)) if stored_linear else usual)

    def test_the_protocols_of_the_other_patients_are_the_archived_ones(self):
        from experiments.exp64_nine_patients import PATIENTS, ROSTER, protocol
        archived = json.loads((ROSTER.parent / '2026-12-22-exp68-reference.json').read_text(encoding='utf-8'))['protocol_sha256']

        def digest(path):  # the workers' checkouts have LF line ends
            return hashlib.sha256(path.read_bytes().replace(b'\r\n', b'\n')).hexdigest()
        with patch('experiments.exp64_nine_patients.sha256_file', digest), patch('experiments.exp55_end_to_end_success.sha256_file', digest):
            changed = [p for p in PATIENTS if protocol(*p, False)[0]['sha256'] != archived['/'.join(p)]]
        self.assertEqual(changed, [('femur', 'subject04')])

    def test_the_network_gets_the_recipes_image_and_never_a_blank_one(self):
        import torch
        from experiments.validation_protocol import read_network_xray
        calls = []

        def read_xray(path, **kw):
            calls.append((path, kw))
            return (torch.zeros if path == 'blank' else torch.rand)(1, 1, 4, 4), dict(sdd=1.0), False
        for subject, steps in (('subject02', True), ('subject04', False)):
            image, intrinsics = read_network_xray(read_xray, 'x.dcm', 'femur', subject, 20)
            self.assertEqual((tuple(image.shape), intrinsics), ((1, 1, 4, 4), dict(sdd=1.0)))
            self.assertEqual(calls[-1], ('x.dcm', dict(crop=20, subtract_background=steps, linearize=steps)))
        read_network_xray(read_xray, 'x.dcm', 'deepfluoro', 'subject02', 100)
        self.assertEqual(calls[-1][1], dict(crop=100, subtract_background=False, linearize=True))
        with self.assertRaisesRegex(ValueError, 'blank'):
            read_network_xray(read_xray, 'blank', 'femur', 'subject04', 20)

    def test_training_and_registration_use_them(self):  # neither runs without a GPU, so this reads their calls
        import ast
        from experiments.exp64_nine_patients import ROOT
        for name, views in (('exp64_nine_patients', 2), ('exp50_fourier_training_speed', 0)):
            calls = [n for n in ast.walk(ast.parse((ROOT / f'experiments/{name}.py').read_text(encoding='utf-8'))) if isinstance(n, ast.Call)]
            named = [(c.func.id, {k.arg for k in c.keywords}) for c in calls if isinstance(c.func, ast.Name)]
            self.assertEqual([n for n, _ in named].count('read_network_xray'), 1)
            self.assertNotIn('read_xray', [n for n, _ in named])
            self.assertEqual([k for n, k in named if n == '_load_deepfluoro_view'], [{'H', 'device', 'already_linearized'}] * views)


class Subject01Rows(unittest.TestCase):  # R8
    @staticmethod
    def lanes():
        from experiments.exp61_staged_pipeline import INPUTS, SCHEMA
        frozen = json.loads(INPUTS.read_text(encoding='utf-8'))
        out = []
        for dataset in ('deepfluoro', 'femur'):
            views = frozen[dataset]['views']
            for part in (views[0::2], views[1::2]):
                rows = [dict(dataset=dataset, subject='subject01', view=v, initializer=i, method=a, final_mtre_mm=1.0)
                        for v in part for i in ('native', 'fourier-R1', 'fourier-R2') for a in ('xvr-pyramid', 'fourier-pyramid', 'xvr-final')]
                out.append(dict(schema=SCHEMA, status='complete', dataset=dataset, views=part, protocol=dict(smoke=False), rows=rows))
        return out

    def test_complete_lanes_give_rows(self):
        from experiments.exp64_nine_patients import subject01_rows
        rows = subject01_rows(self.lanes())
        self.assertEqual(len({(r['dataset'], r['view']) for r in rows}), 36)

    def test_incomplete_or_smoke_lanes_fail(self):
        from experiments.exp64_nine_patients import subject01_rows
        cases = {'lane missing': lambda lanes: lanes.pop(), 'smoke': lambda lanes: lanes[0]['protocol'].update(smoke=True),
                 'nonfinite': lambda lanes: lanes[1].update(status='nonfinite'), 'other schema': lambda lanes: lanes[2].update(schema='x'),
                 'lanes overlap': lambda lanes: lanes[1].update(views=lanes[0]['views'] + lanes[1]['views'], rows=lanes[0]['rows'] + lanes[1]['rows'])}
        for name, mutate in cases.items():
            with self.subTest(name), self.assertRaises(ValueError):
                lanes = self.lanes()
                mutate(lanes)
                subject01_rows(lanes)


class LongBudget(unittest.TestCase):  # R9: exp65 reruns the nine patients with 2000-update initializers
    PATHS = dict(data_root='/d', upstream='/u', foundation='/f.pth', warp='/w.txt', private_root='/p', archive_sha='a' * 64)

    def job(self, arm='cached', steps=2000):
        return dict(dataset='femur', subject='subject02', arm=arm, steps=steps)

    def test_worker_budgets(self):
        """Each budget names its phase and the cosine schedule length; 2000 updates need a 2000-update schedule, because
        XVR's WarmupCosineSchedule raises the learning rate again after t_total. 32 and 500 keep their recorded schedule."""
        from experiments.exp50_fourier_training_speed import BUDGETS
        self.assertEqual(BUDGETS, {32: ('pilot', 500), 110: ('timing', 2000), 500: ('main', 500), 2000: ('long', 2000)})

    def test_2000_update_jobs_validate(self):
        from experiments.exp64_nine_patients import validate_training
        for arm in ('cached', 'fourier2'):
            value = summary(arm, 2000)
            validate_training(value, value['rows'], *receipts(), self.job(arm), pid=7)

    def test_2000_updates_reject_the_500_update_schedule_or_phase(self):
        from experiments.exp64_nine_patients import validate_training
        value = summary('cached', 2000, config=dict(summary()['config']))
        with self.assertRaisesRegex(ValueError, 'recipe'):
            validate_training(value, value['rows'], *receipts(), self.job(), pid=7)
        value = summary('cached', 2000, phase='main')
        with self.assertRaisesRegex(ValueError, 'identity'):
            validate_training(value, value['rows'], *receipts(), self.job(), pid=7)
        value = summary('cached', 500)
        with self.assertRaisesRegex(ValueError, 'identity'):
            validate_training(value, value['rows'], *receipts(), self.job(steps=2000), pid=7)

    def test_command_timeout_and_unknown_budget(self):
        from experiments.exp64_nine_patients import TRAIN_TIMEOUT_S, training_command
        text = ' '.join(training_command(self.job(), Path('/o/x'), Path('/o/x-env.json'), self.PATHS))
        for piece in ('--steps 2000', '--phase long', '--subject subject02', '--arm cached'):
            self.assertIn(piece, text)
        self.assertGreaterEqual(TRAIN_TIMEOUT_S[2000], 3 * TRAIN_TIMEOUT_S[500])  # 4x the updates of a ~520 s native run
        with self.assertRaisesRegex(ValueError, 'outside the plan'):
            training_command(self.job(steps=1000), Path('/o/x'), Path('/o/x-env.json'), self.PATHS)

    def test_registration_checks_the_training_budget(self):
        from experiments.exp64_nine_patients import checkpoints
        training, unused_result, unused_rows = patient_record()
        training['steps'] = 2000
        for job in training['jobs']:
            job['checkpoint'] = f"/p/{job['arm']}/checkpoint.pt"
        self.assertEqual(set(checkpoints(training, 'deepfluoro', 'subject03', False, steps=2000)), {'native', 'fourier'})
        with self.assertRaisesRegex(ValueError, 'budget'):
            checkpoints(training, 'deepfluoro', 'subject03', False)
        training['steps'] = 32
        checkpoints(training, 'deepfluoro', 'subject03', True, steps=2000)  # smoke runs train 32 updates whatever the budget

    def test_other_initializers_load_only_when_named(self):
        """exp68 registers and loads one pose-only network; the default stays exp64's native and Fourier pair."""
        from experiments.exp64_nine_patients import checkpoints, initializer_order, load_patient
        pose = {'pose': 'pose'}
        training, result, journal = patient_record()
        training['jobs'] = [dict(training['jobs'][0], arm='pose', checkpoint='/p/pose/checkpoint.pt')]
        rows = [dict(r, initializer='pose') for r in result['rows'] if r['initializer'] == 'native']
        result.update(rows=rows, checkpoints=dict(pose='a' * 64))
        self.assertEqual(list(checkpoints(training, 'deepfluoro', 'subject03', False, initializers=pose)), ['pose'])
        with self.assertRaisesRegex(ValueError, 'arm'):
            checkpoints(training, 'deepfluoro', 'subject03', False)
        self.assertEqual(initializer_order('deepfluoro', 'subject03', '000', pose), ['pose'])
        with tempfile.TemporaryDirectory() as tmp:
            folder = write_patient(Path(tmp), training, result, rows)
            unused_key, loaded, times, unused_setup, unused_meta = load_patient(folder, initializers=pose)
            self.assertEqual((len(loaded), times), (10, dict(pose=500.0)))
            with self.assertRaises(ValueError):
                load_patient(folder)

    def test_aggregation_checks_the_training_budget(self):
        from experiments.exp64_nine_patients import load_patient
        training, result, journal = patient_record()
        training['steps'], result['training_steps'] = 2000, 2000
        with tempfile.TemporaryDirectory() as tmp:
            folder = write_patient(Path(tmp), training, result, journal)
            self.assertEqual(load_patient(folder, steps=2000)[0], ('deepfluoro', 'subject03'))
            with self.assertRaisesRegex(ValueError, '500-update'):
                load_patient(folder)
        training, result, journal = patient_record()
        training['steps'], result['training_steps'] = 2000, 500
        with tempfile.TemporaryDirectory() as tmp, self.assertRaisesRegex(ValueError, 'registration'):
            load_patient(write_patient(Path(tmp), training, result, journal), steps=2000)


if __name__ == '__main__':
    unittest.main()
