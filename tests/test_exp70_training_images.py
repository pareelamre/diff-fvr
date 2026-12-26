"""Behavior locks for exp70 (docs/plans/2026-12-25-exp70-training-image-renderers.md). No CT, image or checkpoint is read."""
from argparse import Namespace
import copy
from importlib.util import find_spec
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock
import zipfile

import torch

from tests.test_exp64_nine_patients import receipts, summary
from tests.test_xvr_learning import _make_synthetic_hu_subject

BASELINE = Path(__file__).resolve().parents[1] / 'outputs/refinement-budget-20261205/nine-patients-2000-pose-only/colab/exp68-results.zip'
PATIENTS3 = (('femur', 'subject04', 9, 0), ('femur', 'subject02', 11, 3), ('deepfluoro', 'subject04', 10, 8))


class Renderers(unittest.TestCase):  # R1: the same rays, volume and contrast as XVR's renderer
    @classmethod
    def setUpClass(cls):
        from diffdrr.drr import DRR
        from diffdrr.pose import convert
        cls.subject, cls.hu = _make_synthetic_hu_subject(shape=(44, 48, 52))  # unequal sides show a swapped axis
        cls.drr = DRR(cls.subject, sdd=1020.0, height=32, delx=6.0, x0=9.0, y0=-14.0)
        angles = torch.tensor([[3.1, 0.14, -0.09], [2.4, -0.2, 0.3]])
        cls.pose = convert(angles, torch.tensor([[5.0, 720.0, -6.0], [-12.0, 690.0, 15.0]]), parameterization='euler_angles', convention='ZXY')

    def native(self, contrast):
        from diffdrr.data import transform_hu_to_density
        from src.fvr.xvr_learning import render_xvr_spatial
        density = transform_hu_to_density(self.hu, contrast)
        return density, render_xvr_spatial(self.drr, density, None, self.pose)[0]

    @unittest.skipUnless(find_spec('nanodrr'), 'NanoDRR is not installed')
    def test_nanodrr_reproduces_xvrs_images(self):
        from experiments.training_inputs import NanoInputs, agreement
        renderer = NanoInputs(self.drr, .1, backend='torch')
        for contrast in (1.0, 6.5):
            density, native = self.native(contrast)
            image, mask, keep = renderer(density, self.pose.matrix, contrast)
            self.assertEqual((image.shape, mask.dtype, keep.tolist()), (native.shape, torch.bool, [True, True]))
            self.assertLess(float((image - native).abs().max() / native.max()), .02)
            self.assertGreater(min(agreement(native, image)['ncc']), .9995)

    def test_fourier_images_are_nonnegative_and_follow_contrast(self):
        from experiments.training_inputs import FourierInputs, agreement
        renderer = FourierInputs(self.subject, self.drr, .1, device='cpu', use_triton=False, blocks=2, block_res=32)
        images = []
        for contrast in (1.0, 6.5):
            _, native = self.native(contrast)
            image, mask, keep = renderer(None, self.pose.matrix, contrast)
            self.assertGreaterEqual(float(image.min()), 0.)
            self.assertEqual(keep.tolist(), [True, True])
            self.assertGreater(min(agreement(native, image)['ncc']), .97)
            images.append(image)
        self.assertGreater(float((images[0] - images[1]).abs().max()), .01 * float(images[0].max()))

    def test_blank_images_are_not_kept(self):
        from experiments.training_inputs import covered
        image = torch.zeros(3, 1, 10, 10)
        image[0, 0, :5] = 100.
        image[1] = .2  # ringing next to a real image
        image[2, 0, 0, :9] = 100.  # 9% covered
        self.assertEqual(covered(image, .01, .1)[1].tolist(), [True, False, False])
        self.assertEqual(covered(image, 0., .1)[1].tolist(), [True, True, False])

    def test_streaming_build_matches_the_host_build(self):
        from src.fvr.xvr_learning import ContrastDecomposedPoUFVR
        kw = dict(grid_blocks=(3, 2, 3), block_res=16, pad_mult=2, use_triton=False)
        host = ContrastDecomposedPoUFVR.from_diffdrr_subject(self.subject, **kw)
        built = ContrastDecomposedPoUFVR.from_diffdrr_subject(self.subject, build_device='cpu', **kw)
        self.assertEqual((built.B, built.ds_block, built.stats), (host.B, host.ds_block, host.stats))
        torch.testing.assert_close(built.centers, host.centers, rtol=0, atol=0)
        for name in ('F_blk_ri_0', 'F_blk_ri_1'):
            a, b = getattr(built, name), getattr(host, name)
            torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-5 * float(b.abs().max()))


    def test_wrong_geometry_is_not_a_result(self):  # an image unlike XVR's stops the run instead of counting as a bad network
        from experiments.training_inputs import MIN_NCC, check_agreement
        self.assertEqual(MIN_NCC, {'pose-fourier': .9, 'pose-nanodrr': .98})
        for arm, least in MIN_NCC.items():
            check_agreement(arm, dict(ncc=[least, least, 0.]), [True, True, False])
            for ncc in ([least - .01] * 3, [float('nan')] * 3):
                with self.assertRaisesRegex(ValueError, 'agree'):
                    check_agreement(arm, dict(ncc=ncc), [True, True, False])
            with self.assertRaisesRegex(ValueError, 'agree'):
                check_agreement(arm, None, [True])


class Adapter(unittest.TestCase):  # R2: only the training image changes, and nothing is differentiated
    def test_training_image_comes_from_the_new_renderer_only(self):
        from experiments.fourier_training_speed import SpeedRenderAdapter
        w2g, pose = Namespace(matrix=torch.eye(4)[None]), Namespace(matrix=torch.eye(4)[None])
        wanted = (torch.ones(1, 1, 2, 2), torch.ones(1, 1, 2, 2) > 0, torch.tensor([True]))
        native = mock.Mock(side_effect=AssertionError('native renderer used'))
        adapter = SpeedRenderAdapter(native, None, lambda: 2.5, predicts=False, inputs=lambda density, matrices: wanted)
        with torch.no_grad():
            self.assertIs(adapter(torch.zeros(2, 2, 2), None, w2g, pose), wanted)
            with self.assertRaisesRegex(ValueError, 'segmentation'):
                adapter(torch.zeros(2, 2, 2), torch.zeros(2, 2, 2), w2g, pose)
        self.assertEqual(adapter.counts, dict(target=1, prediction=0))
        self.assertEqual(adapter.target_contrast, 2.5)
        with self.assertRaisesRegex(ValueError, 'Pose-only'):
            adapter(torch.zeros(2, 2, 2), None, w2g, pose)

    def test_arms(self):
        from experiments.fourier_training_speed import ARMS, INPUT_ARMS, POSE_ARM, POSE_ARMS, render_counts
        self.assertEqual(POSE_ARMS, (POSE_ARM, 'pose-fourier', 'pose-nanodrr'))
        self.assertFalse(set(ARMS) & set(POSE_ARMS))
        for arm in INPUT_ARMS:
            self.assertEqual(render_counts(arm, 7), dict(target=7, prediction=0))


def input_summary(arm, steps=2000, **changes):
    from experiments.training_inputs import EXPECTED
    value = summary('pose', steps, subject='subject04')
    value.update(arm=arm, input_renderer=copy.deepcopy(EXPECTED[arm]), validation_visible=[True] * 32, input_agreement=dict(ncc=[.99] * 32), **changes)
    for row in value['rows']:
        n = int(arm == 'pose-fourier')
        row['backend'] = dict(triton_slice=n, triton_warp=n, torch_slice=0, torch_warp=0)
    return value


class Validation(unittest.TestCase):  # R2
    def check(self, value, arm):
        from experiments.exp64_nine_patients import validate_training
        job = dict(dataset='femur', subject='subject04', arm=arm, steps=2000)
        validate_training(value, value['rows'], *receipts(), job, pid=7)

    def test_input_arms_validate(self):
        for arm in ('pose-fourier', 'pose-nanodrr'):
            self.check(input_summary(arm), arm)

    def test_input_arms_fail_closed(self):
        def renderer(value):
            value['input_renderer'] = dict(value['input_renderer'], block_res=32, n_samples=10)

        def fallback(value):
            value['rows'][5]['backend'] = dict(triton_slice=0, triton_warp=0, torch_slice=1, torch_warp=1)

        def backward(value):
            value['rows'][5]['backward'] = dict(triton_slice_backward=1, triton_warp_backward=1)

        def prediction(value):
            value['counts']['prediction'] = 1

        def geometry(value):
            value['input_agreement'] = dict(ncc=[.5] * 32)
        for arm in ('pose-fourier', 'pose-nanodrr'):
            for change in (renderer, fallback, backward, prediction, geometry):
                value = input_summary(arm)
                change(value)
                with self.subTest(arm=arm, change=change.__name__), self.assertRaises(ValueError):
                    self.check(value, arm)

    def test_an_input_renderer_under_the_plain_pose_arm_is_refused(self):
        value = input_summary('pose-nanodrr')
        value['arm'] = 'pose'
        with self.assertRaisesRegex(ValueError, 'renderer'):
            self.check(value, 'pose')


class Pairing(unittest.TestCase):  # R3
    def test_only_the_training_images_may_differ(self):
        from experiments.exp68_pose_only_control import load_reference
        from experiments.exp70_training_images import pairing_error
        good = load_reference()['2000']['femur/subject04']
        other = dict(good, input_sha256='0' * 64)
        self.assertIsNone(pairing_error('femur', 'subject04', 2000, 'pose', good))
        self.assertIsNone(pairing_error('femur', 'subject04', 2000, 'pose-fourier', other))
        self.assertIn('training images', pairing_error('femur', 'subject04', 2000, 'pose-fourier', good))
        self.assertIn('input_sha256', pairing_error('femur', 'subject04', 2000, 'pose', other))
        self.assertIn('pose_contrast_sha256', pairing_error('femur', 'subject04', 2000, 'pose-nanodrr', dict(other, pose_contrast_sha256='0' * 64)))

    def test_smoke_run_includes_the_timing_control(self):
        from experiments.exp70_training_images import INITIALIZERS, PATIENTS, SMOKE, order
        self.assertEqual(PATIENTS, tuple(p[:2] for p in PATIENTS3))
        self.assertEqual(SMOKE, (('femur', 'subject02'),))
        self.assertEqual(set(order(32, 0)), {'pose', *INITIALIZERS.values()})
        self.assertEqual([order(2000, i)[0] for i in range(3)], ['pose-fourier', 'pose-nanodrr', 'pose-fourier'])


def results(success, start=(1., 1., 1.), step=None, setup=20.):
    """rows and networks for given successes and start-error ratios per patient: (femur04, femur02, deepfluoro04)."""
    step = step or dict(fourier=.10, nanodrr=.12)
    rows, networks = [], {}
    for i, (d, s, n, base) in enumerate(PATIENTS3):
        networks[(d, s)] = {k: dict(step_s=v, inputs_setup_s=0. if k == 'pose' else setup, held_out_mm=10., setup_s=20., training_s=300., kept=[1.] * 5) for k, v in dict(step, pose=.43).items()}
        for name, wins in dict(success, pose=(0, 3, 8)).items():
            for v in range(n):
                for arm in ('xvr-pyramid', 'fourier-pyramid'):
                    rows.append(dict(dataset=d, subject=s, view=f'{v:02d}', initializer=name, method=arm, final_mtre_mm=1. if v < wins[i] else 30.,
                                     init_mtre_mm=40. * (1. if name == 'pose' else start[i])))
    return rows, networks


class Decision(unittest.TestCase):  # R4: the plan's rules
    def read(self, *args, control=.43, **kw):
        from experiments.exp70_training_images import analyse
        return analyse(*results(*args, **kw), control)

    def test_fourier_worth_scaling(self):
        out = self.read(dict(fourier=(0, 3, 8), nanodrr=(0, 3, 8)))
        self.assertEqual((out['case'], out['arms']['fourier']['usable'], out['arms']['fourier']['faster']), (1, True, True))
        self.assertEqual((out['arms']['fourier']['success'], out['baseline']['success'], out['views']), (11, 11, 30))

    def test_nanodrr_just_as_fast_is_not_a_fourier_result(self):
        self.assertEqual(self.read(dict(fourier=(0, 3, 8), nanodrr=(0, 3, 8)), step=dict(fourier=.10, nanodrr=.105))['case'], 2)
        self.assertEqual(self.read(dict(fourier=(0, 0, 4), nanodrr=(0, 3, 8)))['case'], 2)

    def test_fourier_alone_usable(self):
        self.assertEqual(self.read(dict(fourier=(0, 3, 8), nanodrr=(0, 0, 4)), step=dict(fourier=.10, nanodrr=.05))['case'], 1)

    def test_neither(self):
        self.assertEqual(self.read(dict(fourier=(0, 0, 4), nanodrr=(0, 0, 4)))['case'], 3)
        self.assertEqual(self.read(dict(fourier=(0, 3, 8), nanodrr=(0, 3, 8)), step=dict(fourier=.3, nanodrr=.3))['case'], 3)
        self.assertEqual(self.read(dict(fourier=(0, 3, 8), nanodrr=(0, 3, 8)), start=(1., 1.3, 1.))['case'], 3)
        self.assertEqual(self.read(dict(fourier=(0, 3, 8), nanodrr=(0, 3, 8)), start=(1., 1., 1.3))['case'], 3)

    def test_boundaries(self):
        self.assertTrue(self.read(dict(fourier=(0, 1, 7), nanodrr=(0, 1, 6)))['arms']['fourier']['usable'])  # 8 of 30
        self.assertFalse(self.read(dict(fourier=(0, 1, 7), nanodrr=(0, 1, 6)))['arms']['nanodrr']['usable'])  # 7 of 30
        self.assertTrue(self.read(dict(fourier=(0, 3, 8), nanodrr=(0, 3, 8)), start=(3., 1.25, 1.25))['arms']['fourier']['usable'])  # femur subject04 is reported only

    def test_setup_time_counts(self):  # .10 s and 20 s of setup over 2000 updates are .11 s; 300 s make it .25 s
        out = self.read(dict(fourier=(0, 3, 8), nanodrr=(0, 3, 8)))
        self.assertAlmostEqual(out['arms']['fourier']['cost_s'], .11)
        slow = self.read(dict(fourier=(0, 3, 8), nanodrr=(0, 3, 8)), setup=300.)
        self.assertEqual((slow['arms']['fourier']['faster'], slow['case']), (False, 3))

    def test_kept_images_are_compared_update_by_update(self):
        from experiments.exp70_training_images import analyse, report
        rows, networks = results(dict(fourier=(0, 3, 8), nanodrr=(0, 3, 8)))
        networks['femur', 'subject02']['fourier']['kept'] = [1., 1., .5, 1., .9375]
        out = analyse(rows, networks, .43)
        self.assertEqual({n: a['per_patient']['femur/subject02']['kept_differs'] for n, a in out['arms'].items()}, dict(fourier=2, nanodrr=0))
        self.assertIn('2 of 5', report(out))

    def test_incomplete_rows_fail(self):
        from experiments.exp70_training_images import analyse
        rows, networks = results(dict(fourier=(0, 3, 8), nanodrr=(0, 3, 8)))
        with self.assertRaises(ValueError):
            analyse(rows[:-1], networks, .43)
        with self.assertRaises(ValueError):
            analyse(rows, {k: v for k, v in networks.items() if k[0] == 'femur'}, .43)


@unittest.skipUnless(BASELINE.exists(), 'the payload carries no result archives')
class Archive(unittest.TestCase):  # R3, R4: exp68's archive, and the whole analysis on results derived from it
    def test_archived_pose_only_networks(self):
        from experiments.exp70_training_images import load_baseline
        rows, networks = load_baseline()
        good = {(d, s): sum(r['final_mtre_mm'] < 2 for r in rows if (r['dataset'], r['subject'], r['method']) == (d, s, 'xvr-pyramid')) for d, s, _, _ in PATIENTS3}
        self.assertEqual(good, {(d, s): base for d, s, _, base in PATIENTS3})
        self.assertEqual(len(rows), 60)
        self.assertTrue(all(.4 < n['pose']['step_s'] < .5 for n in networks.values()))

    def results(self, path, change=lambda name, value: value):
        """exp68's three patients relabelled as the two new networks, with other images and the smoke run as control."""
        from experiments.training_inputs import EXPECTED
        source = zipfile.ZipFile(BASELINE)
        with zipfile.ZipFile(path, 'w', zipfile.ZIP_DEFLATED) as z:
            def put(name, value):
                z.writestr(name, json.dumps(change(name, value)))
            control = 'smoke/femur-subject02/training/32-femur-subject02-pose/summary.json'
            put(control, json.loads(source.read(control)))
            for d, s, _, _ in PATIENTS3:
                base = f'full/{d}-{s}'
                training, result = (json.loads(source.read(f'{base}/{n}')) for n in ('training/training.json', 'register/result.json'))
                job, summary = training['jobs'][0], json.loads(source.read(f'{base}/training/2000-{d}-{s}-pose/summary.json'))
                arms = {'fourier': 'pose-fourier', 'nanodrr': 'pose-nanodrr'}
                training['jobs'] = [dict(job, arm=a) for a in arms.values()]
                result['checkpoints'] = {i: job['checkpoint_sha256'] for i in arms}
                result['rows'] = [dict(r, initializer=i) for i in arms for r in result['rows']]
                put(f'{base}/training/training.json', training)
                put(f'{base}/register/result.json', result)
                z.writestr(f'{base}/register/trials.jsonl', ''.join(json.dumps(r) + '\n' for r in result['rows']))
                for a in arms.values():
                    put(f'{base}/training/2000-{d}-{s}-{a}/summary.json',
                        dict(summary, arm=a, input_sha256='0' * 64, input_renderer=EXPECTED[a], steady_step_s=.1 if 'fourier' in a else .15,
                             input_agreement=dict(ncc=[.99] * 32, gradient_ncc=[.9] * 32, mean_ratio=[1.] * 32)))
        return path

    def test_aggregate_end_to_end_and_its_guards(self):
        from experiments.exp70_training_images import aggregate
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            out = aggregate(self.results(tmp / 'a.zip'), tmp / 'out')
            self.assertEqual((out['case'], out['arms']['fourier']['success'], out['baseline']['success']), (1, 11, 11))
            self.assertTrue(.4 < out['control_step_s'] < .5)
            text = (tmp / 'out' / 'report.md').read_text(encoding='utf-8')
            self.assertIn('| femur/subject04 | fourier | 0/9 |', text)
            self.assertIn('case 1', text)

            def native_images(name, value):
                return dict(value, input_sha256=REFERENCE_IMAGES) if name.endswith('femur-subject04-pose-fourier/summary.json') else value

            def other_control(name, value):
                return dict(value, gpu_uuid='GPU-0') if name.startswith('smoke/') else value

            def other_poses(name, value):
                return dict(value, pose_contrast_sha256='0' * 64) if name.endswith('subject02-pose-nanodrr/summary.json') else value
            from experiments.exp68_pose_only_control import load_reference
            REFERENCE_IMAGES = load_reference()['2000']['femur/subject04']['input_sha256']
            for i, (change, message) in enumerate(((native_images, 'training images'), (other_control, 'timing control'), (other_poses, 'pose_contrast'))):
                with self.subTest(message), self.assertRaisesRegex(ValueError, message):
                    aggregate(self.results(tmp / f'b{i}.zip', change), tmp / f'out{i}')


if __name__ == '__main__':
    unittest.main()
