"""benchmarks/fixed-starts: scoring, wrong inputs and the committed files, on a made-up data set."""
import contextlib
import hashlib
import importlib.util
import io
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

try:
    import torch
except ModuleNotFoundError:
    torch = None

FOLDER = Path(__file__).resolve().parents[1] / 'benchmarks/fixed-starts'
spec = importlib.util.spec_from_file_location('fixed_starts', FOLDER / 'fixed_starts.py')
fs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fs)

LANDMARKS = np.random.default_rng(3).uniform(-60, 60, (7, 3))
SIZE, CROP = 12, 10


def pose(angle=0.0, shift=(0.0, 0.0, 0.0)):
    c, s = math.cos(angle), math.sin(angle)
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = [[c, -s, 0], [s, c, 0], [0, 0, 1]], shift
    return T


REFERENCE = {'pelvis1/a': pose(.2, (5, 800, 3)), 'pelvis1/b': pose(.9, (400, 700, 3)), 'femur1/a': pose(-.3, (0, 900, 0)), 'femur1/b': pose(.6, (300, 800, 9))}
START = pose(.05, (4, 2, -3)) @ REFERENCE['pelvis1/a']
SHIFT = [.1, -.2, .3, 10., -20., 30.]
NAMES = ['near/deepfluoro_pelvis1_a-b/native', 'near/femur_femur1_a-b/native', 'far/deepfluoro_pelvis1_a-b/30-1']


def error(T, reference):
    M = T @ np.linalg.inv(reference)
    return float(np.linalg.norm(LANDMARKS @ M[:3, :3].T + M[:3, 3] - LANDMARKS, axis=1).mean())


class Rules(unittest.TestCase):
    """What needs no data set."""

    def test_the_error_is_the_mean_landmark_distance(self):
        R = REFERENCE['pelvis1/a']
        self.assertAlmostEqual(fs.mtre(pose(shift=(0, 3, 0)) @ R, R, LANDMARKS), 3.0, places=9)
        self.assertAlmostEqual(fs.mtre(START, R, LANDMARKS), error(START, R), places=9)

    def test_a_shift_turns_about_z_then_y_then_x_of_the_ct(self):
        def turn(axis, a):
            i, j = [(1, 2), (2, 0), (0, 1)][axis]
            M = np.eye(3)
            M[i, i] = M[j, j] = math.cos(a)
            M[j, i], M[i, j] = math.sin(a), -math.sin(a)
            return M
        R = turn(2, .1) @ turn(1, -.2) @ turn(0, .3)
        want = np.eye(4)
        want[:3, :3], want[:3, 3] = R, R @ [10, -20, 30]
        np.testing.assert_allclose(fs.shifted(SHIFT, np.eye(4)), want, atol=1e-12)

    def test_counts_leave_failures_in_the_total(self):
        names = [f'near/deepfluoro_s_{i}-z/native' for i in 'abcd']
        found = fs.counts(dict(zip(names, (1.0, 2.0, 4.9, math.inf))))
        self.assertEqual((found['n'], found['below_2mm'], found['below_5mm'], found['median_mm']), (4, 1, 3, 2.0))
        self.assertIsNone(fs.counts({names[0]: math.inf})['median_mm'])


@unittest.skipIf(torch is None, 'the data set stores PyTorch files')
@unittest.skipUnless(importlib.util.find_spec('diffdrr'), 'needs DiffDRR')
class DocumentedGeometry(unittest.TestCase):
    """Where a CT point appears in the image, as README.md and the docstring of fvr.registration say, against the detector that DiffDRR builds."""

    def test_a_ct_point_lies_on_the_documented_pixel(self):
        import torch
        import torchio
        from diffdrr.data import read
        from diffdrr.drr import DRR
        from diffdrr.pose import RigidTransform
        volume = torch.full((1, 8, 8, 8), -1000.)
        volume[0, 2:6, 2:6, 2:6] = torch.linspace(0, 1000, 64).reshape(4, 4, 4)
        subject = read(torchio.ScalarImage(tensor=volume, affine=np.diag([4., 4., 4., 1.])), orientation='AP')
        size, sdd, delx, x0, y0 = 12, 1000., 2., 3., -5.  # a principal point far from the centre, so that a wrong sign shows
        P = pose(.4, (30, 900, -20))
        source, target = DRR(subject, sdd=sdd, height=size, delx=delx, x0=x0, y0=y0).detector(RigidTransform(torch.tensor(P, dtype=torch.float32)[None]), None)
        source, target = source[0, 0].numpy(), target[0].numpy().reshape(size, size, 3)
        np.testing.assert_allclose(source, P[:3, 3], atol=1e-3)
        q = .6 * (target - source) @ P[:3, :3]  # points between the source and each pixel, seen from the camera
        rows, columns = np.meshgrid(np.arange(size), np.arange(size), indexing='ij')
        np.testing.assert_allclose((size - 1) / 2 + (sdd * q[..., 0] / q[..., 1] + x0) / delx, columns, atol=1e-2)
        np.testing.assert_allclose((size - 1) / 2 + (sdd * q[..., 2] / q[..., 1] + y0) / delx, rows, atol=1e-2)
        for text in (FOLDER / 'README.md', FOLDER.parents[1] / 'src/fvr/registration.py'):
            text = ' '.join(text.read_text(encoding='utf-8').split())
            self.assertRegex(text, r'\(\w+-1\)/2 \+ x0/delx`+ and row `+\(\w+-1\)/2 \+ y0/delx')


class MadeUpData(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.data = self.root / 'data'
        for name, T in REFERENCE.items():
            subject, view = name.split('/')
            here = self.data / ('femur' if 'femur' in subject else 'deepfluoro') / subject
            (here / 'xrays').mkdir(parents=True, exist_ok=True)
            torch.save(torch.tensor(LANDMARKS, dtype=torch.float64)[None], here / 'fiducials.pt')
            (here / 'volume.nii.gz').write_bytes(b'ct of ' + subject.encode())
            (here / f'xrays/{view}.dcm').write_bytes(b'x-ray ' + name.encode())
            torch.save(dict(pose=torch.tensor(T)[None], intrinsics=dict(sdd=1000., delx=.5, dely=.5, x0=-.25, y0=.25, height=CROP, width=CROP)), here / f'xrays/{view}.pt')
        files = {p.relative_to(self.data).as_posix(): [p.stat().st_size, hashlib.sha256(p.read_bytes()).hexdigest()] for p in self.data.rglob('*') if p.is_file()}
        R = REFERENCE['pelvis1/a']
        self.starts = dict(version=1, dataset=dict(repo='x/y', revision='0', files=files), stored_as_line_integrals=['femur/femur1'], marked_xrays=['femur/femur1/b'], starts={
            NAMES[0]: dict(pose=START.tolist(), error_mm=error(START, R)),
            NAMES[1]: dict(pose=(pose(shift=(9, 0, 0)) @ REFERENCE['femur1/a']).tolist(), error_mm=9.0),
            NAMES[2]: dict(shift=SHIFT, error_mm=error(fs.shifted(SHIFT, R), R))})
        self.poses = {NAMES[0]: (pose(shift=(1, 0, 0)) @ R).tolist(), NAMES[1]: (pose(shift=(3, 0, 0)) @ REFERENCE['femur1/a']).tolist(), NAMES[2]: R.tolist()}

    def results(self, name='mine.json', **changes):
        path = self.root / name
        path.write_text(json.dumps(dict(dict(method='Mine', xrays=2, poses=self.poses), **changes)), encoding='utf-8')
        return path

    def score(self, **changes):
        return fs.score(self.data, fs.read_results(self.results(**changes), self.starts), self.starts)

    def run_main(self, *words):
        starts = self.root / 'starts.json'
        starts.write_text(json.dumps(self.starts), encoding='utf-8')
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            fs.main([str(w) for w in words] + ['--list', str(starts)])
        return out.getvalue()

    def test_a_result_is_scored_from_its_poses(self):
        found = self.score()
        self.assertAlmostEqual(found['errors_mm'][NAMES[0]], 1.0, places=6)
        self.assertAlmostEqual(found['errors_mm'][NAMES[1]], 3.0, places=6)
        near = found['parts']['near']
        self.assertEqual([near[k]['below_2mm'] for k in ('all', 'pelvis', 'femur')], [1, 1, 0])
        self.assertEqual((near['all']['below_5mm'], near['all']['n']), (2, 2))
        self.assertEqual((near['without marked X-rays']['n'], near['without marked X-rays']['below_2mm']), (1, 1))

    def test_missing_null_and_infinite_poses_are_failures(self):
        for lost in ('missing', None, [[float('nan')] * 4] * 4):
            poses = {k: v for k, v in self.poses.items() if k != NAMES[0]}
            if lost != 'missing':
                poses[NAMES[0]] = lost
            near = self.score(poses=poses)['parts']['near']['all']
            self.assertEqual((near['n'], near['below_5mm'], near['missing']), (2, 1, int(lost == 'missing')), lost)

    def test_a_part_that_was_not_run_is_left_out(self):
        found = self.score(poses={k: self.poses[k] for k in NAMES[:2]})
        self.assertEqual(set(found['parts']), {'near'})

    def test_a_transposed_pose_stops_the_script(self):
        with self.assertRaisesRegex(fs.Problem, 'near/deepfluoro_pelvis1_a-b/native.*rigid'):
            self.score(poses=dict(self.poses, **{NAMES[0]: np.array(self.poses[NAMES[0]]).T.tolist()}))

    def test_other_wrong_result_files_stop_the_script(self):
        mirrored = np.diag([1., 1., -1., 1.]).tolist()
        for changes, message in ((dict(poses=dict(self.poses, typo=np.eye(4).tolist())), "no start is called 'typo'"), (dict(poses=dict(self.poses, **{NAMES[0]: mirrored})), 'rigid'),
                                 (dict(poses=dict(self.poses, **{NAMES[0]: [[1, 2], [3, 4]]})), '4x4'), (dict(poses=dict(self.poses, **{NAMES[0]: 'x'})), '4x4'),
                                 (dict(poses={}), 'no poses'), (dict(poses=[]), 'poses'), (dict(xrays=3), 'xrays'), (dict(xrays=True), 'xrays'), (dict(method=''), 'method'),
                                 (dict(method='Mine | 2 | 180/180'), 'method'), (dict(method='Mine\nOther: best'), 'method'), (dict(method='x' * 81), 'method')):
            with self.assertRaisesRegex(fs.Problem, message):
                self.score(**changes)
        broken = self.root / 'broken.json'
        broken.write_text('{', encoding='utf-8')
        with self.assertRaisesRegex(fs.Problem, 'broken.json'):
            fs.read_results(broken, self.starts)

    def test_a_slightly_scaled_pose_is_not_rigid(self):
        # 0.02 % of 800 mm would move the landmarks by 0.16 mm; the rounding of single precision passes
        scaled = np.array(self.poses[NAMES[0]])
        scaled[:3, :3] *= 1.0002
        with self.assertRaisesRegex(fs.Problem, 'rigid'):
            self.score(poses=dict(self.poses, **{NAMES[0]: scaled.tolist()}))
        self.score(poses=dict(self.poses, **{NAMES[0]: np.array(self.poses[NAMES[0]], np.float32).tolist()}))

    def test_a_start_given_twice_stops_the_script(self):
        text = self.results().read_text(encoding='utf-8')
        (self.root / 'twice.json').write_text(text.replace('"poses": {', '"poses": {"%s": null, ' % NAMES[0]), encoding='utf-8')
        with self.assertRaisesRegex(fs.Problem, 'twice'):
            fs.read_results(self.root / 'twice.json', self.starts)

    def test_only_a_file_of_normal_size_is_read(self):
        with self.assertRaisesRegex(fs.Problem, 'not a file'):
            fs.read_results(self.root, self.starts)
        with mock.patch.object(fs, 'LARGEST_RESULT', 100), self.assertRaisesRegex(fs.Problem, 'larger'):
            self.score()
        nested = self.root / 'nested.json'
        nested.write_text('[' * 200000, encoding='utf-8')
        with self.assertRaisesRegex(fs.Problem, 'nested.json'):
            fs.read_results(nested, self.starts)

    def test_a_changed_or_missing_file_stops_the_script(self):
        file = self.data / 'deepfluoro/pelvis1/fiducials.pt'
        good = file.read_bytes()
        file.write_bytes(good[:-1] + bytes([good[-1] ^ 1]))
        with self.assertRaisesRegex(fs.Problem, 'deepfluoro/pelvis1/fiducials.pt'):
            self.score()
        file.unlink()
        with self.assertRaisesRegex(fs.Problem, 'deepfluoro/pelvis1/fiducials.pt'):
            self.score()

    def test_prepare_gives_a_method_what_it_needs_and_not_the_answer(self):
        text = self.run_main('prepare', '--data', self.data, '--out', self.root / 'cases.json')
        self.assertIn('3 starts', text)
        cases = {c['start']: c for c in json.loads((self.root / 'cases.json').read_text(encoding='utf-8'))['cases']}
        self.assertEqual(list(cases), NAMES)
        c = cases[NAMES[0]]
        np.testing.assert_allclose(c['start_pose'], START, atol=1e-9)
        np.testing.assert_allclose(cases[NAMES[2]]['start_pose'], fs.shifted(SHIFT, REFERENCE['pelvis1/a']), atol=1e-9)
        np.testing.assert_allclose(c['second_from_first'], np.linalg.inv(REFERENCE['pelvis1/a']) @ REFERENCE['pelvis1/b'], atol=1e-9)
        self.assertEqual([x['stored_as'] for x in c['xrays']], ['intensity'] * 2)
        self.assertEqual([x['stored_as'] for x in cases[NAMES[1]]['xrays']], ['line integrals'] * 2)
        self.assertEqual((c['ct'], c['xrays'][1]['dicom'], c['xrays'][0]['sdd']), ('deepfluoro/pelvis1/volume.nii.gz', 'deepfluoro/pelvis1/xrays/b.dcm', 1000.0))
        self.assertEqual([c['marked'], cases[NAMES[1]]['marked']], [False, True])
        numbers = json.dumps(cases)
        for T in REFERENCE.values():
            self.assertNotIn(json.dumps(T.tolist())[1:-1], numbers)

    def test_prepare_stops_when_a_start_error_differs(self):
        self.starts['starts'][NAMES[2]]['error_mm'] += .01
        with self.assertRaisesRegex(fs.Problem, 'far/deepfluoro_pelvis1_a-b/30-1'):
            self.run_main('prepare', '--data', self.data, '--out', self.root / 'cases.json')
        self.assertFalse((self.root / 'cases.json').exists())

    def test_prepare_checks_the_cts_and_the_images_too(self):
        for name in ('deepfluoro/pelvis1/volume.nii.gz', 'femur/femur1/xrays/b.dcm'):
            good = (self.data / name).read_bytes()
            (self.data / name).write_bytes(good[::-1])
            with self.assertRaisesRegex(fs.Problem, name):
                self.run_main('prepare', '--data', self.data, '--out', self.root / 'cases.json')
            (self.data / name).write_bytes(good)

    def test_the_table_lists_every_method_and_the_missing_starts(self):
        a = self.results()
        b = self.results('other.json', method='Other', xrays=1, poses={NAMES[0]: None})
        text = self.run_main('score', '--data', self.data, a, b, '--out', self.root / 'scores.json')
        self.assertIn('| Mine | 2 | 1/1 | 0/1 | **1/2** | 2/2 | 2.00 |', text)
        self.assertIn('| Other | 1 | 0/1 | 0/1 | **0/2** | 0/2 | - |', text)
        self.assertIn('Other: 1 of 2 starts of near are missing and count as failures', text)
        self.assertIn('Not run on far: Other', text)
        self.assertNotIn('Not run on near', text)
        saved = json.loads((self.root / 'scores.json').read_text(encoding='utf-8'))
        self.assertEqual([s['method'] for s in saved], ['Mine', 'Other'])
        self.assertIsNone(saved[1]['errors_mm'][NAMES[0]])

    def test_a_star_works_in_shells_that_do_not_expand_it(self):
        self.results('r-1.json')
        self.results('r-2.json', method='Other')
        text = self.run_main('score', '--data', self.data, self.root / 'r-*.json')
        self.assertLess(text.index('| Mine |'), text.index('| Other |'))
        with self.assertRaisesRegex(fs.Problem, 'none-'):
            self.run_main('score', '--data', self.data, self.root / 'none-*.json')

    def test_the_example_saves_each_start_and_goes_on_after_a_stop(self):
        with mock.patch.object(sys, 'path', [str(FOLDER), *sys.path]):
            import example_diff_fvr as example
        self.addCleanup(sys.modules.pop, 'example_diff_fvr')
        self.addCleanup(sys.modules.pop, 'fixed_starts')
        self.run_main('prepare', '--data', self.data, '--out', self.root / 'cases.json')
        out, seen = self.root / 'result.json', []

        def register(case, data, stop_after):
            if len(seen) == stop_after:
                raise KeyboardInterrupt
            seen.append(case['start'])
            if case['start'] == NAMES[1]:
                raise ValueError('does not look at the CT')
            return self.poses[case['start']]

        def run(stop_after=9):
            words = ['example', '--data', str(self.data), '--cases', str(self.root / 'cases.json'), '--out', str(out)]
            with mock.patch.object(sys, 'argv', words), mock.patch.object(example, 'register', lambda c, d: register(c, d, stop_after)), \
                    mock.patch.object(example.importlib.metadata, 'version', lambda p: '1'), contextlib.redirect_stdout(io.StringIO()):
                example.main()
        with self.assertRaises(KeyboardInterrupt):
            run(stop_after=1)
        self.assertEqual(len(json.loads(out.read_text(encoding='utf-8'))['poses']), 1)
        run()
        self.assertEqual(sorted(seen), sorted(NAMES))  # none twice
        saved = json.loads(out.read_text(encoding='utf-8'))
        self.assertEqual(set(saved['seconds']), set(NAMES))  # also those of the first run
        found = fs.read_results(out, self.starts)
        self.assertIsNone(found['poses'][NAMES[1]])
        self.assertEqual(fs.score(self.data, found, self.starts)['parts']['near']['all']['below_2mm'], 1)

    def test_the_example_does_not_count_a_full_gpu_as_a_failure(self):
        import torch
        with mock.patch.object(sys, 'path', [str(FOLDER), *sys.path]):
            import example_diff_fvr as example
        self.addCleanup(sys.modules.pop, 'example_diff_fvr')
        self.addCleanup(sys.modules.pop, 'fixed_starts')
        self.run_main('prepare', '--data', self.data, '--out', self.root / 'cases.json')
        words = ['example', '--data', str(self.data), '--cases', str(self.root / 'cases.json'), '--out', str(self.root / 'result.json')]
        with mock.patch.object(sys, 'argv', words), mock.patch.object(example, 'register', side_effect=torch.cuda.OutOfMemoryError), \
                mock.patch.object(example.importlib.metadata, 'version', lambda p: '1'), self.assertRaises(torch.cuda.OutOfMemoryError):
            example.main()
        self.assertFalse((self.root / 'result.json').exists())

    def test_the_starting_poses_can_be_scored_as_a_check(self):
        text = self.run_main('score', '--data', self.data, '--starts')
        self.assertIn('Starting poses', text)
        self.assertIn(f'{NAMES[1]}: 9.000 mm', text)

    def test_an_image_is_cropped_mirrored_and_grows_with_attenuation(self):
        raw = np.arange(SIZE * SIZE, dtype=np.uint16).reshape(SIZE, SIZE)
        x = dict(size=CROP, stored_as='intensity')
        got = fs.attenuation(raw, x)
        self.assertEqual((got.shape, got.dtype), ((CROP, CROP), np.float32))
        np.testing.assert_array_equal(got, -raw[1:11, 1:11][:, ::-1].astype(np.float32))
        np.testing.assert_array_equal(fs.attenuation(raw, dict(x, stored_as='line integrals')), raw[1:11, 1:11][:, ::-1])
        with self.assertRaises(fs.Problem):
            fs.attenuation(raw[:, :-1], x)


class CommittedFiles(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.starts = fs.read_starts()
        cls.scores = {s['method']: s for s in json.loads((FOLDER / 'scores.json').read_text(encoding='utf-8'))}

    def test_the_parts_have_the_planned_size(self):
        names = [fs.parse(n) for n in self.starts['starts']]
        for part, pairs, starts, marked in (('near', 90, 180, 7), ('far', 9, 108, 1), ('practice', 2, 24, 0)):
            here = [n for n in names if n.part == part]
            self.assertEqual((len({n.pair for n in here}), len(here)), (pairs, starts))
            self.assertEqual(len({n.pair for n in here if fs.is_marked(n, self.starts)}), marked)
        self.assertEqual({n.subject for n in names if n.part == 'practice'}, {'subject01'})
        self.assertNotIn('subject01', {n.subject for n in names if n.part != 'practice'})
        self.assertEqual(len(self.starts['marked_xrays']), 23)

    def test_checksums_cover_every_file_that_is_needed(self):
        self.assertEqual(set(self.starts['dataset']['files']), {f for n in self.starts['starts'] for f in fs.needed(fs.parse(n))})

    def test_no_data_set_content_is_published(self):
        allowed = {'README.md', 'fixed_starts.py', 'example_diff_fvr.py', 'starts.json', 'scores.json', *(f'results/{p.name}' for p in (FOLDER / 'results').glob('*.json'))}
        found = {p.relative_to(FOLDER).as_posix() for p in FOLDER.rglob('*') if p.is_file() and '__pycache__' not in p.parts}
        self.assertEqual(found, allowed)
        self.assertEqual(set(self.starts), {'version', 'about', 'dataset', 'stored_as_line_integrals', 'marked_xrays', 'starts'})
        self.assertEqual(set(self.starts['dataset']), {'repo', 'revision', 'licenses', 'files'})
        for name, start in self.starts['starts'].items():
            self.assertEqual(set(start), {'pose' if name.startswith('near/') else 'shift', 'error_mm'}, name)
            self.assertGreater(start['error_mm'], 1.5, name)  # none is a reference pose
        for path in (FOLDER / 'results').glob('*.json'):
            result = json.loads(path.read_text(encoding='utf-8'))
            self.assertLessEqual(set(result), {'method', 'xrays', 'source', 'gpu', 'software', 'median_seconds', 'seconds', 'poses'}, path.name)
            self.assertTrue(fs.read_results(path, self.starts))

    def test_the_committed_scores_match_the_plan(self):
        want = {"XVR's own refinement (paper)": (105, 158, None, None), 'Spatial search (paper)': (96, 104, None, None), 'Spatial search, wider cloud (paper)': (69, 77, None, None),
                'Spatial search, box fitted to each level': (None, None, 17, 25), 'Fourier-first search (paper)': (166, 180, 87, 88)}
        for method, numbers in want.items():
            parts = self.scores[method]['parts']
            got = tuple(parts[p]['all'][k] if p in parts else None for p in ('near', 'far') for k in ('below_2mm', 'below_5mm'))
            self.assertEqual(got, numbers, method)
        near = self.scores['Fourier-first search (paper)']['parts']['near']
        self.assertEqual([(near[g]['below_2mm'], near[g]['n']) for g in ('without Femur04', 'without marked X-rays')], [(162, 162), (152, 166)])

    def test_the_readme_shows_the_committed_scores(self):
        text = (FOLDER / 'README.md').read_text(encoding='utf-8')
        for s in self.scores.values():
            cells = [f"{a['below_2mm']} ({a['below_5mm']})" if (a := s['parts'].get(p, {}).get('all')) else 'not run' for p in ('near', 'far', 'practice')]
            line = f"| {s['method']} | {s['xrays']} | {' | '.join(cells)} |"
            self.assertTrue(line in text, line)
        self.assertEqual(sum(s['method'] in text for s in self.scores.values()), len(list((FOLDER / 'results').glob('*.json'))))


if __name__ == '__main__':
    unittest.main()
