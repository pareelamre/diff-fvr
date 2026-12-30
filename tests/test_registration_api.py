"""The packaged registration equals the experiment code it was copied from, and runs end to end on a phantom.

covers: R1, R2, R3
"""
import itertools
import importlib.util
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import warnings

import numpy as np
import torch

from src.fvr import registration

try:
    from diffdrr.data import read
    from diffdrr.drr import DRR
    from diffdrr.pose import convert
except ImportError:  # pragma: no cover
    read = DRR = convert = None

try:
    import experiments.exp32_reviewer_rebuttal_gpu as exp32
    import experiments.exp33_softspot_fixes_gpu as exp33
    from experiments import exp54_success_levers as exp54, exp74_short_search as exp74
    from experiments import refinement_policies, spectral_search, success_search
    from src.fvr import _pose_search
except ImportError:  # pragma: no cover - CPU torch and DiffDRR are optional
    exp32 = None

HAS_NANODRR = importlib.util.find_spec('nanodrr') is not None
ROOT = Path(__file__).resolve().parents[1]


def _blobs(size=32):
    """Two-view toy renderer: theta=(omega, t) moves a few Gaussian points; theta -> ((B,1,h,w), (B,1,h,w))."""
    pts = (torch.rand(10, 3, generator=torch.Generator().manual_seed(3)) - 0.5) * 60.0
    ys, xs = torch.meshgrid(torch.arange(size) + 0.5, torch.arange(size) + 0.5, indexing='ij')

    def render(theta):
        T = exp32._se3_exp(theta)
        moved = torch.einsum('bij,pj->bpi', T[:, :3, :3], pts) + T[:, None, :3, 3]
        out = []
        for a, b in ((0, 1), (2, 1)):
            u = moved[..., a] * 0.3 + size / 2
            v = moved[..., b] * 0.3 + size / 2
            d2 = (xs[None, None] - u[..., None, None]) ** 2 + (ys[None, None] - v[..., None, None]) ** 2
            out.append(torch.exp(-d2 / 3.0).sum(1, keepdim=True))
        return tuple(out)
    return render


@unittest.skipIf(exp32 is None, 'needs torch and diffdrr')
class Parity(unittest.TestCase):
    def test_se3_loss_and_nano_pose(self):
        theta = torch.randn(4, 6, generator=torch.Generator().manual_seed(1)) * 0.1
        self.assertTrue(torch.equal(_pose_search.se3_exp(theta), exp32._se3_exp(theta)))
        images = torch.rand(4, 3, 1, 40, 40, generator=torch.Generator().manual_seed(2))
        self.assertTrue(torch.equal(_pose_search.biplanar_edge_loss(*images), exp32._biplanar_edge_loss(*images)))
        mats, iso = exp32._se3_exp(theta), torch.tensor([1., 2., 3.])
        self.assertTrue(torch.equal(_pose_search.pose_to_nano_rt(mats, iso), exp32._diff_pose_to_nano_rt(mats, iso)))

    def test_spectral_pool(self):
        render = _blobs()
        with torch.no_grad():
            targets = render(torch.tensor([[0.05, -0.04, 0.03, 3., -2., 1.]]))

        def score(views):
            return exp32._biplanar_edge_loss(views[0], views[1], *targets)

        def args():
            return (render, targets, score, spectral_search.rotation_grid(5.0, 5.0), (0.0, 4.0))
        kw = dict(peaks=2, keep=6, chunk=8, delta_mm=5.0, rot_tol=math.radians(4), trans_tol_mm=4.0, translation_iters=1)
        self.assertTrue(torch.equal(_pose_search.rotation_grid(5.0, 5.0), spectral_search.rotation_grid(5.0, 5.0)))
        ours, theirs = _pose_search.spectral_pool(*args(), **kw), spectral_search.spectral_pool(*args(), **kw)
        self.assertTrue(torch.equal(ours.theta, theirs.theta))
        self.assertTrue(torch.equal(ours.score, theirs.score))
        self.assertEqual(ours.renders, theirs.renders)

    def test_screen_and_polish(self):
        render = _blobs(48)
        with torch.no_grad():
            refA, refB = render(torch.tensor([[0.03, -0.02, 0.02, 2., -1., 1.]]))

        def pair(dT):
            moved = torch.cat([torch.stack([dT[:, 2, 1], dT[:, 0, 2], dT[:, 1, 0]], 1), dT[:, :3, 3]], 1)
            return render(moved)
        seeds = torch.randn(5, 6, generator=torch.Generator().manual_seed(4)) * torch.tensor([.03] * 3 + [2.] * 3)

        def screen(module, optimize):
            return module.screen_chunked(lambda c, k: optimize(pair, c, refA, refB, 3, top_k=k, lr_rot=.015, lr_trans=1.5),
                                         seeds, top_k=4, chunk=2)
        ours = screen(_pose_search, _pose_search.optimize_topk)
        theirs = screen(success_search, exp33._optimize_multistart_topk)
        self.assertTrue(torch.equal(ours[0], theirs[0]))
        self.assertTrue(torch.equal(ours[1], theirs[1]))
        schedule = [(4, 2), (2, 2)]
        a = _pose_search.budgeted_polish(pair, ours[0], refA, refB, schedule, lr_rot=.008, lr_trans=.8)
        b = refinement_policies.budgeted_polish(pair, theirs[0], refA, refB, schedule, lr_rot=.008, lr_trans=.8)
        self.assertTrue(torch.equal(a[0], b.theta))
        self.assertTrue(torch.equal(a[1], b.losses))

    def test_settings_are_exp54_and_exp74(self):
        full = exp54.protocol(False)
        for name, P in (('full', full), ('short', exp74.sized(full, 'slim', ['near']))):
            s = registration._settings(name)
            p = P['parameters']
            self.assertEqual(s['height'], P['height'])
            self.assertEqual(s['candidates'], P['candidates'])
            self.assertEqual(s['screen_pool'], P['screen_pool'])
            self.assertEqual(s['screen_chunk'], P['screen_chunk'])
            self.assertEqual(s['screen_steps'], P['steps']['screen'])
            self.assertEqual(s['nano_samples'], P['nano_samples'])
            self.assertEqual(s['canonical_poses'], P['canonical_poses'])
            self.assertEqual(s['schedule'], P['polish']['schedule'])
            self.assertEqual(s['schedule'][0][0], P['polish']['survivors'])
            self.assertEqual(s['sds'], P['sds'])
            self.assertEqual(list(s['screen_grid']), p['screen_grid'])
            for key in ('block_res', 'padding', 'lr_rotation', 'lr_translation', 'polish_lr_rotation',
                        'polish_lr_translation', 'calibration_min_ncc'):
                self.assertEqual(s[key], p[key], key)

    def test_resized_image_is_the_experiment_loader(self):
        import pydicom
        from pydicom.dataset import FileDataset, FileMetaDataset
        from pydicom.uid import ExplicitVRLittleEndian, generate_uid
        raw = np.random.default_rng(5).integers(0, 4000, (130, 130)).astype(np.int16)
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / 'xrays').mkdir()
            meta = FileMetaDataset()
            meta.TransferSyntaxUID, meta.MediaStorageSOPInstanceUID = ExplicitVRLittleEndian, generate_uid()
            meta.MediaStorageSOPClassUID = '1.2.840.10008.5.1.4.1.1.12.1'
            ds = FileDataset(None, {}, file_meta=meta, preamble=b'\0' * 128)
            ds.PhotometricInterpretation, ds.SamplesPerPixel, ds.PixelRepresentation = 'MONOCHROME2', 1, 1
            ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.Rows, ds.Columns = 16, 16, 15, 130, 130
            ds.PixelData = raw.tobytes()
            pydicom.dcmwrite(str(Path(tmp) / 'xrays' / 'v.dcm'), ds, enforce_file_format=True)
            intr = dict(sdd=1020.0, delx=1.5, dely=1.5, x0=2.0, y0=-1.0, height=128, width=128)
            torch.save(dict(intrinsics=intr, pose=torch.eye(4)[None]), Path(tmp) / 'xrays' / 'v.pt')
            subject = _phantom_subject(tmp)[0]
            _, xray, _, scaled = exp32._load_deepfluoro_view(subject, tmp, 'v', H=64, device=torch.device('cpu'))
        native = torch.from_numpy(-raw[1:129, 1:129].astype('float32')).flip(-1)
        image, delx = registration._resize(native, 1.5, 64)
        self.assertEqual(delx, scaled['delx'])
        torch.testing.assert_close(image, xray, rtol=0, atol=1e-3)


def _phantom_subject(folder):
    """A 48^3, 3 mm CT phantom: air, a soft-tissue ellipsoid and three differently shaped bone bodies."""
    import torchio as tio
    n = 48
    z, y, x = torch.meshgrid(*[torch.linspace(-1, 1, n)] * 3, indexing='ij')
    hu = torch.full((n, n, n), -1000.0)
    body = (x / .85) ** 2 + (y / .75) ** 2 + (z / .85) ** 2
    hu[body < 1] = -790.0  # the lowest "soft tissue" value, so that DiffDRR's and NanoDRR's HU transfers nearly agree
    hu[body < .8] = 40.0
    hu[((x - .3) / .18) ** 2 + ((y + .1) / .25) ** 2 + ((z - .2) / .4) ** 2 < 1] = 900.0
    hu[((x + .35) / .3) ** 2 + ((y - .2) / .15) ** 2 + ((z + .3) / .2) ** 2 < 1] = 1400.0
    hu[((x + .1) / .1) ** 2 + ((y + .35) / .1) ** 2 + ((z - .45) / .15) ** 2 < 1] = 1200.0
    affine = np.diag([3.0, 3.0, 3.0, 1.0])
    affine[:3, 3] = -0.5 * (n - 1) * 3.0
    path = str(Path(folder) / 'phantom.nii.gz')
    tio.ScalarImage(tensor=hu[None], affine=affine).save(path)
    return read(path, orientation='AP'), path


def _pose(values):
    v = torch.tensor([values], dtype=torch.float32)
    return convert(v[:, :3], v[:, 3:], parameterization='euler_angles', convention='ZYX').matrix


def _views(subject, size=64, delx=3.6):
    drr = DRR(subject, sdd=1020.0, height=size, delx=delx)
    views = []
    for values in ([0., 0., 0., 0., 850., 0.], [1.4, 0., 0., 0., 850., 0.]):
        pose = _pose(values)
        with torch.no_grad():
            image = drr(convert_matrix(pose))
        views.append(registration.CameraView(image=image[0, 0], sdd=1020.0, delx=delx, pose=pose[0]))
    return views


def convert_matrix(matrix):
    from diffdrr.pose import RigidTransform
    return RigidTransform(matrix)


@unittest.skipIf(exp32 is None, 'needs torch and diffdrr')
class Validation(unittest.TestCase):
    def setUp(self):
        self.image = torch.rand(32, 32)
        self.good = dict(image=self.image, sdd=1000.0, delx=1.0, pose=torch.eye(4))

    def _rejects(self, message, **change):
        with self.assertRaisesRegex(ValueError, message):
            registration.CameraView(**dict(self.good, **change))

    def test_views(self):
        registration.CameraView(**self.good)
        sheared = torch.eye(4)
        sheared[0, 1] = 0.2
        self._rejects('rigid', pose=sheared)
        self._rejects('rigid', pose=torch.diag(torch.tensor([-1., 1., 1., 1.])))
        self._rejects('4x4', pose=torch.eye(3))
        self._rejects('square', image=torch.rand(32, 30))
        self._rejects('finite', image=torch.full((32, 32), float('nan')))
        self._rejects('constant', image=torch.zeros(32, 32))
        self._rejects('delx', delx=0.0)
        self._rejects('sdd', sdd=-1.0)
        self._rejects('x0', x0=float('inf'))

    def test_a_view_keeps_its_own_copies(self):
        pose = torch.eye(4)
        view = registration.CameraView(**dict(self.good, pose=pose))
        first = float(view.image[0, 0])
        pose[0, 3], self.image[0, 0] = 99.0, 7.0
        self.assertEqual((float(view.pose[0, 3]), float(view.image[0, 0])), (0.0, first))

    def test_poses_may_be_diffdrr_transforms(self):
        view = registration.CameraView(**dict(self.good, pose=convert_matrix(torch.eye(4)[None])))
        self.assertEqual(view.pose.shape, (4, 4))

    def test_starting_poses_that_do_not_look_at_the_ct(self):
        good, radius = _pose([0.2, 0., 0., 10., 850., 0.])[0], 120.0
        registration._check_aim(good, 1020.0, radius, 'view A')
        metres = good.clone()
        metres[:3, 3] /= 1000
        aside = good.clone()
        aside[:3, 3] += 300 * good[:3, 0]
        for wrong in (torch.linalg.inv(good), metres, aside):
            with self.assertRaisesRegex(ValueError, 'view A does not look at the CT'):
                registration._check_aim(wrong, 1020.0, radius, 'view A')

    def test_two_nearly_equal_views_give_a_warning(self):
        first = _pose([0., 0., 0., 0., 850., 0.])[0]
        with self.assertWarnsRegex(UserWarning, 'almost the same direction'):
            registration._check_angle(first, _pose([0.03, 0., 0., 0., 850., 0.])[0])
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            registration._check_angle(first, _pose([0.18, 0., 0., 0., 850., 0.])[0])  # 10 degrees, as in DeepFluoro

    def test_images_that_lose_their_content_when_resized(self):
        image = torch.zeros(256, 256)
        image[:, 0] = 1.0
        with self.assertRaisesRegex(ValueError, 'constant at 32 pixels'):
            registration._resize(image, 1.0, 32)

    def test_call_arguments(self):
        view = registration.CameraView(**self.good)
        with self.assertRaisesRegex(ValueError, 'search'):
            registration.register_two_views('nothing.nii.gz', view, view, torch.eye(4), search='quick')
        with self.assertRaisesRegex(ValueError, 'height'):
            registration.register_two_views('nothing.nii.gz', view, view, torch.eye(4), height=16)
        with self.assertRaisesRegex(ValueError, 'rigid'):
            registration.register_two_views('nothing.nii.gz', view, view, torch.zeros(4, 4))
        with self.assertRaisesRegex(ValueError, 'CameraView'):
            registration.register_two_views('nothing.nii.gz', view, self.image, torch.eye(4))
        if not torch.cuda.is_available():
            with self.assertRaisesRegex(ValueError, 'CUDA'):
                registration.register_two_views('nothing.nii.gz', view, view, torch.eye(4), device='cuda')


class OptionalPackages(unittest.TestCase):
    def test_import_without_them_and_name_the_missing_one(self):
        code = (
            "import sys\n"
            "class Hide:\n"
            "    def find_spec(self, name, path=None, target=None):\n"
            "        if name.split('.')[0] in ('torch', 'diffdrr', 'nanodrr', 'xvr', 'triton'):\n"
            "            raise ModuleNotFoundError('hidden ' + name, name=name)\n"
            "sys.meta_path.insert(0, Hide())\n"
            "import src.fvr\n"
            "from src.fvr import register_two_views, CameraView, use_fourier_images\n"
            "for call in (lambda: register_two_views('a', None, None, None), lambda: use_fourier_images(None, 'a')):\n"
            "    try:\n"
            "        call()\n"
            "    except ImportError as error:\n"
            "        print(error)\n")
        done = subprocess.run([sys.executable, '-c', code], cwd=ROOT, capture_output=True, text=True, timeout=300)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual(done.stdout.count('needs the package "torch"'), 2, done.stdout)
        self.assertIn('pip install "diff-fvr[registration] @ git+https://github.com/pareelamre/diff-fvr"', done.stdout)


@unittest.skipIf(exp32 is None or not HAS_NANODRR, 'needs torch, diffdrr and nanodrr')
class EndToEnd(unittest.TestCase):
    TOLERANCE_MM = 2.0  # fixed before the first run

    def test_calibration_is_the_experiment_calibration_without_its_offset(self):
        with tempfile.TemporaryDirectory() as tmp:
            subject, path = _phantom_subject(tmp)
            drr = DRR(subject, sdd=1020.0, height=32, delx=7.2)
            poses = [convert_matrix(_pose(v)) for v in registration._settings('full')['canonical_poses']]
            intr = dict(sdd=1020.0, delx=7.2, x0=0.0, y0=0.0, H=32)
            device = torch.device('cpu')
            theirs = exp33._calibrate_nanodrr_pair(path, drr, poses[0], intr, drr, poses[1], intr, device, min_ncc=0.9)
            from nanodrr.data import Subject
            ct = Subject.from_filepath(path).to(dtype=torch.float32)
            ours = _pose_search.calibrate_nanodrr_pair(ct, drr, poses[0], intr, drr, poses[1], intr, min_ncc=0.9)
        self.assertTrue(torch.equal(ours[2], ct.isocenter))
        self.assertLessEqual(ours[3], theirs[5] + 1e-6)
        self.assertGreater(ours[3], theirs[5] - .01)
        for mine, original in zip(ours[:2], theirs[2:4]):
            self.assertTrue(torch.equal(mine.k_inv, original.k_inv))
        with self.assertRaisesRegex(RuntimeError, 'calibration'):
            _pose_search.calibrate_nanodrr_pair(ct, drr, poses[0], intr, drr, poses[1], intr, min_ncc=1.01)

    def test_both_renderers_place_the_ct_at_the_same_point(self):
        # The experiments chose among half-voxel offsets by image similarity and could so move the CT by half a voxel.
        # With one density in both renderers, similarity has its maximum at no offset, for even and odd sizes.
        import torchio as tio
        from nanodrr.data import Subject
        poses = [convert_matrix(_pose(v)) for v in registration._settings('full')['canonical_poses']]
        for shape in ((50, 26, 44), (49, 25, 43)):
            i, j, k = torch.meshgrid(*[torch.linspace(-1, 1, n) for n in shape], indexing='ij')
            hu = torch.full(shape, -1000.0)
            hu[(i / .9) ** 2 + (j / .85) ** 2 < 1] = 40.0
            hu[((i - .4) / .25) ** 2 + ((j + .2) / .3) ** 2 + ((k - .2) / .5) ** 2 < 1] = 800.0
            hu[((i + .5) / .2) ** 2 + ((j - .3) / .2) ** 2 + ((k + .3) / .3) ** 2 < 1] = 1200.0
            subject = read(tio.ScalarImage(tensor=hu[None], affine=np.diag([4.0, 4.0, 4.0, 1.0])), orientation='AP')
            ct = Subject.from_images(tio.ScalarImage(tensor=subject.density.data, affine=subject.volume.affine), convert_to_mu=False)
            drr, intr = DRR(subject, sdd=1020.0, height=48, delx=5.0), dict(sdd=1020.0, delx=5.0, x0=0.0, y0=0.0, H=48)
            scores, centre = {}, ct.isocenter.clone()
            for offset in itertools.product((-2.0, 0.0, 2.0), repeat=3):
                ct.isocenter = centre + torch.tensor(offset)
                scores[offset] = _pose_search.calibrate_nanodrr_pair(ct, drr, poses[0], intr, drr, poses[1], intr, min_ncc=0.5)[3]
            self.assertEqual(max(scores, key=scores.get), (0.0, 0.0, 0.0))

    def test_a_loaded_subject_gives_the_same_volume_about_the_origin(self):
        with tempfile.TemporaryDirectory() as tmp:
            subject, path = _phantom_subject(tmp)
            _, from_path = registration._load_ct(path)
            _, from_subject = registration._load_ct(subject)
            oblique = subject.density.affine.copy()
            oblique[0, 1] = 0.5
            subject.density.affine = oblique
            with self.assertRaisesRegex(ValueError, 'axis-aligned'):
                registration._load_ct(subject)
            subject = read(path, orientation='AP')
            self.assertGreater(registration._check_ct(subject), 60)
            import torchio as tio
            away = tio.ScalarImage(tensor=subject.volume.data, affine=np.diag([3.0, 3.0, 3.0, 1.0]))
            with self.assertRaisesRegex(ValueError, 'centre'):
                registration._check_ct(read(away, orientation='AP', center_volume=False))
            with self.assertRaisesRegex(ValueError, 'density'):
                registration._check_ct(read(path, orientation='AP', bone_attenuation_multiplier=2.0))
            flat = tio.ScalarImage(tensor=subject.volume.data, affine=np.diag([3.0, 3.0, 2.0, 1.0]))
            with self.assertRaisesRegex(ValueError, 'isotropic'):
                registration._check_ct(read(flat, orientation='AP'))
            shifted = tio.ScalarImage(tensor=subject.volume.data + 1024, affine=subject.volume.affine)
            with self.assertWarnsRegex(UserWarning, 'Hounsfield'):
                registration._check_ct(read(shifted, orientation='AP'))
        self.assertTrue(torch.equal(from_subject.image, from_path.image))
        torch.testing.assert_close(from_subject.isocenter, torch.zeros(3))
        shift = from_path.voxel_to_world - from_subject.voxel_to_world
        torch.testing.assert_close(shift[:3, 3], from_path.isocenter)

    def test_recovers_a_known_pose(self):
        with tempfile.TemporaryDirectory() as tmp:
            subject, path = _phantom_subject(tmp)
            view_a, view_b = _views(subject)
            truth = view_a.pose[None]
            offset = _pose_search.se3_exp(torch.tensor([[0.05, -0.04, 0.045, 4.0, -3.0, 3.0]]))
            initial = offset @ truth
            with torch.no_grad(), warnings.catch_warnings():  # a caller's no_grad must not stop the optimisation
                warnings.simplefilter('error', UserWarning)
                result = registration.register_two_views(path, view_a, view_b, initial[0], search='short', height=48,
                                                         device='cpu')
        corners = torch.cartesian_prod(*[torch.tensor([-20., 20.])] * 3)

        def error(pose):
            T = pose @ torch.linalg.inv(truth[0])
            return float((corners @ T[:3, :3].T + T[:3, 3] - corners).norm(dim=1).mean())
        start, final = error(initial[0]), error(result.pose)
        print(f'\nphantom mean target error: start {start:.2f} mm, final {final:.3f} mm; seconds {result.seconds}')
        self.assertGreater(start, 4.0)
        self.assertLess(final, self.TOLERANCE_MM)
        relative = torch.linalg.inv(view_a.pose) @ view_b.pose
        torch.testing.assert_close(result.pose_b, result.pose @ relative, atol=1e-3, rtol=0)
        self.assertEqual(result.candidates['screened'], 8)
        self.assertEqual(result.candidates['refined'], 2)
        self.assertEqual(set(result.seconds), {'setup', 'spectral_search', 'screen', 'refinement'})


if __name__ == '__main__':
    unittest.main()
