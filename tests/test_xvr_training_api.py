"""The XVR add-on renders the training images of experiments/training_inputs.py, on a stand-in trainer.

XVR itself is not installed here: the stand-in calls transform_hu_to_density and render_samples as XVR's
Trainer.step does at commit e5d135ca1aa3deb8eb4989dbbbd12d8277128b6c.

covers: R4
"""
import sys
import types
import unittest

import torch

try:
    import torchio as tio
    from diffdrr.data import read
    from diffdrr.drr import DRR
    from experiments.training_inputs import FourierInputs
    from src.fvr.xvr_training import use_fourier_images
except ImportError:  # pragma: no cover - CPU torch and DiffDRR are optional
    DRR = None

MODULE = 'fake_xvr_trainer'
SMALL = dict(blocks=2, block_res=32)


def _subject(seed=0):
    hu = torch.full((32, 32, 32), -1000.0)
    hu[6:26, 6:26, 6:26] = 40.0
    hu[10:16, 12:22, 9:14] = 900.0 + seed
    affine = torch.diag(torch.tensor([4.0, 4.0, 4.0, 1.0])).numpy()
    affine[:3, 3] = -62.0
    return read(tio.ScalarImage(tensor=hu[None], affine=affine), orientation='AP')


def _trainer(subject, pose_only=True, single=True):
    module = types.ModuleType(MODULE)
    module.transform_hu_to_density = lambda volume, contrast: ('native density', contrast)
    sys.modules[MODULE] = module

    class Trainer:
        def __init__(self):
            self.geodesic_only, self.single_subject, self.img_threshold = pose_only, single, 0.10
            self.drr = DRR(subject, sdd=1020.0, height=32, delx=7.0)
            self.drr.density = None  # XVR drops it and computes a density in every step
            self.hu = subject.volume.data.squeeze(0).float()
            self.contrast, self.pose = 3.5, None

        def load(self, subject, dtype, device):
            return self.hu, None, None, None

        def render_samples(self, tmp, seg, world2grid, pose):
            return 'native render'

        def step(self, itr, subject):
            tmp = module.transform_hu_to_density(self.hu, self.contrast)
            return self.render_samples(tmp, None, None, self.pose)

    Trainer.__module__ = MODULE
    return Trainer(), module


@unittest.skipIf(DRR is None, 'needs torch and diffdrr')
class FourierTrainingImages(unittest.TestCase):
    def tearDown(self):
        sys.modules.pop(MODULE, None)

    def test_same_images_as_the_experiment_and_the_module_is_left_as_found(self):
        from diffdrr.pose import convert
        subject = _subject()
        trainer, module = _trainer(subject)
        native = module.transform_hu_to_density
        use_fourier_images(trainer, subject, **SMALL)
        trainer.pose = convert(torch.tensor([[0.1, 0., 0.]] * 2), torch.tensor([[0., 850., 0.], [10., 840., 5.]]),
                               parameterization='euler_angles', convention='ZYX')
        image, mask, keep = trainer.step(0, None)
        expected = FourierInputs(subject, trainer.drr, 0.10, device='cpu', use_triton=False, **SMALL)(
            None, trainer.pose.matrix, 3.5)
        for got, want in zip((image, mask, keep), expected):
            self.assertTrue(torch.equal(got, want))
        self.assertIs(module.transform_hu_to_density, native)

    def test_refuses_what_it_cannot_do(self):
        subject = _subject()
        for kwargs, message in ((dict(pose_only=False), 'geodesic_only'), (dict(single=False), 'one CT')):
            trainer, _ = _trainer(subject, **kwargs)
            with self.assertRaisesRegex(ValueError, message):
                use_fourier_images(trainer, subject, **SMALL)
        trainer, _ = _trainer(subject)
        use_fourier_images(trainer, subject, **SMALL)
        with self.assertRaisesRegex(ValueError, 'already'):
            use_fourier_images(trainer, subject, **SMALL)
        trainer, _ = _trainer(subject)
        type(trainer).render_samples = lambda self, density, pose: None
        with self.assertRaisesRegex(ValueError, 'XVR version'):
            use_fourier_images(trainer, subject, **SMALL)

    def test_refuses_another_ct(self):
        trainer, _ = _trainer(_subject())
        with self.assertRaisesRegex(ValueError, 'not the CT'):
            use_fourier_images(trainer, _subject(seed=50), **SMALL)

    def test_render_outside_a_step_is_refused(self):
        subject = _subject()
        trainer, _ = _trainer(subject)
        use_fourier_images(trainer, subject, **SMALL)
        with self.assertRaisesRegex(RuntimeError, 'Trainer.step'):
            trainer.render_samples(None, None, None, None)


if __name__ == '__main__':
    unittest.main()
