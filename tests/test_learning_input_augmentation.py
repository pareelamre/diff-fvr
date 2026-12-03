import unittest
import torch

from experiments.learning_input_augmentation import FourierInputAugmentation,require_disjoint


class FourierInputTests(unittest.TestCase):
    def test_native_target_unchanged_and_fourier_inputs_detached(self):
        native=torch.arange(16.).reshape(4,1,2,2)
        target=native.clone()
        fourier=(native+100).requires_grad_()
        matrices=torch.eye(4).repeat(4,1,1);matrices[:,0,3]=torch.arange(4.)
        calls=[]
        def render(matrix):
            calls.append(matrix[:,0,3].long().tolist());return fourier[matrix[:,0,3].long()]
        augment=FourierInputAugmentation(lambda x:x,render,enabled=True)
        augment.record(matrices)
        before=torch.random.get_rng_state().clone()
        mixed=augment(native)
        self.assertTrue(torch.equal(before,torch.random.get_rng_state()))
        self.assertTrue(torch.equal(native,target))
        self.assertTrue(torch.equal(mixed[::2],fourier.detach()[::2]))
        self.assertTrue(torch.equal(mixed[1::2],native[1::2]))
        self.assertFalse(mixed.requires_grad)
        augment.record(matrices)
        second=augment(native)
        self.assertTrue(torch.equal(second[1::2],fourier.detach()[1::2]))
        self.assertEqual(augment.selected,4)
        self.assertEqual(calls,[[0,2],[1,3]])

    def test_control_does_not_render_fourier_or_require_a_pose(self):
        calls=[]
        augmentation=FourierInputAugmentation(lambda x:x+1,lambda m:calls.append(m),enabled=False)
        self.assertTrue(torch.equal(augmentation(torch.zeros(2,1,2,2)),torch.ones(2,1,2,2)))
        self.assertFalse(calls)

    def test_native_invisible_samples_remain_excluded_without_changing_keep(self):
        image=torch.arange(16.).reshape(4,1,2,2);rendered=image.clone();rendered[0]=0
        keep=torch.tensor([False,True,True,True]);saved=keep.clone()
        augment=FourierInputAugmentation(lambda x:x,lambda matrix:rendered[::2],enabled=True)
        augment.record(torch.eye(4).repeat(4,1,1),keep)
        result=augment(image)
        self.assertTrue(torch.equal(keep,saved));self.assertEqual(float(result[0].sum()),0.)

    def test_overlap_and_unconsumed_pose_record_are_rejected(self):
        poses=torch.eye(4).repeat(2,1,1)
        with self.assertRaises(ValueError):require_disjoint(poses,poses)
        other=poses.clone();other[:,0,3]=10;require_disjoint(poses,other)
        augmentation=FourierInputAugmentation(lambda x:x,lambda m:None,enabled=True)
        augmentation.record(poses)
        with self.assertRaises(ValueError):augmentation.record(other)

    def test_invalid_images_and_missing_pose_fail_instead_of_silent_fallback(self):
        x=torch.arange(16.).reshape(4,1,2,2)
        for invalid in (torch.ones_like(x[::2]),torch.full_like(x[::2],float('nan')),x[:1]):
            augment=FourierInputAugmentation(lambda t:t,lambda m:invalid,enabled=True)
            with self.assertRaises(ValueError):augment(x)
            augment.record(torch.eye(4).repeat(4,1,1))
            with self.assertRaises(ValueError):augment(x)


if __name__=='__main__':unittest.main()
