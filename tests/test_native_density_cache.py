import types
import unittest
import torch
from diffdrr.data import transform_hu_to_density
from experiments.native_density_cache import NativeDensityCache, density_patch, byte_equal


class DensityCacheTests(unittest.TestCase):
    def test_exact_native_transfer_across_boundaries_and_fractional_contrasts(self):
        gen=torch.Generator().manual_seed(71)
        volume=(torch.rand(11,12,13,generator=gen)*3500-1000).float()
        volume.flatten()[:8]=torch.tensor([-1000.,-800.,-799.5,-100.25,0.,350.,350.5,2200.125])
        cache=NativeDensityCache(volume)
        before=volume.clone()
        for contrast in [1.,2.5,5.,7.125,10.,*torch.rand(40,generator=gen).mul(9).add(1).tolist()]:
            self.assertTrue(byte_equal(cache(volume,contrast),transform_hu_to_density(volume,contrast)),contrast)
        self.assertTrue(torch.equal(before,volume))

    def test_no_bone_and_no_air_supported_without_normalization_drift(self):
        for volume in (torch.linspace(-799.75,349.5,64).reshape(4,4,4),torch.linspace(-100.,2000.,64).reshape(4,4,4),torch.linspace(100.,2000.,64).reshape(4,4,4).to(torch.int16)):
            cache=NativeDensityCache(volume)
            self.assertTrue(torch.equal(cache(volume,3.713),transform_hu_to_density(volume,3.713)))

    def test_wrong_or_mutated_tensor_rejected(self):
        x=torch.linspace(-900.,1000.,64).reshape(4,4,4);cache=NativeDensityCache(x)
        with self.assertRaises(ValueError):cache(x.clone(),2.)
        with self.assertRaises(ValueError):cache(x.transpose(0,1),2.)
        x.add_(1.)
        with self.assertRaises(ValueError):cache(x,2.)

    def test_invalid_inputs_fail_closed(self):
        for x in (torch.ones(2,2,2),torch.full((2,2,2),900.),torch.full((2,2,2),float('nan'))):
            with self.assertRaises(ValueError):NativeDensityCache(x)
        x=torch.linspace(-900.,1000.,64).reshape(4,4,4);cache=NativeDensityCache(x)
        for c in (0.,float('nan'),float('inf')):
            with self.assertRaises(ValueError):cache(x,c)

    def test_patch_restores_native_function_on_success_and_exception(self):
        native=lambda x,c:x
        module=types.SimpleNamespace(transform_hu_to_density=native)
        replacement=lambda x,c:x*c
        with density_patch(module,replacement):self.assertIs(module.transform_hu_to_density,replacement)
        self.assertIs(module.transform_hu_to_density,native)

        with self.assertRaises(RuntimeError):
            with density_patch(module,replacement):raise RuntimeError('retained failure')
        self.assertIs(module.transform_hu_to_density,native)

    def test_bitwise_check_distinguishes_signed_zero(self):
        self.assertFalse(byte_equal(torch.tensor([0.]),torch.tensor([-0.])))


if __name__=='__main__':unittest.main()
