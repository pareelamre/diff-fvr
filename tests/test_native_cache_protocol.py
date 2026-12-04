import copy
import unittest
from experiments.native_cache_protocol import pair_checks,estimate_job


class CacheProtocolTests(unittest.TestCase):
    def summary(self):
        return dict(dataset='deepfluoro',seed=20261203,steps=8,density_calls=8,counts={'target':8,'model':8,'prediction':8},
            initial_model_sha256='a',target_input_stream_sha256='b',final_rng_sha256='c',validation_image_sha256='d',validation_pose_sha256='e',identity={'snapshot':'f'},
            pose_contrast_stream_sha256='p',volume_sha256='v',
            acquired=[dict(view=i,mtre_mm=10.) for i in ('000','001','002','004')],acquired_median_mtre_mm=10.,history=[dict(validation={'median_mtre_mm':12.})],
            setup_s=1.,training_loop_s=8.,training_s=7.,max_validation_s=.5)

    def test_exact_two_percent_saving_boundary(self):
        a=self.summary();a.update(setup_s=0.,training_loop_s=100.)
        for elapsed,expected in ((98.01,False),(98.,True),(97.99,True),(100/1.02,False)):
            b=copy.deepcopy(a);b['training_loop_s']=elapsed
            self.assertEqual(pair_checks(a,b,8)['demonstrated'],expected)

    def test_cost_counts_fixed_startup_once_and_scales_recurring_work(self):
        result=estimate_job(self.summary(),dict(status='ok',returncode=0,worker_wall_s=10.))
        self.assertAlmostEqual(result,1.5*(2.+500.+1.))

    def test_changed_training_signal_or_incomplete_count_cannot_demonstrate_gain(self):
        a=self.summary();b=copy.deepcopy(a);b['training_loop_s']=5.
        self.assertTrue(pair_checks(a,b,8)['demonstrated'])
        b['pose_contrast_stream_sha256']='changed';self.assertFalse(pair_checks(a,b,8)['demonstrated'])
        b=copy.deepcopy(a);b['training_loop_s']=5.;b['counts']['target']=7
        self.assertFalse(pair_checks(a,b,8)['demonstrated'])

    def test_slower_training_or_material_error_increase_fails_success_rule(self):
        a=self.summary();b=copy.deepcopy(a);b['training_loop_s']=8.1
        self.assertFalse(pair_checks(a,b,8)['demonstrated'])
        b['training_loop_s']=5.;b['acquired'][0]['mtre_mm']=12.
        self.assertFalse(pair_checks(a,b,8)['demonstrated'])
        b=copy.deepcopy(a);b['training_loop_s']=5.;b['history'][-1]['validation']['median_mtre_mm']=13.
        self.assertFalse(pair_checks(a,b,8)['demonstrated'])


if __name__=='__main__':unittest.main()
