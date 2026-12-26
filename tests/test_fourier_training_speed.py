import copy
import unittest
import torch
from experiments.fourier_training_speed import ARMS,pilot_roster,main_roster,admit,paired_metrics,SpeedRenderAdapter,pair_valid,comparisons,state_digest,prepared_speed_commands


def pilot():
    rows=[]
    for job in pilot_roster():
        factor={'native':1.1,'cached':1.,'fourier2':.65,'fourier4':.8}[job['arm']]
        rows.append(dict(job,phase='pilot',status='complete',steps=32,setup_s=10.,training_loop_s=32*factor,whole_job_s=50*factor,steady_step_s=factor,initial_model_sha256='a',initial_optimizer_sha256='o',initial_scheduler_sha256='s',identity={'source':'fixed'},upstream_identity={'revision':'fixed'},diffdrr_source={'render.py':'fixed'},pose_contrast_sha256='b',input_sha256='c',validation_sha256='d',gpu_uuid='GPU-fixed',counts=dict(target=32,prediction=32,model=32),finite=True,kept_positive=True,parameters_changed=True))
    return rows


class SpeedTests(unittest.TestCase):
    def test_native_training_preparation_accepts_only_expected_checkpoint_flags(self):
        rows=[]
        for ds in ('deepfluoro','femur'):
            flags={'--dataset':ds,'--data-root':'/public','--upstream':'/xvr','--mask':'/mask','--output':'/unused','--steps':'8','--foundation':'/model','--warp':'/warp'}
            rows.append(dict(stage=ds,result=dict(command=['/python','-m','experiments.exp39_qualified_pipeline']+[v for pair in flags.items() for v in pair])))
        parsed=prepared_speed_commands(rows);self.assertEqual(parsed['femur'][1]['--foundation'],'/model')
        for tail in (['--unknown','bad'],['--foundation','duplicate']):
            bad=copy.deepcopy(rows);bad[0]['result']['command']+=tail
            with self.assertRaises(ValueError):prepared_speed_commands(bad)

    def test_exact_counterbalanced_roster(self):
        rows=pilot_roster();self.assertEqual(len(rows),16)
        for ds in ('deepfluoro','femur'):
            self.assertEqual([r['arm'] for r in rows if r['dataset']==ds and r['repeat']==0],list(ARMS))
            self.assertEqual([r['arm'] for r in rows if r['dataset']==ds and r['repeat']==1],list(reversed(ARMS)))
        self.assertEqual([r['arm'] for r in main_roster('fourier2')],['fourier2','cached','cached','fourier2'])
        with self.assertRaises(ValueError):main_roster('unknown')

    def test_admission_uses_complete_paired_work_and_actual_budget(self):
        rows=pilot();decision=admit(rows,remaining_s=7200)
        self.assertEqual(decision['selected'],'fourier2');self.assertTrue(decision['run_main'])
        self.assertFalse(admit(rows,remaining_s=100)['run_main'])
        for field in ('initial_model_sha256','pose_contrast_sha256','input_sha256','validation_sha256','gpu_uuid'):
            bad=copy.deepcopy(rows);bad[1][field]='wrong'
            self.assertFalse(admit(bad,remaining_s=7200)['run_main'])
        for field in ('finite','kept_positive','parameters_changed'):
            bad=copy.deepcopy(rows);bad[1][field]=False
            self.assertFalse(admit(bad,remaining_s=7200)['run_main'])
        for bad in (rows[:-1],rows+[rows[0]]):self.assertFalse(admit(bad,remaining_s=7200)['run_main'])

    def test_fast_rendering_cannot_override_slow_whole_step(self):
        rows=pilot()
        for r in rows:
            if r['arm'].startswith('fourier'):r['steady_step_s']=1.01
        self.assertIsNone(admit(rows,remaining_s=7200)['selected'])

    def test_pilot_rejects_changed_optimizer_runtime_and_installed_source(self):
        for field in ('initial_optimizer_sha256','initial_scheduler_sha256','identity','upstream_identity','diffdrr_source'):
            bad=pilot();bad[1][field]='wrong'
            with self.subTest(field=field):self.assertFalse(admit(bad,remaining_s=7200)['valid_pilot'])

    def test_invalid_work_is_incomplete_not_a_negative_speed_result(self):
        for field,value in (('status','failed'),('steps',31),('counts',{}),('steady_step_s',float('nan')),('whole_job_s',0.),('setup_s',float('inf'))):
            bad=pilot();bad[1][field]=value
            with self.subTest(field=field):
                result=admit(bad,remaining_s=7200);self.assertFalse(result['valid_pilot']);self.assertEqual(result['reason'],'incomplete_or_unpaired_pilot')
        for ds in ('deepfluoro','femur'):
            rows=pilot()
            for r in rows:
                if r['dataset']==ds and r['arm'].startswith('fourier'):r['steady_step_s']=1.01
            self.assertEqual(admit(rows,remaining_s=7200)['reason'],'no_fourier_step_speedup')

    def test_projected_worker_timeout_cannot_be_overridden_by_total_budget(self):
        rows=pilot()
        for r in rows:r.update(training_loop_s=128.,whole_job_s=200.)
        result=admit(rows,remaining_s=100000)
        self.assertEqual(result['reason'],'worker_timeout_projection');self.assertFalse(result['run_main'])

    def test_main_requires_same_initial_state_and_exact_source_inputs(self):
        a,b=pilot()[1:3];a=copy.deepcopy(a);b=copy.deepcopy(b)
        for r in (a,b):r.update(phase='main',steps=500,counts=dict(target=500,prediction=500,model=500))
        self.assertTrue(pair_valid(a,b))
        for field in ('initial_optimizer_sha256','initial_model_sha256','input_sha256','upstream_identity','diffdrr_source','gpu_uuid'):
            bad=copy.deepcopy(b);bad[field]='different'
            with self.subTest(field=field):self.assertFalse(pair_valid(a,bad))
        bad=copy.deepcopy(b);bad['training_loop_s']=float('nan')
        self.assertFalse(comparisons([a,bad])[0]['paired'])

    def test_state_digest_detects_optimizer_and_scheduler_mutations(self):
        value={'state':{0:{'step':torch.tensor(1.),'exp_avg':torch.ones(2)}},'groups':[{'lr':.001}]}
        restored=copy.deepcopy(value);self.assertEqual(state_digest(value),state_digest(restored))
        restored['state'][0]['step']+=1
        self.assertNotEqual(state_digest(value),state_digest(restored))
        restored=copy.deepcopy(value);restored['groups'][0]['lr']=.002
        self.assertNotEqual(state_digest(value),state_digest(restored))

    def test_prediction_only_adapter_and_missing_contrast_fail(self):
        calls=[]
        def native(*args):calls.append('native');return (torch.ones(1,1,2,2),torch.ones(1,1,2,2,dtype=torch.bool),torch.ones(1,dtype=torch.bool))
        matrix=torch.eye(4,requires_grad=True)
        replacement=lambda pose,c:pose.sum().expand(1,1,2,2)*c
        adapter=SpeedRenderAdapter(native,replacement,lambda:2.)
        class Pose:pass
        pose=Pose();pose.matrix=matrix
        with torch.no_grad():target=adapter(None,None,None,pose)
        pred=adapter(None,None,None,pose)
        self.assertEqual(calls,['native']);self.assertTrue(pred[0].requires_grad)
        self.assertEqual(adapter.counts,dict(target=1,prediction=1));self.assertTrue(torch.equal(target[0],torch.ones_like(target[0])))
        with self.assertRaises(ValueError):adapter(None,torch.ones(1),None,pose)

    def test_adapter_rejects_missing_nonfinite_stale_contrast_and_segmentation(self):
        class Pose:matrix=torch.eye(4,requires_grad=True)
        native=lambda *args:(torch.ones(1,1,2,2),torch.ones(1,1,2,2,dtype=torch.bool),torch.ones(1,dtype=torch.bool))
        for contrast,seg in ((None,None),(float('nan'),None),(2.,torch.ones(1))):
            adapter=SpeedRenderAdapter(native,lambda p,c:p.sum().expand(1,1,2,2)*c,lambda:contrast)
            with torch.no_grad():adapter(None,None,None,Pose())
            with self.assertRaises(ValueError):adapter(None,seg,None,Pose())
        contrast=[2.];adapter=SpeedRenderAdapter(native,lambda p,c:p.sum().expand(1,1,2,2)*c,lambda:contrast[0])
        with torch.no_grad():adapter(None,None,None,Pose())
        contrast[0]=3.
        with self.assertRaises(ValueError):adapter(None,None,None,Pose())

    def test_pose_only_adapter_renders_targets_and_refuses_a_prediction(self):
        """exp68: XVR's geodesic_only step renders the target of every update and never the predicted pose."""
        from experiments.fourier_training_speed import POSE_ARM,render_counts
        class Pose:matrix=torch.eye(4,requires_grad=True)
        native=lambda *args:(torch.ones(1,1,2,2),torch.ones(1,1,2,2,dtype=torch.bool),torch.ones(1,dtype=torch.bool))
        adapter=SpeedRenderAdapter(native,None,lambda:2.,predicts=False)
        with torch.no_grad():
            for _ in range(3):adapter(None,None,None,Pose())
        self.assertEqual(adapter.counts,render_counts(POSE_ARM,3));self.assertEqual(adapter.counts,dict(target=3,prediction=0))
        with self.assertRaisesRegex(ValueError,'rendered a prediction'):adapter(None,None,None,Pose())
        self.assertEqual(render_counts('fourier2',3),dict(target=3,prediction=3))
        both=SpeedRenderAdapter(native,None,lambda:2.)  # the image-trained arms still need a prediction after every target
        with torch.no_grad():
            both(None,None,None,Pose())
            with self.assertRaisesRegex(ValueError,'call order'):both(None,None,None,Pose())

    def test_pose_arm_is_outside_the_speed_rosters(self):
        from experiments.fourier_training_speed import POSE_ARM
        self.assertNotIn(POSE_ARM,ARMS);self.assertNotIn(POSE_ARM,{r['arm'] for r in pilot_roster()})

    def test_full_cost_ratio_and_quality_are_separate(self):
        native=dict(setup_s=10.,training_loop_s=100.,whole_job_s=150.,synthetic_median_mm=10.,acquired=[dict(view=str(i),mtre_mm=10.) for i in range(4)])
        fast=copy.deepcopy(native);fast.update(setup_s=30.,training_loop_s=20.,whole_job_s=70.,synthetic_median_mm=20.)
        result=paired_metrics(native,fast)
        self.assertAlmostEqual(result['setup_loop_speedup'],2.2);self.assertFalse(result['quality_within_limits'])
        fast['training_loop_s']=200.;self.assertLess(paired_metrics(native,fast)['setup_loop_speedup'],1.)

    def test_bad_quality_cannot_be_reported_as_parity_but_timing_survives(self):
        base=dict(setup_s=10.,training_loop_s=100.,whole_job_s=150.,synthetic_median_mm=10.,acquired=[dict(view=str(i),mtre_mm=10.) for i in range(4)])
        for kind in ('nan','duplicate','missing','negative'):
            bad=copy.deepcopy(base)
            if kind=='nan':bad['synthetic_median_mm']=float('nan')
            if kind=='duplicate':bad['acquired'][0]=bad['acquired'][1]
            if kind=='missing':bad['acquired'].pop()
            if kind=='negative':bad['acquired'][0]['mtre_mm']=-1.
            result=paired_metrics(base,bad)
            with self.subTest(kind=kind):
                self.assertEqual(result['quality_status'],'unavailable');self.assertIsNone(result['quality_within_limits']);self.assertEqual(result['setup_loop_speedup'],1.)

    def test_acquired_margin_uses_paired_differences(self):
        base=dict(setup_s=10.,training_loop_s=100.,whole_job_s=150.,synthetic_median_mm=10.,acquired=[dict(view=str(i),mtre_mm=v) for i,v in enumerate((10.,100.,11.,102.))])
        candidate=copy.deepcopy(base)
        for r,v in zip(candidate['acquired'],(9.6,100.8,11.8,101.6)):r['mtre_mm']=v
        result=paired_metrics(base,candidate)
        self.assertAlmostEqual(result['acquired_paired_median_delta_mm'],.2)
        self.assertAlmostEqual(result['acquired_difference_of_medians_mm'],.8)
        self.assertTrue(result['quality_within_limits'])
