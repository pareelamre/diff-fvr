import copy
import unittest
import torch
from experiments.derivative_resolution import sample_derivatives,assess,STEPS,EPS32
from experiments.native_localization import LOCAL_STEPS,IMAGE_STEPS,measure,calibration64,image_basis,validate_rows,ARMS,axes_report,crossed,interpretation


class LocalizationTests(unittest.TestCase):
    def test_existing_default_contract_and_custom_steps(self):
        fn=lambda x:.25+(x*torch.tensor([1.,.1,.7,.03,.01,.02],dtype=x.dtype)).sum()
        old=sample_derivatives(fn,device='cpu',dtype=torch.float64)
        explicit=sample_derivatives(fn,device='cpu',dtype=torch.float64,steps=STEPS)
        self.assertEqual(old,explicit);self.assertEqual(assess(old),assess(old,steps=STEPS,epsilon=EPS32))
        raw,check=measure(fn,'local64',device='cpu')
        self.assertTrue(check['passed']);self.assertEqual([(r['eps_rotation_rad'],r['eps_translation_mm']) for r in raw['sweep']],list(LOCAL_STEPS))
        self.assertFalse(assess(raw)['passed'])

    def test_local_analytic_controls_and_negative_states(self):
        rows=calibration64('cpu')
        self.assertTrue(all(r['assessment']['state']==r['expected_state'] for r in rows))
        self.assertTrue(any(r['expected_state']=='autograd_mismatch' for r in rows))
        self.assertTrue(any(r['expected_state']=='unresolved_kink_or_curvature' for r in rows))

    def test_image_basis_is_fixed_foreground_only_and_differentiable_loss(self):
        image=torch.arange(64,dtype=torch.float64).reshape(1,1,8,8)
        before=torch.random.get_rng_state().clone();basis=image_basis(image)
        self.assertEqual(basis.shape,(6,1,1,8,8));self.assertTrue(torch.equal(before,torch.random.get_rng_state()))
        self.assertTrue(torch.equal(basis[...,0,0],torch.zeros_like(basis[...,0,0])))
        self.assertTrue(torch.isfinite(basis).all());self.assertTrue(torch.equal(basis,image_basis(image)))
        with self.assertRaises(ValueError):image_basis(image.float())
        with self.assertRaises(ValueError):image_basis(torch.zeros_like(image))

    def test_invalid_steps_and_noise_floor_cannot_pass(self):
        raw,check=measure(lambda x:.25+x.sum(),'local64',device='cpu')
        for kwargs in (dict(steps=()),dict(steps=((0.,0.),)*8),dict(steps=tuple(reversed(LOCAL_STEPS))),dict(steps=(LOCAL_STEPS[0],)*8),dict(epsilon=0),dict(epsilon=float('nan'))):
            self.assertFalse(assess(raw,**kwargs)['passed'])
        with self.assertRaises(ValueError):measure(lambda x:x.sum(),'unknown',device='cpu')

    def test_archived_assessments_remain_identical(self):
        import json,zipfile,math
        from pathlib import Path
        def compare(actual,expected):
            if isinstance(expected,float):
                # Python versions can round aggregate diagnostics differently.
                # Verdicts, selected steps, flags and structure remain exact.
                self.assertTrue(math.isclose(actual,expected,rel_tol=2e-14,abs_tol=1e-14),(actual,expected))
            elif isinstance(expected,dict):
                self.assertEqual(actual.keys(),expected.keys())
                for key in expected:compare(actual[key],expected[key])
            elif isinstance(expected,list):
                self.assertEqual(len(actual),len(expected))
                for a,b in zip(actual,expected):compare(a,b)
            else:self.assertEqual(actual,expected)
        root=Path(__file__).resolve().parents[1]
        for folder in ('fourier-resolution-20261204','native-precision-20261204'):
            with zipfile.ZipFile(root/'outputs'/folder/'final-evidence.zip') as z:
                for ds in ('deepfluoro','femur'):
                    for r in json.loads(z.read('study/'+ds+'/result.json'))['rows']:
                        old=r['assessment'] if 'assessment' in r else r['derivative_check']
                        compare(assess(r['derivatives']),old)

    def test_raw_roster_dtype_kind_target_and_calibration_validation(self):
        from experiments.native_localization import validate_calibration
        case=dict(id='fixed',target_sha256='a'*64);rows=[]
        for arm in ARMS:
            raw,check=measure(lambda x:.25+(x*torch.tensor([1.,.1,.7,.03,.01,.02],dtype=x.dtype)).sum(),arm,device='cpu')
            rows.append(dict(case_id='fixed',arm=arm,status='complete',input_kind='image_basis' if arm=='image_loss64' else 'pose',units='dimensionless_basis_groups' if arm=='image_loss64' else 'rad_mm_pose_groups',derivatives=raw,assessment=check,axis_report=axes_report(raw,arm,check),crossed=crossed(raw,arm),dtype_calls=99,dtype_receipt=dict(theta='torch.float64',input='torch.float64',prediction='torch.float64',objective='torch.float64'),boundary_calls=99,boundary_receipt={k:'torch.float64' for k in ('renderer','blur_pred','blur_target','transform_pred','transform_target','ncc_or_mse')},precision_trace=dict(valid=True,scope='dependent_forward_arithmetic',violations=[],dependent_operators=5,parameter_dependent_operators=3,operator_sha256='a'*64),target_dtype='torch.float32',target_shape=[1,1,128,128],target_sha256='a'*64))
        self.assertTrue(validate_rows(rows,[case]))
        for field in ('input_kind','dtype_receipt','dtype_calls','target_sha256','assessment','precision_trace','boundary_receipt','axis_report','crossed','target_shape'):
            bad=copy.deepcopy(rows);bad[0][field]=None
            with self.assertRaises(ValueError):validate_rows(bad,[case])
        with self.assertRaises(ValueError):validate_rows(rows[:-1],[case])
        with self.assertRaises(ValueError):validate_rows([rows[0]]*4,[case])
        controls=calibration64('cpu');controls[0]['assessment']['passed']=False
        self.assertFalse(validate_calibration(controls));self.assertFalse(validate_calibration(controls[:-1]))

    def test_smooth_truncation_can_fail_coarse_but_pass_local_without_changed_gradient(self):
        g=torch.tensor([1.,.1,-.7,.03,.01,.02],dtype=torch.float64)
        fn=lambda x:.25+(g*x).sum()+100*x[4].pow(3)
        coarse,old=measure(fn,'reference64',device='cpu');local,new=measure(fn,'local64',device='cpu')
        self.assertEqual(coarse['gradient'],local['gradient'])
        self.assertFalse(old['passed']);self.assertTrue(new['passed'])

    def test_hidden_float_roundtrip_is_detected_and_constants_allowed(self):
        from experiments.localization_evidence import PrecisionTrace
        x=torch.ones(6,dtype=torch.float64,requires_grad=True)
        with PrecisionTrace([x]) as good:y=x.square().sum()+torch.tensor(1.,dtype=torch.float32)
        self.assertTrue(good.report()['valid']);self.assertEqual(y.dtype,torch.float64)
        with PrecisionTrace([x]) as bad:y=x.float().double().sum()
        self.assertFalse(bad.report()['valid']);self.assertTrue(bad.report()['violations'])
        with PrecisionTrace([x]) as alias:
            matrix=torch.zeros(6,6,dtype=torch.float64);matrix[:,0].copy_(x);y=matrix.float().double().sum()
        self.assertFalse(alias.report()['valid']);self.assertGreater(alias.report()['parameter_dependent_operators'],0)
        from src.fvr.xvr_learning import _se3_exp_single
        with PrecisionTrace([x]) as pose:y=_se3_exp_single(x*1e-3).float().double().sum()
        self.assertFalse(pose.report()['valid']);self.assertGreater(pose.report()['parameter_dependent_operators'],0)

    def test_weak_axis_kink_does_not_establish_all_coordinate_reliability(self):
        raw,check=measure(lambda x:.25+x[0]+.005*x[1].abs()+x[2]+x[3:].sum(),'local64',device='cpu')
        self.assertTrue(check['passed'])
        report=axes_report(raw,'local64',check)
        self.assertFalse(report['all_six_resolved_consistent']);self.assertFalse(report['axes'][1]['resolved_consistent'])

    def test_crossed_readouts_and_uninterpretable_replay(self):
        g=torch.tensor([1.,.1,-.7,.03,.01,.02],dtype=torch.float64);fn=lambda x:.25+(g*x).sum()+100*x[4].pow(3)
        pair={}
        for arm in ('reference64','local64'):
            raw,check=measure(fn,arm,device='cpu');pair[arm]=dict(derivatives=raw,assessment=check)
        self.assertEqual(interpretation(pair,False),'uninterpretable_reference_mismatch')
        self.assertEqual(interpretation(pair,True),'step_range_sensitive_at_eps64')

    def test_guarded_startup_and_partial_journal_recover_all32(self):
        import tempfile,json
        from pathlib import Path
        from types import SimpleNamespace
        from experiments.exp48_native_precision import guarded_controller
        from experiments.native_precision import load_cases
        from experiments.localization_evidence import recover
        root=Path(__file__).resolve().parents[1];cases=load_cases(root/'docs/plans/2026-12-04-native-precision.json')
        with tempfile.TemporaryDirectory() as tmp:
            output=Path(tmp)/'out'
            with self.assertRaises(SystemExit):guarded_controller(SimpleNamespace(output=output,archive=None,archive_sha='invalid',snapshot='invalid'),arms=ARMS)
            rows=json.loads((output/'terminal.json').read_text())['terminal_rows'];self.assertEqual(len(rows),32)
            (output/'deepfluoro').mkdir();first=dict(case_id=cases[0]['id'],arm=ARMS[0],status='complete')
            (output/'deepfluoro/trials.jsonl').write_text(json.dumps(first)+'\n'+json.dumps(first)+'\n{"torn":')
            rows=recover(cases,output,ARMS);self.assertEqual(len(rows),32);self.assertEqual(rows[0]['status'],'invalid_evidence');self.assertTrue(all(not r['worker_accepted'] for r in rows))

    def test_historical_replay_checks_pose_loss_gradient_and_state(self):
        from experiments.localization_evidence import replay
        case=dict(id='fixed',base_matrix=[],truth_matrix=[],sigma=8,contrast=5,target_sha256='a'*64)
        raw,check=measure(lambda x:.25+x.sum(),'reference64',device='cpu')
        row=dict(case_receipt={k:v for k,v in case.items() if k!='id'},derivatives=raw,assessment=check)
        ref={'fixed':dict(derivatives=raw,state=check['state'])}
        self.assertTrue(replay(row,case,ref)['matched'])
        changed=copy.deepcopy(row);changed['derivatives']['gradient'][0]*=2
        self.assertFalse(replay(changed,case,ref)['matched'])
        changed=copy.deepcopy(row);changed['case_receipt']['sigma']=2
        self.assertFalse(replay(changed,case,ref)['matched'])


if __name__=='__main__':unittest.main()
