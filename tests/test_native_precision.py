import unittest
import torch
from experiments.native_precision import arm_types,objective,roster,validate_rows


class NativePrecisionTests(unittest.TestCase):
    def test_dtype_contract_and_gradient_flow(self):
        for arm in ('fp32','loss64','full64'):
            rd,ld=arm_types(arm)
            pred=torch.arange(16,dtype=rd).reshape(1,1,4,4).requires_grad_()
            target=torch.zeros_like(pred,dtype=torch.float32)
            metric=lambda a,b:1-(a-b).square().mean().reshape(1)
            loss=objective(metric,lambda x:x,pred,target,0,arm)
            self.assertEqual(loss.dtype,ld)
            grad=torch.autograd.grad(loss,pred)[0]
            self.assertEqual(grad.dtype,rd);self.assertGreater(float(grad.norm()),0)
            with self.assertRaises(ValueError):objective(metric,lambda x:x,pred.to(torch.float64 if rd==torch.float32 else torch.float32),target,0,arm)
        with self.assertRaises(ValueError):arm_types('unknown')

    def test_exact_arm_roster_and_partial_rejection(self):
        cases=[dict(id='case'+str(i),dataset='deepfluoro') for i in range(4)]
        self.assertEqual(len(roster(cases)),12)
        with self.assertRaises(ValueError):validate_rows([],cases)
        with self.assertRaises(ValueError):validate_rows([dict(roster(cases)[0],status='failed')]*12,cases)

    def test_complete_raw_dtype_target_and_assessment_validation(self):
        import copy
        from experiments.derivative_resolution import sample_derivatives,assess
        cases=[dict(id='case0',dataset='deepfluoro',target_sha256='a'*64)]
        rows=[]
        for arm in ('fp32','loss64','full64'):
            rd,ld=arm_types(arm)
            raw=sample_derivatives(lambda x:.25+(x*torch.tensor([1.,.1,.7,.03,.01,.02],dtype=rd)).sum(),device='cpu',dtype=rd)
            rows.append(dict(case_id='case0',arm=arm,status='complete',derivatives=raw,assessment=assess(raw),dtype_receipt=dict(theta=str(rd),pose=str(rd),prediction=str(rd),objective=str(ld)),dtype_calls=99,target_sha256='a'*64))
        self.assertTrue(validate_rows(rows,cases))
        for key in ('dtype_receipt','dtype_calls','target_sha256','assessment'):
            bad=copy.deepcopy(rows);bad[0][key]=None
            with self.assertRaises(ValueError):validate_rows(bad,cases)

    def test_fixed_panel_matrix_validation_and_complete_strata(self):
        import json,tempfile
        from pathlib import Path
        from experiments.native_precision import load_cases
        path=Path(__file__).resolve().parents[1]/'docs/plans/2026-12-04-native-precision.json'
        self.assertEqual(len(load_cases(path)),8)
        payload=json.loads(path.read_text());payload['cases'][0]['base_matrix'][0][0][0]=10
        with tempfile.TemporaryDirectory() as tmp:
            changed=Path(tmp)/'panel.json';changed.write_text(json.dumps(payload))
            with self.assertRaises(ValueError):load_cases(changed)

    def test_native_double_pose_prediction_and_gradient_stay_double(self):
        import copy
        from test_xvr_learning import _make_synthetic_hu_subject
        from diffdrr.drr import DRR
        from diffdrr.data import transform_hu_to_density
        from diffdrr.pose import convert,RigidTransform
        from src.fvr.xvr_learning import render_xvr_spatial,_se3_exp_single
        subject,hu=_make_synthetic_hu_subject((24,24,24));drr=DRR(subject,sdd=1020.,height=16,delx=16.)
        pose=convert(torch.tensor([[3.14,.1,-.05]]),torch.tensor([[5.,720.,-6.]]),parameterization='euler_angles',convention='ZXY')
        theta=torch.zeros(6,dtype=torch.float64,requires_grad=True)
        pred=render_xvr_spatial(copy.deepcopy(drr).double(),transform_hu_to_density(hu,1).double(),None,RigidTransform(_se3_exp_single(theta)@pose.matrix.double()),n_samples=32)[0]
        self.assertEqual(pred.dtype,torch.float64)
        grad=torch.autograd.grad(pred.square().mean(),theta)[0]
        self.assertEqual(grad.dtype,torch.float64);self.assertTrue(torch.isfinite(grad).all());self.assertGreater(float(grad.norm()),1e-8)
