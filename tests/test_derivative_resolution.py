import copy
import math
import unittest
import torch
from experiments.derivative_resolution import sample_derivatives, assess, calibration, validate_calibration, evidence, roster, reconcile, summarize_band, SIGMAS, STEPS
from experiments.derivative_resolution_execution import expected_base

TRUTHS=[torch.eye(4).tolist(),torch.eye(4).tolist()]
TRUTHS[1][0][3]=10.


class DerivativeResolutionTests(unittest.TestCase):
    def analytic(self, dtype=torch.float64, backward=None):
        g=torch.tensor([1.,1e-4,-.7,.03,-.000002,.02],dtype=dtype)
        def loss(x):
            value=.25+(g*x).sum()+.01*x.square().sum()
            if backward is not None:
                correct=(g*x).sum(); wrong=(backward(g)*x).sum()
                value=value-correct+correct.detach()+wrong-wrong.detach()
            return value
        return sample_derivatives(loss,device='cpu',dtype=dtype)

    def test_correct_imbalanced_smooth_gradient(self):
        for dtype in (torch.float32,torch.float64):
            self.assertTrue(assess(self.analytic(dtype))['passed'])

    def test_wrong_sign_scaling_and_erased_group_rejected(self):
        for fn in (lambda g:-g,lambda g:1.5*g,lambda g:torch.cat((g[:3],g[3:]*0)),lambda g:g+torch.tensor([0.,.05,0.,0.,0.,0.],dtype=g.dtype)):
            self.assertFalse(assess(self.analytic(backward=fn))['passed'])

    def test_plateau_selection_independent_of_autograd(self):
        row=self.analytic(); first=assess(row); row['gradient']=[-v for v in row['gradient']]
        second=assess(row)
        self.assertEqual(first['selected_indices'],second['selected_indices'])
        self.assertTrue(first['passed']);self.assertFalse(second['passed'])

    def test_constant_and_cancellation_are_unresolved(self):
        for scale in (0.,1e-12):
            row=sample_derivatives(lambda x:1.+scale*x.sum(),device='cpu',dtype=torch.float32)
            self.assertFalse(assess(row)['passed'])
            self.assertEqual(assess(row)['state'],'unresolved_fd')

    def test_nonfinite_missing_duplicate_or_reordered_rejected(self):
        valid=self.analytic()
        variants=[]
        r=copy.deepcopy(valid);r['sweep'].pop();variants.append(r)
        r=copy.deepcopy(valid);r['sweep'][1]=copy.deepcopy(r['sweep'][0]);variants.append(r)
        r=copy.deepcopy(valid);r['sweep'].reverse();variants.append(r)
        r=copy.deepcopy(valid);r['gradient'][0]=float('nan');variants.append(r)
        r=copy.deepcopy(valid);r['sweep'][0]['plus'][0]=float('inf');variants.append(r)
        for r in variants:self.assertFalse(assess(r)['passed'])

    def test_unstable_fd_cannot_be_cherry_picked(self):
        row=self.analytic()
        for i,s in enumerate(row['sweep']):
            s['plus']=[v+(.01 if i%2 else -.01) for v in s['plus']]
        self.assertEqual(assess(row)['state'],'unresolved_fd')

    def test_baseline_noise_blocks_pass(self):
        row=self.analytic();row['repeats'][0]+=.001
        self.assertEqual(assess(row)['state'],'unstable_repeat')

    def test_raw_fd_values_and_call_roster(self):
        row=self.analytic();self.assertEqual(len(row['sweep']),len(STEPS))
        self.assertEqual([(r['eps_rotation_rad'],r['eps_translation_mm']) for r in row['sweep']],list(STEPS))
        self.assertTrue(all(len(r['plus'])==len(r['minus'])==6 for r in row['sweep']))
        self.assertTrue(math.isfinite(row['loss']))

    def test_complete_calibration_and_negative_controls(self):
        rows=calibration('cpu');self.assertTrue(validate_calibration(rows))
        self.assertFalse(validate_calibration(rows[:-1]))
        rows[0]['assessment']['passed']=False;self.assertFalse(validate_calibration(rows))

    def valid_rows(self):
        raw=self.analytic(torch.float32);g=raw['gradient'];rows=[]
        for identity in roster():
            receipts=[dict(phase=p,triton_slice=1,triton_warp=1,torch_slice=0,torch_warp=0) for p in (['alignment']+['fd']*99+['image'])] if identity['renderer']=='fourier' else []
            row=dict(identity,status='complete',alignment=dict(grad_fourier=g,grad_spatial=g),derivatives=copy.deepcopy(raw),image_ncc=1.,dispatch_receipts=receipts,backward_receipt=dict(triton_slice_backward=2,triton_warp_backward=2) if receipts else {},base_matrix=expected_base(TRUTHS,identity['base_index'],identity['range_index']),target_sha256='a'*64)
            row.update(evidence(row,g));rows.append(row)
        return rows

    def test_complete_roster_reference_and_backend(self):
        rows=self.valid_rows()
        self.assertEqual(len(rows),108)
        self.assertEqual(summarize_band(rows,2),summarize_band(list(reversed(rows)),2))
        self.assertTrue(summarize_band(rows,2)['reference']['qualified'])
        self.assertFalse(summarize_band(rows,2)['qualified']) # no frequency gain
        row=next(r for r in rows if r['renderer']=='fourier');reference=row['alignment']['grad_spatial']
        for change in ('missing','fallback','phase','alignment','reference'):
            bad=copy.deepcopy(row);ref=reference
            if change=='missing':bad['dispatch_receipts'].pop()
            if change=='fallback':bad['dispatch_receipts'][3]['torch_slice']=1
            if change=='phase':bad['dispatch_receipts'][0]['phase']='image'
            if change=='alignment':bad['alignment']['grad_fourier']=[0.]*6
            if change=='reference':ref=None
            self.assertFalse(evidence(bad,ref)['finite'],change)

    def test_reconciliation_partial_and_duplicate_never_qualify(self):
        rows=self.valid_rows();partial=reconcile(rows[:3],'killed')
        self.assertEqual(len(partial),108);self.assertEqual(sum(r['status']=='not_returned' for r in partial),105)
        self.assertFalse(summarize_band(partial,8)['qualified'])
        duplicated=reconcile([rows[0],rows[0]],'duplicate')
        self.assertEqual(duplicated[0]['status'],'invalid_evidence')

    def test_controller_recomputes_source_device_calibration_and_raw_records(self):
        import json,hashlib
        from experiments.colab_derivative_resolution import validate_worker
        identity={'reproducibility':{'mode':'warn'}};gpu={'uuid':'GPU-fixed'};inputs={'dataset':'deepfluoro'};upstream={'commit':'fixed'}
        rows=self.valid_rows();value=dict(schema='DFVR-FOURIER-RESOLUTION-1',status='complete',dataset='deepfluoro',identity=identity,runtime_end=identity['reproducibility'],protocol_sha256='p',input_identity=inputs,upstream_identity=upstream,cuda_uuid='GPU-fixed',rows=rows,summaries=[summarize_band(rows,s) for s in SIGMAS],calibration=calibration('cpu'),trained_updates=0,new_independent_anatomies=0,base_draw_indices=[0,1],truth_matrix=TRUTHS)
        def validate(v):
            raw=json.dumps(v).encode();res=dict(status='ok',returncode=0,gpu_identity=gpu,protocol_sha256='p',result_sha256=hashlib.sha256(raw).hexdigest())
            return validate_worker(raw,res,'deepfluoro',identity,gpu,'p',inputs,upstream,TRUTHS)
        self.assertEqual(len(validate(value)[1]),3)
        for field in ('schema','dataset','cuda_uuid','input_identity','upstream_identity','calibration'):
            bad=copy.deepcopy(value);bad[field]=[]
            with self.assertRaises((ValueError,TypeError)):validate(bad)
        bad=copy.deepcopy(value);bad['rows'][0]['derivatives']['sweep']=[]
        with self.assertRaises(ValueError):validate(bad)

    def test_controller_startup_accounts_all_216_missing_probes(self):
        import tempfile,json
        from pathlib import Path
        from types import SimpleNamespace
        from experiments.colab_derivative_resolution import main
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)/'out'
            with self.assertRaises(SystemExit):main(SimpleNamespace(output=folder,snapshot='invalid'))
            self.assertEqual(len(json.loads((folder/'terminal-probes.json').read_text())),216)
            self.assertEqual(json.loads((folder/'decision.json').read_text())['gate_state'],'incomplete')

    def test_new_study_requires_explicit_warn_runtime(self):
        import os
        from unittest.mock import patch
        from experiments.native_reproducibility import study_mode
        with patch.dict(os.environ,{},clear=True):
            with self.assertRaises(ValueError):study_mode('fourier-resolution')
            os.environ['DFVR_REPRO_MODE']='warn'
            self.assertEqual(study_mode('fourier-resolution'),'warn')

    def test_worker_binding_initial_native_and_broken_fourier_link(self):
        from experiments.derivative_resolution import bind_row
        rows=self.valid_rows();native=rows[0];bound=bind_row(native,[])
        self.assertTrue(bound['finite'])
        fourier=next(r for r in rows if r['renderer']=='fourier' and r['sigma']==native['sigma'] and r['base_index']==native['base_index'] and r['range_index']==native['range_index'] and r['contrast']==native['contrast'])
        self.assertTrue(bind_row(fourier,[bound])['finite'])
        self.assertFalse(bind_row(fourier,[])['finite'])

    def test_one_failed_derivative_and_invalid_baseline_block_band(self):
        for renderer in ('spatial500','fourier'):
            rows=self.valid_rows();r=next(r for r in rows if r['renderer']==renderer and r['sigma']==2)
            r['derivatives']['gradient']=[-v for v in r['derivatives']['gradient']]
            band=summarize_band(rows,2)
            self.assertFalse(band['reference' if renderer=='spatial500' else 'candidate']['qualified'])
            self.assertFalse(band['qualified'])
        rows=self.valid_rows();r=next(r for r in rows if r['renderer']=='fourier' and r['sigma']==0)
        r['derivatives']['gradient']=[-v for v in r['derivatives']['gradient']]
        self.assertFalse(summarize_band(rows,8)['baseline_reliable'])

    def test_calibration_states_kink_and_nonlinear_truncation(self):
        rows=calibration('cpu');by={r['mode']:r for r in rows}
        self.assertEqual(by['kink']['assessment']['state'],'unresolved_kink_or_curvature')
        self.assertEqual(by['near_scale']['assessment']['state'],'autograd_mismatch')
        nonlinear=by['nonlinear']['assessment']['fd_vectors']
        self.assertGreater(abs(nonlinear[-1][3]-nonlinear[0][3]),.005)
        wrong=next(r for r in rows if r['mode']=='wrong_sign');constant=by['constant']
        wrong.update(raw=constant['raw'],assessment=constant['assessment'])
        self.assertFalse(validate_calibration(rows))

    def test_strict_journal_recovery_records_damage(self):
        import tempfile,json
        from pathlib import Path
        from experiments.derivative_resolution_execution import journal_rows
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);(folder/'trials.jsonl').write_text('{"status":"complete"}\nBROKEN\n{"torn":')
            with self.assertRaises(ValueError):journal_rows(folder,strict=True)
            self.assertEqual(len(journal_rows(folder)),1)
            self.assertEqual([r['line'] for r in json.loads((folder/'journal-recovery-issues.json').read_text())],[2,3])

    def test_archive_working_bytes_binding(self):
        import tempfile,tarfile,io,hashlib
        from pathlib import Path
        from experiments.derivative_resolution_execution import archive_matches_identity
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'source.tar.gz';raw=b'correct source'
            with tarfile.open(path,'w:gz') as z:
                m=tarfile.TarInfo('file.py');m.size=len(raw);z.addfile(m,io.BytesIO(raw))
            archive_matches_identity(path,dict(files={'file.py':hashlib.sha256(raw).hexdigest()}))
            with self.assertRaises(ValueError):archive_matches_identity(path,dict(files={'file.py':'wrong'}))

    def test_feasibility_memory_worker_cap_missing_and_timeout_cleanup(self):
        import sys
        from experiments.derivative_resolution_execution import feasibility
        from experiments.colab_resolution_supervisor import supervise
        pilot=dict(status='complete',resources=dict(worker_wall_s=100,peak_process_gpu_bytes=500))
        self.assertTrue(feasibility(pilot,1000,1000)['eligible'])
        self.assertFalse(feasibility(pilot,1000,600)['eligible'])
        pilot['resources']['worker_wall_s']=1300
        self.assertFalse(feasibility(pilot,3000,1000)['eligible'])
        self.assertFalse(feasibility({},3000,1000)['eligible'])
        result=supervise([sys.executable,'-c','import time; time.sleep(20)'],timeout=.2)
        self.assertTrue(result['timed_out']);self.assertLess(result['wall_s'],8.)

    def test_pose_base_range_and_target_corruption_rejected(self):
        from experiments.derivative_resolution_execution import validate_poses
        rows=self.valid_rows();value=dict(base_draw_indices=[0,1],truth_matrix=TRUTHS,rows=rows)
        validate_poses(value,TRUTHS)
        for mutation in ('base','range','target'):
            bad=copy.deepcopy(value)
            if mutation=='base':bad['truth_matrix'].reverse()
            if mutation=='range':bad['rows'][0]['base_matrix']=expected_base(TRUTHS,0,1)
            if mutation=='target':bad['rows'][-1]['target_sha256']='b'*64
            with self.assertRaises(ValueError):validate_poses(bad,TRUTHS)

    def test_backward_observation_counts_actual_method_calls(self):
        from contextlib import ExitStack
        from unittest.mock import patch
        from src.fvr import triton_slice
        from experiments.derivative_resolution_execution import observe_backward
        class Fake:
            @staticmethod
            def backward(ctx,grad):return grad+1
        with patch.object(triton_slice,'_TritonFourierSlice3DFn',Fake,create=True),patch.object(triton_slice,'_PouPinholeWarpSumFn',type('Other',(),{'backward':staticmethod(lambda ctx,grad:grad+2)}),create=True):
            with ExitStack() as stack:
                counts=observe_backward(stack)
                self.assertEqual(triton_slice._TritonFourierSlice3DFn.backward(None,1),2)
                self.assertEqual(triton_slice._PouPinholeWarpSumFn.backward(None,1),3)
                self.assertEqual(counts,dict(triton_slice_backward=1,triton_warp_backward=1))
        row=next(r for r in self.valid_rows() if r['renderer']=='fourier')
        row['backward_receipt']['triton_slice_backward']=0
        self.assertFalse(evidence(row,row['alignment']['grad_spatial'])['finite'])


if __name__=='__main__':unittest.main()
