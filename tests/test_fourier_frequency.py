import copy
import unittest
import torch
from experiments.fourier_frequency import blur_image, roster, summarize_band

class FrequencyTests(unittest.TestCase):
 def test_zero_sigma_is_exact_identity(self):
  x=torch.randn(1,1,16,16,requires_grad=True)
  self.assertIs(blur_image(x,0),x)
 def test_blur_preserves_constant_gradients_rng_and_suppresses_high_frequency(self):
  x=torch.ones(2,1,64,64,requires_grad=True);rng=torch.random.get_rng_state().clone()
  out=blur_image(x,4);self.assertTrue(torch.allclose(out,x,atol=2e-6));out.sum().backward()
  self.assertTrue(torch.isfinite(x.grad).all());self.assertGreater(float(x.grad.norm()),0)
  self.assertTrue(torch.equal(rng,torch.random.get_rng_state()))
  grid=torch.arange(64);checker=((grid[:,None]+grid[None,:])%2).float()[None,None]
  self.assertLess(float(blur_image(checker,2).std()),float(checker.std())*.1)
 def test_invalid_sigma_and_shape_rejected(self):
  for sigma in (-1,float('nan'),float('inf')):
   with self.assertRaises(ValueError):blur_image(torch.ones(1,1,64,64),sigma)
  with self.assertRaises(ValueError):blur_image(torch.ones(2,3),2)
 def test_complete_roster_and_unreliable_reference(self):
  self.assertEqual(len(roster()),108)
  rows=valid_rows()
  self.assertTrue(summarize_band(rows,4)['qualified'])
  for bad in (rows[:-1],rows+[rows[0]]):self.assertFalse(summarize_band(bad,4)['qualified'])
  bad=copy.deepcopy(rows);next(r for r in bad if r['renderer']=='spatial500' and r['sigma']==4)['sweep']=[]
  x=summarize_band(bad,4);self.assertFalse(x['qualified']);self.assertFalse(x['reference_reliable'])
  bad=copy.deepcopy(rows);next(r for r in bad if r['renderer']=='fourier' and r['sigma']==4)['alignment']['grad_fourier']=[0.]*6
  self.assertFalse(summarize_band(bad,4)['qualified'])

 def test_new_study_requires_explicit_warn_mode(self):
  import os
  from unittest.mock import patch
  from experiments.native_reproducibility import study_mode
  for value in (None,'native','strict','warn'):
   with patch.dict(os.environ,{},clear=True):
    if value is not None:os.environ['DFVR_REPRO_MODE']=value
    if value=='warn':self.assertEqual(study_mode('fourier-frequency'),'warn')
    else:
     with self.assertRaises(ValueError):study_mode('fourier-frequency')

 def test_blur_autograd_matches_cpu_central_difference(self):
  x=torch.randn(1,1,16,16,dtype=torch.float64,generator=torch.Generator().manual_seed(19),requires_grad=True)
  loss=blur_image(x,2).square().mean();grad=torch.autograd.grad(loss,x)[0][0,0,7,9]
  with torch.no_grad():
   plus=x.detach().clone();minus=x.detach().clone();plus[0,0,7,9]+=1e-5;minus[0,0,7,9]-=1e-5
   fd=(blur_image(plus,2).square().mean()-blur_image(minus,2).square().mean())/2e-5
  self.assertAlmostEqual(float(grad),float(fd),places=9)
 def test_invalid_source_preserves_all_controller_deferrals(self):
  import tempfile,json
  from pathlib import Path
  from types import SimpleNamespace
  from experiments.colab_fourier_frequency import main
  with tempfile.TemporaryDirectory() as tmp:
   folder=Path(tmp)/'out'
   with self.assertRaises(SystemExit):main(SimpleNamespace(output=folder,snapshot='invalid'))
   terminal=json.loads((folder/'terminal.json').read_text())
   self.assertEqual(terminal['status'],'incomplete');self.assertEqual(len(terminal['attempts']),2)
   self.assertTrue(all(r['status']=='deferred' for r in terminal['attempts']))
   self.assertEqual(json.loads((folder/'decision.json').read_text())['gate_state'],'incomplete')
   self.assertEqual(len(json.loads((folder/'terminal-probes.json').read_text())),216)

 def test_erased_rotation_empty_fd_wrong_steps_and_backward_drift_cannot_pass(self):
  from experiments.fourier_frequency import evidence
  row=next(r for r in valid_rows() if r['renderer']=='fourier' and r['sigma']==4)
  for mutation in ('erased','empty','duplicate','drift','fallback'):
   x=copy.deepcopy(row)
   if mutation=='erased':
    x['alignment']['grad_fourier']=[1e-7,0.,0.,.01,.02,.03]
    for step in x['sweep']:step.update(grad_autograd=x['alignment']['grad_fourier'],grad_finite_diff=[0.,0.,0.,.01,.02,.03])
   if mutation=='empty':x['sweep']=[]
   if mutation=='duplicate':x['sweep'][1]=copy.deepcopy(x['sweep'][0])
   if mutation=='drift':x['sweep'][0]['grad_autograd']=[2.,3.,4.,.01,.02,.03]
   if mutation=='fallback':x['dispatch_receipts'][0]['triton_slice']=0
   self.assertFalse(evidence(x)['finite'],mutation)
 def test_terminal_reconciliation_and_record_order(self):
  from experiments.fourier_frequency import reconcile
  rows=valid_rows();self.assertEqual(summarize_band(rows,4),summarize_band(list(reversed(rows)),4))
  partial=reconcile(rows[:7],'synthetic kill');self.assertEqual(len(partial),108)
  self.assertEqual(sum(r['status']=='not_returned' for r in partial),101)
  repeated=reconcile([rows[0],rows[0]],'duplicate');self.assertEqual(repeated[0]['status'],'invalid_evidence')
 def test_actual_sweep_contract_and_missing_raw_result_rejected(self):
  from experiments.validation_protocol import derivative_sweep
  from experiments.fourier_frequency import FD_STEPS
  base=torch.eye(4)[None];target=torch.zeros(1,1,1,1)
  values=derivative_sweep(lambda m:m[:,0,3].reshape(1,1,1,1),base,target,lambda a,b:(a-b+1).square().sum(),FD_STEPS)
  self.assertEqual([(v['eps_rotation_rad'],v['eps_translation_mm']) for v in values],list(FD_STEPS));self.assertTrue(all(isinstance(v['self_fd_pass'],bool) for v in values))
  rows=valid_rows()
  for r in rows:r.pop('sweep')
  self.assertFalse(summarize_band(rows,4)['qualified'])


 def test_controller_recomputes_raw_evidence_and_receipts(self):
  import json,hashlib
  from experiments.colab_fourier_frequency import validate_worker
  from experiments.fourier_frequency import SIGMAS
  identity={'reproducibility':{'mode':'warn'}};gpu={'uuid':'GPU-fixed'};inputs={'dataset':'deepfluoro'};upstream={'commit':'fixed'}
  rows=valid_rows();value=dict(schema='DFVR-FOURIER-FREQUENCY-1',status='complete',dataset='deepfluoro',identity=identity,runtime_end=identity['reproducibility'],protocol_sha256='p',input_identity=inputs,upstream_identity=upstream,cuda_uuid='GPU-fixed',rows=rows,summaries=[summarize_band(rows,s) for s in SIGMAS])
  def validate(v):
   raw=json.dumps(v).encode();res=dict(status='ok',returncode=0,gpu_identity=gpu,protocol_sha256='p',result_sha256=hashlib.sha256(raw).hexdigest())
   return validate_worker(raw,res,'deepfluoro',identity,gpu,'p',inputs,upstream)
  self.assertEqual(len(validate(value)[1]),4)
  for field in ('schema','dataset','cuda_uuid','input_identity','upstream_identity'):
   bad=copy.deepcopy(value);bad[field]='different'
   with self.assertRaises(ValueError):validate(bad)
  bad=copy.deepcopy(value);bad['rows'][0]['sweep']=[]
  with self.assertRaises(ValueError):validate(bad)


 def test_explicit_cpu_threads_apply_even_if_environment_alone_does_not(self):
  import os
  from unittest.mock import patch
  from experiments.fourier_frequency import configure_threads
  before=torch.get_num_threads()
  try:
   torch.set_num_threads(1)
   with patch.dict(os.environ,OMP_NUM_THREADS='2',MKL_NUM_THREADS='2'):
    configure_threads();self.assertEqual(torch.get_num_threads(),2)
   with patch.dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='2'):
    with self.assertRaises(ValueError):configure_threads()
  finally:torch.set_num_threads(before)


def valid_rows():
 from experiments.fourier_frequency import FD_STEPS,evidence
 rows=[]
 for identity in roster():
  reference=[1.,2.,3.,.01,.02,.03];g=reference.copy()
  if identity['renderer']=='fourier' and identity['sigma']==0:g=[0.,1.,0.,.01,.02,.03]
  receipts=[dict(phase=p,triton_slice=1,triton_warp=1,torch_slice=0,torch_warp=0) for p in (['alignment']+['fd']*26+['image'])] if identity['renderer']=='fourier' else []
  r=dict(identity,status='complete',alignment=dict(grad_fourier=g,grad_spatial=reference),sweep=[dict(eps_rotation_rad=a,eps_translation_mm=b,grad_autograd=g.copy(),grad_finite_diff=g.copy()) for a,b in FD_STEPS],image_ncc=1.,dispatch_receipts=receipts)
  r.update(evidence(r,reference));rows.append(r)
 return rows
