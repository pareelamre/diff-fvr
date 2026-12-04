"""Fail-closed phase, source, telemetry and admission gates; no GPU required."""
import copy
import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from experiments import colab_native_cache as c
from experiments.native_reproducibility import validate_record,controlled_qualification

class ControllerTests(unittest.TestCase):
 def test_roster_orders_second_seed_reversed_and_repeats_last(self):
  rows=c.job_roster('main');self.assertEqual(len(rows),10)
  self.assertEqual([r['arm'] for r in rows],['native','cached']*2+['cached','native']*2+['native','native'])
  self.assertEqual([r['replicate'] for r in rows],[False]*8+[True]*2)
  self.assertEqual(len({c.job_name(r) for r in rows}),10)

 def test_bounded_roster_keeps_first_seed_pairs_and_both_native_repeats(self):
  rows=c.job_roster('bounded-main');self.assertEqual(len(rows),6)
  self.assertTrue(all(r['seed']==20261203 and r['steps']==500 for r in rows))
  self.assertEqual([r['arm'] for r in rows],['native','cached','native','cached','native','native'])
  self.assertEqual([r['replicate'] for r in rows],[False]*4+[True]*2)
  values={(d,a):1000. for d in c.DATASETS for a in ('native','cached')}
  self.assertFalse(c.cost_decision(values,7200)['approved'])
  self.assertTrue(c.cost_decision(values,7200,'bounded-main')['approved'])
  good=dict(paired=True,complete=True,quality_within_declared_limits=True,demonstrated=True,reproducibility={'matched':True})
  verdict=c.phase_verdict('bounded-main',[good]*2,[good]*2,True)
  self.assertTrue(verdict['observed_native_repeatability']);self.assertTrue(verdict['bounded_improvement_observed']);self.assertIsNone(verdict['improvement_demonstrated'])

 def test_cost_requires_each_job_cap_and_finalization_reserve(self):
  values={(d,a):100. for d in c.DATASETS for a in ('native','cached')}
  self.assertTrue(c.cost_decision(values,1180)['approved']);self.assertFalse(c.cost_decision(values,1179)['approved'])
  values[('deepfluoro','native')]=1801.;self.assertFalse(c.cost_decision(values,7200)['approved'])
  values[('deepfluoro','native')]=float('nan');self.assertFalse(c.cost_decision(values,7200)['approved'])

 def test_integration_cannot_claim_main_and_failed_attempt_invalidates(self):
  good=dict(paired=True,complete=True,quality_within_declared_limits=True,demonstrated=True,reproducibility={'matched':True})
  self.assertTrue(all(v is None for v in c.phase_verdict('integration',[good]*2,[],True).values()))
  self.assertFalse(any(c.phase_verdict('main',[],[],True).values()))
  self.assertTrue(all(c.phase_verdict('main',[good]*4,[good]*2,True).values()))
  self.assertFalse(any(c.phase_verdict('main',[good]*4,[good]*2,True,False).values()))
  good['reproducibility']['matched']=False
  self.assertFalse(c.phase_verdict('main',[good]*4,[good]*2,True)['improvement_demonstrated'])

 def test_swapped_record_digest_protocol_and_telemetry_rejected(self):
  value=dict(dataset='deepfluoro',arm='native',seed=20261203,steps=8,phase='integration',identity={'mode':'warn'})
  raw=json.dumps(value).encode();gpu={'uuid':'one'}
  res=dict(status='ok',returncode=0,gpu_identity=gpu,protocol_sha256='p',result_sha256=hashlib.sha256(raw).hexdigest())
  validate_record(value,res,value,raw,'p',gpu)
  for field,change in (('dataset','femur'),('phase','main'),('steps',500),('seed',20261204),('arm','cached')):
   wrong=dict(value);wrong[field]=change
   with self.assertRaises(ValueError):validate_record(wrong,res,value,raw,'p',gpu)
  for field,change in (('status','invalid'),('returncode',1),('gpu_identity',{'uuid':'two'}),('protocol_sha256','q'),('result_sha256','wrong')):
   wrong=dict(res);wrong[field]=change
   with self.assertRaises(ValueError):validate_record(value,wrong,value,raw,'p',gpu)

 def test_prior_phase_requires_correct_roster_prepared_input_and_completed_attempts(self):
  with tempfile.TemporaryDirectory() as temp:
   root=Path(temp);plans=c.job_roster('qualification')
   ctl=dict(phase='qualification',identity={'s':1},gpu_identity={'u':1},protocol_sha256='p',prepared_sha256='raw',planned=plans)
   attempts=[dict(r,status='complete',resources={'valid':True}) for r in plans]
   (root/'controller.json').write_text(json.dumps(ctl));(root/'terminal.json').write_text(json.dumps(dict(status='complete',attempts=attempts)))
   inputs={d:{'dataset':d} for d in c.DATASETS}
   with patch.object(c,'accepted_record',return_value=({}, {'valid':True})):
    self.assertEqual(len(c.prior_phase(root,'qualification',{'s':1},{'u':1},'p','raw',inputs)),2)
    with self.assertRaises(ValueError):c.prior_phase(root,'qualification',{'s':1},{'u':1},'p','changed',inputs)
    attempts[0]['status']='failed';(root/'terminal.json').write_text(json.dumps(dict(status='complete',attempts=attempts)))
    with self.assertRaises(ValueError):c.prior_phase(root,'qualification',{'s':1},{'u':1},'p','raw',inputs)

 def test_gate_failure_defers_every_planned_job_and_writes_terminal(self):
  with tempfile.TemporaryDirectory() as temp:
   args=SimpleNamespace(output=Path(temp)/'out',phase='main')
   with patch.object(c,'execute',side_effect=ValueError('measured-cost gate')):
    with self.assertRaises(SystemExit):c.main(args)
   term=json.loads((args.output/'terminal.json').read_text());planned=json.loads((args.output/'planned.json').read_text())
   self.assertEqual(term['status'],'incomplete');self.assertEqual(len(term['attempts']),10)
   self.assertEqual([c.job_name(r) for r in term['attempts']],[c.job_name(r) for r in planned])
   self.assertTrue(all(r['status']=='deferred' and 'measured-cost gate' in r['reason'] for r in term['attempts']))

 def test_deadline_and_exact_qualification_are_nonvacuous(self):
  with patch.object(c.time,'monotonic',return_value=100):
   with self.assertRaises(TimeoutError):c.check_deadline(100)
  self.assertFalse(controlled_qualification({}))
  q={k:True for k in ('image_bitwise_equal','native_repeat_image_bitwise_equal','prediction_mask_visibility_bitwise_equal','gradient_bitwise_equal','validation_chunk_bitwise_equal')};q['full_losses']=[1.,1.]
  self.assertTrue(controlled_qualification(q));q['full_losses']=[1.,1.01];self.assertFalse(controlled_qualification(q))
