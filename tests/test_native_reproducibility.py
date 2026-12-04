import os
import copy
import unittest
from unittest.mock import patch
import torch
from experiments.native_reproducibility import configure_runtime, compare_reproducibility

class NativeReproducibilityTests(unittest.TestCase):
 def setUp(self):
  self.before=(torch.are_deterministic_algorithms_enabled(),torch.is_deterministic_algorithms_warn_only_enabled(),torch.backends.cudnn.benchmark,torch.backends.cudnn.deterministic,torch.backends.cuda.matmul.allow_tf32,torch.backends.cudnn.allow_tf32,os.environ.get('CUBLAS_WORKSPACE_CONFIG'))
 def tearDown(self):
  a,w,b,d,m,c,e=self.before;torch.use_deterministic_algorithms(a,warn_only=w);torch.backends.cudnn.benchmark=b;torch.backends.cudnn.deterministic=d;torch.backends.cuda.matmul.allow_tf32=m;torch.backends.cudnn.allow_tf32=c
  if e is None:os.environ.pop('CUBLAS_WORKSPACE_CONFIG',None)
  else:os.environ['CUBLAS_WORKSPACE_CONFIG']=e
 def test_native_leaves_existing_runtime_settings_unchanged(self):
  x=configure_runtime('native');self.assertEqual(x['mode'],'native');self.assertEqual(self.before[:6],(x['algorithms'],x['warn_only'],x['cudnn_benchmark'],x['cudnn_deterministic'],x['matmul_tf32'],x['cudnn_tf32']))
 def test_warn_mode_records_actual_permissive_settings(self):
  x=configure_runtime('warn');self.assertTrue(x['algorithms']);self.assertTrue(x['warn_only']);self.assertFalse(x['strict_guarantee']);self.assertEqual(x['cublas_workspace'],':4096:8');self.assertFalse(x['matmul_tf32']);self.assertFalse(x['cudnn_tf32'])
 def test_unknown_mode_and_late_configuration_rejected(self):
  with self.assertRaises(ValueError):configure_runtime('silent-fallback')
  with patch('torch.cuda.is_initialized',return_value=True):
   with self.assertRaises(RuntimeError):configure_runtime('warn')
 def test_exact_comparison_rejects_missing_or_changed_fields(self):
  self.assertFalse(compare_reproducibility({}, {})['matched'])
  a=valid_summary();b=copy.deepcopy(a);self.assertTrue(compare_reproducibility(a,b)['matched'])
  for key in a:
   changed=copy.deepcopy(b);changed[key]='different'
   self.assertFalse(compare_reproducibility(a,changed)['matched'],key)

 def test_identically_truncated_or_nonfinite_evaluations_fail(self):
  from experiments.native_reproducibility import evaluation_issues
  for field in ('history','acquired','validation_visible'):
   a=valid_summary();a[field]=a[field][:-1]
   self.assertFalse(compare_reproducibility(a,copy.deepcopy(a))['matched'],field)
  a=valid_summary();a['history'][0]['validation']['mtre_mm'][0]=float('nan');self.assertTrue(evaluation_issues(a))
  a=valid_summary();a['acquired'][0]['matrix']=[[]];self.assertTrue(evaluation_issues(a))

 def test_explicit_followup_mode_rejects_unset_native_strict(self):
  from experiments.native_reproducibility import study_mode
  for mode in (None,'native','strict','silent'):
   with patch.dict(os.environ,{},clear=True):
    if mode is not None:os.environ['DFVR_REPRO_MODE']=mode
    with self.assertRaises(ValueError):study_mode('native-reproducibility')
  with patch.dict(os.environ,DFVR_REPRO_MODE='warn'):self.assertEqual(study_mode('native-reproducibility'),'warn')

 def test_unapplied_and_drifted_runtime_flags_fail(self):
  from experiments.native_reproducibility import read_runtime,assert_runtime
  before=read_runtime('warn');before['algorithms']=False
  with patch('experiments.native_reproducibility.read_runtime',return_value=before):
   with self.assertRaises(RuntimeError):configure_runtime('warn')
  current=configure_runtime('warn');torch.backends.cudnn.benchmark=True
  with self.assertRaises(RuntimeError):assert_runtime(current)

 def test_warning_counts_and_per_update_observations(self):
  import warnings
  from experiments.native_reproducibility import capture_warnings,check_update
  with capture_warnings() as counts:
   for _ in range(3):warnings.warn('unsupported backward',UserWarning)
  self.assertEqual(counts,{'UserWarning: unsupported backward':3})
  before=dict(target=0,prediction=0,model=0);after=dict(target=1,prediction=1,model=1)
  fresh=dict(pose=1,target=2,keep=3,input=4);check_update(before,after,fresh,0,1)
  for obs,new,end in (({},after,1),(fresh,before,1),(fresh,after,0)):
   with self.assertRaises(ValueError):check_update(before,new,obs,0,end)


 def test_validation_chunks_preserve_all_poses_outputs_and_original_order(self):
  from experiments.native_reproducibility import render_validation
  from diffdrr.pose import RigidTransform
  poses=RigidTransform(torch.eye(4).repeat(19,1,1));poses.matrix[:,0,3]=torch.arange(19)
  calls=[]
  def render(volume,seg,world,pose):
   calls.append(len(pose.matrix));x=pose.matrix[:,0,3]
   return x[:,None,None,None],x[:,None,None,None]>3,x>4
  with torch.no_grad():out=render_validation(render,None,None,None,poses,8)
  self.assertEqual(calls,[8,8,3]);self.assertEqual(out[0].flatten().tolist(),list(range(19)))
  self.assertEqual(out[2].tolist(),[i>4 for i in range(19)])
  with self.assertRaises(ValueError):render_validation(render,None,None,None,poses,8)


def valid_summary():
 val=dict(mtre_mm=[1.]*32,rotation_deg=[2.]*32,translation_mm=[3.]*32,median_mtre_mm=1.)
 a={k:'digest' for k in ('initial_model_sha256','final_model_sha256','target_input_stream_sha256','pose_contrast_stream_sha256','validation_image_sha256','validation_pose_sha256','volume_sha256','final_rng_sha256')}
 a.update(dataset='deepfluoro',seed=20261203,steps=8,density_calls=8,counts=dict(target=8,prediction=8,model=8),identity={'snapshot':'a'},input_identity={'dataset':'deepfluoro'},validation_visible=[True]*32,
  history=[dict(step=s,validation=copy.deepcopy(val)) for s in (0,8)],acquired=[dict(view=v,mtre_mm=1.,rotation_deg=2.,translation_mm=3.,matrix=[[[float(i==j) for j in range(4)] for i in range(4)]]) for v in ('000','001','002','004')])
 return a
