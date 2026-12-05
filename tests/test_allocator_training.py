import copy
import unittest
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import patch
import hashlib
import runpy
from experiments.allocator_training_protocol import integration_roster,main_roster,allocator_environment,admit,complete,cache_inventory,checkpoint_inventory,effective_allocator,reports_complete,CACHES
from tests.test_fourier_training_speed import pilot


def integration():
    original=pilot()
    return [dict(next(r for r in original if (r['dataset'],r['arm'],r['repeat'])==(j['dataset'],j['arm'],0)),environment={'allocator':'expandable_segments:True'}) for j in integration_roster()]


class AllocatorTrainingTests(unittest.TestCase):
    def test_wrapper_keeps_all_numerical_worker_arguments(self):
        root=Path(__file__).resolve().parents[1]
        code="""import hashlib,json,os,sys
from pathlib import Path
import experiments.exp51_fourier_training_comparison as m
os.environ.update(PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True',CUDA_VISIBLE_DEVICES='0',DFVR_COMPARISON_PROTOCOL_SHA256=hashlib.sha256(Path('docs/plans/2026-12-05-fourier-500-comparison.md').read_bytes()).hexdigest())
m.runpy.run_module=lambda *args,**kwargs:print(json.dumps(sys.argv))
m.runtime_receipt=lambda:dict(backend='native',expandable_segments_observed=True)
for key in ('TRITON_CACHE_DIR','CUDA_CACHE_PATH','TORCHINDUCTOR_CACHE_DIR'):
    path=Path(sys.argv[sys.argv.index('--environment-receipt')+1]).parent/key;path.mkdir();os.environ[key]=str(path)
m.main(sys.argv[1:])
"""
        with tempfile.TemporaryDirectory() as tmp:
            forwarded=['--worker','--dataset','femur','--arm','cached','--output','/evidence','--private-root','/private','--archive-sha','abc','--phase','main','--steps','500','--repeat','0']
            env=dict(os.environ);env.pop('PYTORCH_ALLOC_CONF',None)
            raw=subprocess.check_output([sys.executable,'-c',code,'--wrapped-worker','--environment-receipt',str(Path(tmp)/'environment.json')]+forwarded,cwd=root,env=env,text=True)
            self.assertEqual(json.loads(raw),['experiments.exp50_fourier_training_speed']+forwarded)
            receipt=json.loads((Path(tmp)/'environment.json').read_bytes());self.assertEqual(receipt['allocator'],'expandable_segments:True')

    def test_cold_cache_and_effective_allocator_must_be_observed(self):
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory() as tmp:
            env={}
            for name in ('TRITON_CACHE_DIR','CUDA_CACHE_PATH','TORCHINDUCTOR_CACHE_DIR'):
                path=Path(tmp)/name;path.mkdir();env[name]=str(path)
            self.assertTrue(all(not r['files'] for r in cache_inventory(env,require_empty=True).values()))
            (Path(env['TRITON_CACHE_DIR'])/'compiled').write_bytes(b'code')
            with self.assertRaises(ValueError):cache_inventory(env,require_empty=True)
        fake=SimpleNamespace(cuda=SimpleNamespace(memory_snapshot=lambda:[dict(is_expandable=True)],memory=SimpleNamespace(get_allocator_backend=lambda:'native')))
        self.assertTrue(effective_allocator(fake)['expandable_segments_observed'])
        fake.cuda.memory_snapshot=lambda:[dict(is_expandable=False)]
        with self.assertRaises(ValueError):effective_allocator(fake)

    def test_checkpoint_inventory_cannot_silently_drop_completed_workers(self):
        import hashlib
        jobs=integration_roster();names=[f"pilot-{r['dataset']}-{r['repeat']}-{r['arm']}" for r in jobs]
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);summaries={name:dict(status='failed',error='before checkpoint') for name in names}
            path=root/names[0]/'checkpoint.pt';path.parent.mkdir();path.write_bytes(b'checkpoint')
            summaries[names[0]]=dict(status='complete',checkpoint_sha256=hashlib.sha256(b'checkpoint').hexdigest())
            inventory=checkpoint_inventory(root,names,summaries);self.assertEqual(sum(r['state']=='saved' for r in inventory),1)
            path.unlink()
            with self.assertRaises(ValueError):checkpoint_inventory(root,names,summaries)
            path.write_bytes(b'wrong')
            with self.assertRaises(ValueError):checkpoint_inventory(root,names,summaries)
            path.write_bytes(b'checkpoint');extra=root/'unexpected'/'checkpoint.pt';extra.parent.mkdir();extra.write_bytes(b'extra')
            with self.assertRaises(ValueError):checkpoint_inventory(root,names,summaries)

    def test_fixed_counterbalanced_rosters(self):
        self.assertEqual([(r['dataset'],r['arm']) for r in integration_roster()],[('deepfluoro','fourier2'),('deepfluoro','cached'),('femur','cached'),('femur','fourier2')])
        rows=main_roster();self.assertEqual(len(rows),8)
        self.assertEqual([r['arm'] for r in rows],['fourier2','cached','cached','fourier2','cached','fourier2','fourier2','cached'])
        self.assertEqual([r['repeat'] for r in rows],[0]*4+[1]*4)

    def test_allocator_is_explicit_and_conflicts_fail(self):
        self.assertEqual(allocator_environment({'PYTORCH_CUDA_ALLOC_CONF':'expandable_segments:True'}),'expandable_segments:True')
        for env in ({},{'PYTORCH_CUDA_ALLOC_CONF':'wrong'},{'PYTORCH_CUDA_ALLOC_CONF':'expandable_segments:True','PYTORCH_ALLOC_CONF':'backend:cudaMallocAsync'}):
            with self.assertRaises(ValueError):allocator_environment(env)

    def test_admission_checks_work_pairing_and_whole_budget_not_quality(self):
        rows=integration();result=admit(rows,remaining_s=7000);self.assertTrue(result['run_main'])
        rows[0]['quality_within_limits']=False;self.assertTrue(admit(rows,remaining_s=7000)['run_main'])
        for key,value in (('input_sha256','different'),('status','failed'),('counts',{}),('initial_optimizer_sha256','different'),('environment',{}),('whole_job_s',float('nan'))):
            bad=copy.deepcopy(rows);bad[0][key]=value
            with self.subTest(key=key):self.assertFalse(admit(bad,remaining_s=7000)['run_main'])
        self.assertFalse(admit(rows[:-1],remaining_s=7000)['run_main'])
        self.assertFalse(admit(rows+[rows[0]],remaining_s=7000)['run_main'])
        self.assertFalse(admit(rows,remaining_s=10)['run_main'])
        for r in rows:r.update(training_loop_s=128.,whole_job_s=200.)
        self.assertEqual(admit(rows,remaining_s=100000)['reason'],'projected_worker_timeout')

    def test_completion_cannot_accept_missing_main_or_unpaired_result(self):
        rows=integration()
        for job in main_roster():
            row=copy.deepcopy(next(r for r in rows if r['phase']=='pilot' and (r['dataset'],r['arm'])==(job['dataset'],job['arm'])))
            row.update(job,phase='main',steps=500,counts=dict(target=500,prediction=500,model=500));rows.append(row)
        self.assertTrue(complete(rows,True))
        self.assertFalse(complete(rows[:-1],True));self.assertFalse(complete(rows,False))
        bad=copy.deepcopy(rows);bad[-1]['input_sha256']='different';self.assertFalse(complete(bad,True))
        bad=copy.deepcopy(rows);bad[-1]['status']='failed';self.assertFalse(complete(bad,True))
        from experiments.fourier_training_speed import comparisons
        reports=comparisons(rows);self.assertTrue(reports_complete(reports));self.assertFalse(reports_complete(reports[:-1]))

    def test_controller_and_validator_accept_owned_complete_work_and_reject_bad_bindings(self):
        from experiments.exp51_fourier_training_comparison import controller,validate,ENTRY
        from experiments.learning_protocol import FOUNDATION_SHA256,WARP_SHA256
        import warnings
        root=Path(__file__).resolve().parents[1]
        identity=dict(snapshot='snapshot',files={ENTRY:'wrapper'},reproducibility={},study='fourier-training-speed',runtime_profile='fourier-resolution')
        gpu=dict(name='Tesla T4',uuid='GPU-fixed')
        cases=[]
        class Parsed(Exception):pass
        def fake_profile(command,resource_path,**options):
            forwarded=command[command.index('--worker'):];captured={};previous=sys.gettrace()
            def trace(frame,event,arg):
                if event=='call' and frame.f_code.co_name=='worker' and frame.f_code.co_filename.endswith('exp50_fourier_training_speed.py'):
                    captured.update(vars(frame.f_locals['args']));raise Parsed()
                return trace
            oldargv=sys.argv
            try:
                sys.argv=['exp50']+forwarded;sys.settrace(trace)
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore');runpy.run_module('experiments.exp50_fourier_training_speed',run_name='__main__',alter_sys=True)
            except Parsed:pass
            finally:sys.settrace(previous);sys.argv=oldargv
            parsed=SimpleNamespace(**captured);folder=parsed.output;folder.mkdir()
            env=options['env'];environment_path=Path(command[command.index('--environment-receipt')+1]);steps=parsed.steps
            backend=dict(triton_slice=0,triton_warp=0,torch_slice=0,torch_warp=0);backward=dict(triton_slice_backward=0,triton_warp_backward=0)
            if parsed.arm=='fourier2':backend.update(triton_slice=1,triton_warp=1);backward.update(triton_slice_backward=1,triton_warp_backward=1)
            updates=[dict(step=i,seconds=.01,metrics={'loss':1.},image_loss_gradient_norm=1.,backend=backend,backward=backward) for i in range(1,steps+1)]
            config=dict(batch_size=16,n_total_itrs=500,n_warmup_itrs=10,n_grad_accum_itrs=1,n_samples=500,lr=.001,weight_ncc=1.,weight_geo=.01,weight_dice=0.,weight_haus=0.)
            value=dict(dataset=parsed.dataset,arm=parsed.arm,repeat=parsed.repeat,phase=parsed.phase,steps=steps,schema='DFVR-FOURIER-TRAINING-SPEED-1',seed=20261205,status='complete',identity=identity,source_archive_sha256='archive',protocol_sha256=hashlib.sha256((root/'docs/plans/2026-12-04-fourier-training-speed.md').read_bytes()).hexdigest(),gpu_uuid=gpu['uuid'],runtime_end={},foundation_sha256=FOUNDATION_SHA256,warp_sha256=WARP_SHA256[parsed.dataset],rows=updates,counts=dict(target=steps,prediction=steps,model=steps),image_to_pose_probe={'connected':True},warmup_optimizer_steps=[1.],finite=True,kept_positive=True,parameters_changed=True,config=config,imports_start={'diffdrr_files':{'render':'source'}},imports_end={'diffdrr_files':{'render':'source'}},diffdrr_source={'render':'source'},upstream_identity={'commit':'pin'},initial_model_sha256='model',initial_optimizer_sha256='optimizer',initial_scheduler_sha256='scheduler',input_sha256='input-'+str(steps),pose_contrast_sha256='poses-'+str(steps),validation_sha256='validation',setup_s=1.,training_loop_s=steps*.01+.5)
            if parsed.arm=='fourier2':value['fourier_config']=dict(blocks=[2]*3,block_res=64,pad_mult=2,spectra_real_imag_dtype='torch.float32')
            (folder/'summary.json').write_text(json.dumps(value),encoding='utf-8');(folder/'training.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in updates),encoding='utf-8')
            environment=dict(allocator='expandable_segments:True',wrapper_sha256='wrapper',study_protocol_sha256=options['protocol_sha256'],recipe_protocol_sha256=value['protocol_sha256'],environment={k:env.get(k) for k in ('PYTORCH_CUDA_ALLOC_CONF','PYTORCH_ALLOC_CONF','CUDA_VISIBLE_DEVICES')},pid=7,cache_initial=cache_inventory(env,require_empty=True))
            environment_path.write_text(json.dumps(environment),encoding='utf-8')
            end=dict(pid=7,initial_receipt_sha256=hashlib.sha256(environment_path.read_bytes()).hexdigest(),effective_allocator=dict(backend='native',expandable_segments_observed=True),cache_final=cache_inventory(env))
            environment_path.with_name(environment_path.stem+'-end.json').write_text(json.dumps(end),encoding='utf-8')
            resources=dict(status='ok',returncode=0,gpu_identity=gpu,result_sha256=hashlib.sha256((folder/'summary.json').read_bytes()).hexdigest(),protocol_sha256=options['protocol_sha256'],worker_wall_s=steps*.01+3.,observed_pids=[7])
            resource_path.write_text(json.dumps(resources),encoding='utf-8')
            cases.append((value,resources,environment,dict(dataset=parsed.dataset,arm=parsed.arm,repeat=parsed.repeat),parsed.phase,steps,root,folder,end))
            return resources
        with tempfile.TemporaryDirectory() as tmp,ExitStack() as stack:
            tmp=Path(tmp);prepared=tmp/'prepared.jsonl';prepared.write_text('{}\n',encoding='utf-8')
            args=SimpleNamespace(output=tmp/'evidence',private_root=tmp/'private',cache_root=tmp/'caches',archive=tmp/'source.tar.gz',archive_sha='archive',snapshot='snapshot',prepared=prepared,gpu_kind='T4')
            paths={ds:('python',{k:'/fixture' for k in ('--data-root','--upstream','--foundation','--warp')}) for ds in ('deepfluoro','femur')}
            for name,value in (('experiments.fourier_frequency.configure_threads',lambda:None),('experiments.native_cache_protocol.execution_identity',lambda *a:copy.deepcopy(identity)),('experiments.native_cache_protocol.verify_archive',lambda *a:None),('experiments.derivative_resolution_execution.archive_matches_identity',lambda *a:None),('experiments.fourier_training_speed.prepared_speed_commands',lambda *a:paths),('experiments.process_resources.NvmlMemory',lambda **k:SimpleNamespace(identity=gpu,close=lambda:None)),('experiments.process_resources.run_profiled',fake_profile)):
                stack.enter_context(patch(name,value))
            stack.enter_context(patch.dict(os.environ,{'PYTORCH_CUDA_ALLOC_CONF':'expandable_segments:True','PYTORCH_ALLOC_CONF':'','CUDA_VISIBLE_DEVICES':'0'}))
            controller(args)
            terminal=json.loads((args.output/'terminal.json').read_bytes());metadata=json.loads((args.output/'controller.json').read_bytes())
            self.assertEqual(terminal['status'],'complete');self.assertEqual(len(cases),12);self.assertEqual(sum(r['steps'] for r in terminal['rows'] if r['phase']=='main'),4000);self.assertTrue(reports_complete(terminal['comparisons']))
            value,resource,env,job,phase,steps,project,folder,end=cases[-1]
            for field in ('pid','wrapper_sha256','study_protocol_sha256'):
                bad=copy.deepcopy(env);bad[field]='different'
                with self.subTest(field=field),self.assertRaises((ValueError,TypeError)):validate(value,resource,bad,job,phase,steps,metadata,project,folder,end)
            bad=copy.deepcopy(resource);bad['result_sha256']='different'
            with self.assertRaises(ValueError):validate(value,bad,env,job,phase,steps,metadata,project,folder,end)
            before=set(args.output.iterdir())
            with self.assertRaises(SystemExit):controller(args)
            self.assertEqual(set(args.output.iterdir()),before)
