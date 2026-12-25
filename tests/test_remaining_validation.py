"""Frozen learned starts, native pyramid ablation and derivative controls.

covers: R1, R2, R3
"""
import copy
import json
from pathlib import Path
import tempfile
import unittest


class RemainingValidationTests(unittest.TestCase):
    def test_native_recipes_and_matched_fixed_pyramid(self):
        from experiments.validation_protocol import registration_recipe
        for ds, levels, iterations, crop in [('deepfluoro', [24, 12, 6], [500]*3, 100),
                                              ('femur', [16, 8, 4], [500, 250, 100], 20)]:
            native = registration_recipe(ds, 'native', 'subject01')
            fixed = registration_recipe(ds, 'fixed-pyramid', 'subject01')
            self.assertEqual(native['scales'], levels)
            self.assertEqual(native['n_itrs'], iterations)
            self.assertEqual(native['crop'], crop)
            self.assertEqual(fixed['scales'], [levels[-1]]*3)
            self.assertEqual({k:v for k,v in native.items() if k != 'scales'},
                             {k:v for k,v in fixed.items() if k != 'scales'})
        with self.assertRaises(ValueError):
            registration_recipe('ljubljana', 'native', 'subject01')
        with self.assertRaises(ValueError):
            registration_recipe('femur', 'anything', 'subject01')

    def test_pilot_is_exact_subset_of_complete_attempt_roster(self):
        from experiments.validation_protocol import attempt_roster
        full = attempt_roster(False)
        pilot = attempt_roster(True)
        self.assertEqual(len(full), 32)
        self.assertEqual(len(pilot), 4)
        self.assertEqual(len({r['id'] for r in full}), 32)
        self.assertTrue(all(r in full for r in pilot))
        self.assertTrue(all(r['initializer_arm'] == 'native_ncc_geo' for r in pilot))

    def test_saved_pose_selector_never_uses_reference_matrix(self):
        from experiments.validation_protocol import select_initial_pose
        initial = [[[1.,0.,0.,7.],[0.,1.,0.,8.],[0.,0.,1.,9.],[0.,0.,0.,1.]]]
        reference = [[[1.,0.,0.,0.],[0.,1.,0.,0.],[0.,0.,1.,0.],[0.,0.,0.,1.]]]
        rows = [dict(view='000', initial_matrix=initial, ground_truth_matrix=reference)]
        self.assertEqual(select_initial_pose(rows, '000'), initial)
        with self.assertRaises(ValueError):
            select_initial_pose(rows, '001')
        with self.assertRaises(ValueError):
            select_initial_pose(rows + rows, '000')
        bad = copy.deepcopy(rows)
        bad[0]['initial_matrix'][0][3][0] = 2.
        with self.assertRaises(ValueError):
            select_initial_pose(bad, '000')
        bad = copy.deepcopy(rows)
        bad[0]['initial_matrix'][0][0][0] = float('nan')
        with self.assertRaises(ValueError):
            select_initial_pose(bad, '000')

    def test_fd_sweep_on_smooth_synthetic_renderer(self):
        import torch
        from experiments.validation_protocol import derivative_sweep
        base = torch.eye(4)[None]
        target = torch.tensor([.1])
        weights = torch.arange(1., 17.).reshape(1,4,4)
        render = lambda m: (m * weights).sum().reshape(1)
        loss = lambda pred, target: ((pred-target)**2).mean()
        rows = derivative_sweep(render, base, target, loss, steps=[(.002, .2), (.004, .4)])
        self.assertEqual(len(rows), 2)
        for row in rows:
            self.assertGreater(row['cosine_similarity'], .999)
            self.assertLess(row['max_relative_error'], .02)
            self.assertEqual(len(row['grad_finite_diff']), 6)
        self.assertIsNone(rows[0]['fd_relative_change_from_previous'])
        self.assertIsNotNone(rows[1]['fd_relative_change_from_previous'])

    def test_cloud_phase_jobs_partition_the_exact_roster(self):
        from experiments.colab_remaining_validation import build_jobs
        prepared = [dict(stage=d, result=dict(command=['python','-m','experiments.exp39_qualified_pipeline',
                    '--dataset',d,'--data-root','/data','--upstream','/upstream',
                    '--mask',f'/{d}-mask.nii.gz','--output','/unused','--steps','8']))
                    for d in ('deepfluoro','femur')]
        pilot = build_jobs(prepared, 'pilot', Path('/results'))
        remainder = build_jobs(prepared, 'remainder', Path('/results'))
        self.assertEqual(len(pilot), 4)
        self.assertEqual(len(remainder), 28)
        self.assertEqual(len({j['id'] for j in pilot+remainder}), 32)
        self.assertTrue(all('experiments.exp43_native_registration' in j['command'] for j in pilot+remainder))
        self.assertEqual(len(build_jobs(prepared, 'derivatives', Path('/results'))), 2)

    def test_real_saved_bundle_is_exact_and_reference_pose_is_separate(self):
        from experiments.validation_protocol import load_starts, select_initial_pose
        bundle, freeze = load_starts()
        self.assertEqual(freeze['registration_attempts'], 32)
        for dataset, arms in bundle['datasets'].items():
            for rows in arms.values():
                for row in rows:
                    self.assertEqual(select_initial_pose(rows, row['view']), row['initial_matrix'])
                    self.assertNotIn('ground_truth_matrix', row)

    def test_bad_metadata_types_fail_as_value_errors(self):
        from experiments.validation_protocol import select_initial_pose
        for rows in (None, {}, [None], [7], ['invalid']):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                select_initial_pose(rows, '000')

    def test_prepared_commands_reject_missing_duplicate_or_unknown_flags(self):
        from experiments.validation_protocol import prepared_commands
        good = [dict(stage=d, result=dict(command=['python','-m','experiments.exp39_qualified_pipeline',
                '--dataset',d,'--data-root','/data','--upstream','/upstream','--mask','/mask',
                '--output','/unused','--steps','8'])) for d in ('deepfluoro','femur')]
        self.assertEqual(set(prepared_commands(good)), {'deepfluoro','femur'})
        for bad in (good[:1], good+[good[0]], copy.deepcopy(good)):
            if len(bad)==2:
                bad[0]['result']['command'] += ['--mask','/other']
            with self.assertRaises(ValueError):
                prepared_commands(bad)

    def test_probe_failure_is_terminal_and_does_not_stop_later_probe(self):
        from experiments.validation_protocol import capture_probe
        first = capture_probe({'id':'a'}, lambda: 1/0)
        second = capture_probe({'id':'b'}, lambda: {'status':'complete','value':2})
        self.assertEqual(first['status'],'failed')
        self.assertIn('ZeroDivisionError',first['error'])
        self.assertEqual(second['value'],2)

    def test_derivative_terminal_validates_every_identity(self):
        from experiments.validation_protocol import derivative_roster, validate_result
        rows = [dict(r,status='complete',alignment={'rotation_cosine':1.,'translation_cosine':1.},
                     sweep=[{}]*5) for r in derivative_roster()]
        good = dict(schema='DFVR-DERIVATIVE-CONTROL-1',dataset='femur',status='complete',rows=rows)
        validate_result({'id':'derivatives-femur','dataset':'femur'},good,derivatives=True)
        for mutation in ('missing','duplicate','wrong_dataset','empty'):
            bad=copy.deepcopy(good)
            if mutation=='missing':bad['rows'].pop()
            if mutation=='duplicate':bad['rows'][-1]=bad['rows'][0]
            if mutation=='wrong_dataset':bad['dataset']='deepfluoro'
            if mutation=='empty':bad={}
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                validate_result({'id':'derivatives-femur','dataset':'femur'},bad,derivatives=True)

    def test_effective_pose_is_checked_before_optimization(self):
        import torch
        from experiments.exp43_native_registration import check_effective_pose
        requested=torch.eye(4)[None]
        check_effective_pose(requested,requested+torch.zeros_like(requested))
        bad=requested.clone();bad[0,0,3]=1
        with self.assertRaises(ValueError):check_effective_pose(requested,bad)

    def test_remainder_requires_hash_bound_identity_matched_pilot(self):
        from experiments.validation_protocol import attempt_roster, continuation_ids, canonical_sha
        pilot=dict(attempts=[dict(r,status='complete',wall_s=1) for r in attempt_roster(True)])
        identity=dict(source_commit='abc',source_archive_sha256='def',freeze_canonical_sha256='ghi')
        decision=dict(identity=identity,pilot_terminal_sha256=canonical_sha(pilot),
                      approved_attempts=[attempt_roster()[-1]['id']])
        self.assertEqual(continuation_ids(pilot,decision,identity),decision['approved_attempts'])
        for change in ('hash','identity','pilot','duplicate'):
            bad=copy.deepcopy(decision);terminal=copy.deepcopy(pilot)
            if change=='hash':bad['pilot_terminal_sha256']='bad'
            if change=='identity':bad['identity']['source_commit']='other'
            if change=='pilot':terminal['attempts'].pop()
            if change=='duplicate':bad['approved_attempts']*=2
            with self.subTest(change=change), self.assertRaises(ValueError):
                continuation_ids(terminal,bad,identity)

    def test_controller_reconciles_job_setup_failure_and_wrong_result(self):
        from experiments.colab_remaining_validation import execute_jobs
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);jobs=[]
            for name in ('blocked','wrong'):
                folder=root/name
                jobs.append(dict(id=name,dataset='femur',folder=folder,result=folder/'result.json',
                                 command=['not-executed'],approved=True))
            (root/'blocked').write_text('conflicts with job folder')
            def runner(command,resource,**kwargs):
                kwargs['result_path'].write_text('{}')
                return dict(status='ok',returncode=0)
            terminal=execute_jobs(jobs,root,'derivatives','freeze',runner,budget_s=2)
            self.assertEqual([r['status'] for r in terminal['attempts']],['failed','failed'])
            self.assertEqual(len(json.loads((root/'terminal.json').read_text())['attempts']),2)

    def test_controller_caps_timeout_at_remaining_budget(self):
        from experiments.colab_remaining_validation import execute_jobs
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            job=dict(id='a',dataset='femur',folder=root/'a',result=root/'a/result.json',
                     command=['not-executed'],approved=True)
            def runner(*args,**kwargs):
                self.assertGreater(kwargs['timeout_s'],0)
                self.assertLessEqual(kwargs['timeout_s'],.1)
                raise TimeoutError('synthetic timeout')
            result=execute_jobs([job],root,'derivatives','freeze',runner,budget_s=.1)
            self.assertEqual(result['attempts'][0]['status'],'failed')

    def test_source_binding_rejects_foreign_tree_and_archive(self):
        import hashlib
        import subprocess
        from unittest.mock import patch
        from experiments.colab_remaining_validation import verify_source
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);archive=root/'source.tar.gz';archive.write_bytes(b'fixture')
            commands=[['git','init','-q'],['git','-c','user.name=Test','-c','user.email=test@example.invalid',
                                            'commit','--allow-empty','-qm','fixture']]
            for cmd in commands:
                subprocess.run(cmd,cwd=root,check=True)
            archive.rename(root/'.git/source.tar.gz');archive=root/'.git/source.tar.gz'
            commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True).strip()
            with self.assertRaises(ValueError):
                verify_source(root,commit,archive,hashlib.sha256(b'fixture').hexdigest())
            from types import SimpleNamespace
            with patch('experiments.colab_remaining_validation.ROOT',root),patch('experiments.colab_remaining_validation.sys',SimpleNamespace(modules={})):
                with self.assertRaises(ValueError):verify_source(root,commit,archive,'wrong')
                self.assertEqual(verify_source(root,commit,archive,hashlib.sha256(b'fixture').hexdigest()),commit)

    def test_stage_counter_preserves_repeated_scale_stages(self):
        from experiments.exp43_native_registration import observe_stages
        class Optimizer:
            def register_step_post_hook(self,hook):self.hook=hook
            def step(self):self.hook(self,(),{})
        class Register:
            def _setup_stage(self,*unused):return Optimizer(),'scheduler','transform'
        reg=Register();counts=[0,0,0];observe_stages(reg,counts)
        for stage,n in enumerate((2,3,1)):
            optimizer,_,_=reg._setup_stage(None,None,stage,10,False)
            for _ in range(n):optimizer.step()
        self.assertEqual(counts,[2,3,1])

    def test_private_figure_cannot_write_into_public_assets(self):
        from experiments.make_embc2027_submission_figures import make_fig1_example, OUT
        with self.assertRaises(ValueError):
            make_fig1_example(Path('/nonexistent-input'),OUT)

    def test_bundle_and_freeze_cannot_be_changed_together(self):
        from unittest.mock import patch
        import experiments.validation_protocol as protocol
        bundle,freeze=protocol.load_starts()
        bundle['datasets']['femur']['native_ncc_geo'][0]['initial_mtre_mm'] += 1
        freeze['initializations_canonical_sha256']=protocol.canonical_sha(bundle)
        with tempfile.TemporaryDirectory() as tmp:
            b=Path(tmp)/'bundle.json';f=Path(tmp)/'freeze.json'
            b.write_text(json.dumps(bundle));f.write_text(json.dumps(freeze))
            with patch.object(protocol,'BUNDLE',b),patch.object(protocol,'FREEZE',f),self.assertRaises(ValueError):
                protocol.load_starts()

    def test_derivative_setup_failure_retains_all_45_probes(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        from experiments.exp42_derivative_controls import run
        with tempfile.TemporaryDirectory() as tmp:
            args=SimpleNamespace(dataset='femur',data_root=Path(tmp),upstream=Path(tmp),
                                 output=Path(tmp)/'result.json')
            with patch('experiments.learning_protocol.use_upstream',side_effect=ValueError('bad source')):
                with self.assertRaises(RuntimeError):run(args)
            result=json.loads(args.output.read_text())
            self.assertEqual(len(result['rows']),45)
            self.assertTrue(all(r['status']=='setup_failed' for r in result['rows']))
            self.assertEqual(result['effective_generator_seed'],20261202+77777)

    def test_default_figures_do_not_auto_load_acquired_stages(self):
        from unittest.mock import patch
        import experiments.make_embc2027_submission_figures as figures
        with patch('sys.argv',['figures']),patch.object(figures,'render_phantom_panels',return_value={}),\
                patch.object(figures,'make_fig1') as synthetic,patch.object(figures,'make_fig1_example') as real,\
                patch.object(figures,'load_transfer',return_value={}),patch.object(figures,'make_fig2'),\
                patch.object(figures,'make_fig3'):
            figures.main()
            synthetic.assert_called_once()
            real.assert_not_called()

    def test_backend_observer_does_not_retain_render_arguments(self):
        import gc
        import weakref
        import torch
        from contextlib import ExitStack
        from unittest.mock import patch
        from src.fvr import triton_slice
        from experiments.exp42_derivative_controls import observe_backend
        with patch.object(triton_slice,'fourier_slice_3d_torch',new=lambda tensor:None):
            with ExitStack() as stack:
                counters=observe_backend(stack)
                tensor=torch.ones(4);reference=weakref.ref(tensor)
                triton_slice.fourier_slice_3d_torch(tensor)
                del tensor
                gc.collect()
                self.assertIsNone(reference(),'Dispatch observation must not retain spectrum tensors')
                self.assertEqual(counters['torch_slice'],1)

    def test_tradeoff_summary_uses_paired_case_costs_and_all_starts(self):
        from experiments.make_embc2027_submission_figures import tradeoff_points
        cohort=dict(rows={'full':[('bounded',1.),('wide',3.)],
                          'hybrid':[('bounded',1.),('wide',1.5)],
                          'raw':[('bounded',4.),('wide',5.)]},
                    method_wall_ratio={'full':[1.,1.],'hybrid':[2.,6.],'raw':[4.,12.]})
        points=tradeoff_points(cohort)
        self.assertEqual(points['hybrid']['speedup'],4.)
        self.assertEqual(points['hybrid']['speedup_range'],[2.,6.])
        self.assertEqual(points['hybrid']['below'],2)
        self.assertEqual(points['hybrid']['total'],2)
        self.assertEqual(points['full']['capture_percent'],50.)
        self.assertEqual(points['raw']['capture_percent'],0.)
        cohort['rows']['raw'][0]=('bounded',None)
        with self.assertRaises(ValueError):tradeoff_points(cohort)


if __name__ == '__main__':
    unittest.main()
