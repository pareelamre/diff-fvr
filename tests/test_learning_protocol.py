"""Behaviour locks for qualification and complete-pipeline execution."""
import tempfile
import json
from pathlib import Path
import unittest
from unittest.mock import patch


class LearningProtocolTests(unittest.TestCase):
    def test_training_qualification_uses_supplied_native_normalization(self):
        import torch
        from experiments.learning_protocol import native_image_loss
        target=torch.tensor([[[[1.,2.],[3.,4.]]]])
        pred=target+1
        loss=native_image_loss(lambda a,b:(a-b).square().flatten(1).mean(1),lambda x:x*3+5,pred,target)
        self.assertAlmostEqual(float(loss),-8.)

    def test_foundation_and_warp_rejected_before_decode(self):
        from experiments.learning_protocol import safe_foundation_checkpoint,verify_warp
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'wrong';path.write_bytes(b'wrong input')
            with self.assertRaisesRegex(ValueError,'foundation identity'):
                safe_foundation_checkpoint(path,Path(tmp)/'safe.pt')
            with self.assertRaisesRegex(ValueError,'warp identity'):verify_warp(path,'femur')
            self.assertFalse((Path(tmp)/'safe.pt').exists())

    def test_source_archive_rejects_escape_and_links_and_allows_directories(self):
        import io,tarfile
        from experiments.learning_protocol import extract_source
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);archive=p/'source.tar'
            for name,kind,valid in [('folder',tarfile.DIRTYPE,True),('../escape',tarfile.REGTYPE,False),('link',tarfile.SYMTYPE,False)]:
                with tarfile.open(archive,'w') as stream:
                    member=tarfile.TarInfo(name);member.type=kind
                    if kind==tarfile.SYMTYPE:member.linkname='/tmp/elsewhere'
                    stream.addfile(member,io.BytesIO())
                if valid:extract_source(archive,p/'root')
                else:
                    with self.assertRaises(ValueError):extract_source(archive,p/'root')
            self.assertTrue((p/'root/folder').is_dir());self.assertFalse((p/'escape').exists())

    def test_pinned_export_uses_git_object_not_modified_worktree(self):
        import io,tarfile,sys,types
        from experiments import learning_protocol as protocol
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);(p/'src/xvr').mkdir(parents=True)
            (p/'src/xvr/__init__.py').write_text('UNTRUSTED=1')
            data=b'PINNED=1';raw=io.BytesIO()
            with tarfile.open(fileobj=raw,mode='w') as archive:
                member=tarfile.TarInfo('src/xvr/__init__.py');member.size=len(data)
                archive.addfile(member,io.BytesIO(data))
            with patch.object(protocol.subprocess,'check_output',side_effect=[protocol.XVR_REVISION,'',raw.getvalue()]):
                identity=protocol.use_upstream(p)
            exported=Path(identity['export_root'])/'src/xvr/__init__.py'
            self.assertEqual(exported.read_bytes(),data)
            fake=types.ModuleType('xvr');fake.__file__=str(p/'src/xvr/__init__.py')
            with patch.dict(sys.modules,{'xvr':fake}):
                with self.assertRaisesRegex(ValueError,'outside pinned export'):protocol.verify_upstream_modules(identity)
            sys.path.remove(str(Path(identity['export_root'])/'src'))

    def test_timeout_reaps_owned_process(self):
        import subprocess,sys
        from experiments.learning_protocol import wait_owned_process
        process=subprocess.Popen([sys.executable,'-c','import time; time.sleep(20)'])
        with self.assertRaises(subprocess.TimeoutExpired):wait_owned_process(process,.1)
        self.assertIsNotNone(process.poll())

    def test_nonfinite_writer_leaves_no_partial_file(self):
        from experiments.learning_protocol import write_new
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'result.json'
            with self.assertRaises(ValueError):write_new(path,dict(value=float('nan')))
            self.assertFalse(path.exists())

    def test_nonfinite_stage_result_does_not_prevent_later_stage(self):
        from experiments.learning_protocol import run_stages
        with tempfile.TemporaryDirectory() as tmp:
            rows=run_stages([('bad',lambda:dict(value=float('nan'))),('good',lambda:dict(value=1))],Path(tmp))
            self.assertEqual([r['status'] for r in rows],['failed','complete'])

    def test_all_failed_refinements_are_not_a_complete_pipeline(self):
        from experiments.learning_protocol import pipeline_status
        self.assertEqual(pipeline_status([dict(status='complete')],[dict(status='failed')],1),'incomplete')
        self.assertEqual(pipeline_status([dict(status='complete')],[dict(status='ok')],2),'incomplete')
        self.assertEqual(pipeline_status([dict(status='complete')],[dict(status='ok')],1),'complete')

    def test_wrong_mask_rejected_before_decode(self):
        from experiments.learning_protocol import verify_mask
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'mask.nii.gz';p.write_bytes(b'wrong subject')
            with self.assertRaisesRegex(ValueError,'mask identity'):
                verify_mask(p,'femur',Path(tmp)/'missing-volume')

    def test_native_target_recorded_and_only_gradient_prediction_replaced(self):
        import torch
        from experiments.learning_protocol import NativeRenderAdapter
        image=torch.ones(1,1,2,2);keep=torch.tensor([True]);pose=type('Pose',(),dict(matrix=torch.eye(4)[None]))()
        original=lambda *args:(image,image.bool(),keep)
        replacement=lambda mat,contrast:image*2
        adapter=NativeRenderAdapter(original,replacement,lambda:2.5)
        with torch.no_grad():target=adapter(image,None,pose,pose)[0]
        pred=adapter(image,None,pose,pose)[0]
        self.assertTrue(torch.equal(target,image));self.assertTrue(torch.equal(pred,image*2))
        self.assertEqual(len(adapter.stream),1)
        with self.assertRaises(ValueError):adapter(image,image,pose,pose)

    def test_paired_renderer_uses_identical_targets_despite_roundoff(self):
        import torch
        from experiments.learning_protocol import NativeRenderAdapter
        image=torch.ones(1,1,2,2);keep=torch.tensor([True]);pose=type('Pose',(),dict(matrix=torch.eye(4)[None]))()
        native=NativeRenderAdapter(lambda *args:(image,image.bool(),keep),None,lambda:2.5,retain_samples=True)
        paired=NativeRenderAdapter(lambda *args:(image+1e-7,image.bool(),keep),None,lambda:2.5,reference=native.samples)
        with torch.no_grad():
            a=native(image,None,pose,pose)[0];b=paired(image,None,pose,pose)[0]
        self.assertTrue(torch.equal(a,b));self.assertEqual(native.stream,paired.stream)

    def test_native_training_camera_has_explicit_convention(self):
        from experiments.learning_protocol import make_training_drr
        with patch('diffdrr.drr.DRR') as constructor:
            make_training_drr('subject',dict(sdd=1020.,height=128,delx=2.))
        self.assertFalse(constructor.call_args.kwargs['reverse_x_axis'])
        self.assertEqual(constructor.call_args.kwargs['renderer'],'trilinear')

    def test_roster_missing_view_cannot_change_denominator(self):
        from experiments.learning_protocol import require_views
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);(p/'000.pt').touch();(p/'000.dcm').touch();(p/'001.pt').touch()
            with self.assertRaises(FileNotFoundError):
                require_views(p,['000','001'])
            with self.assertRaises(ValueError):
                require_views(p,['000','000'])

    def test_adverse_gradient_does_not_qualify(self):
        from experiments.learning_protocol import qualifies
        rows=[dict(rotation_cosine=-.53,translation_cosine=.64,finite=True)]*6
        self.assertFalse(qualifies(rows))
        self.assertTrue(qualifies([dict(rotation_cosine=.95,translation_cosine=.9,finite=True)]*6))
        self.assertFalse(qualifies([]))

    def test_catalog_corruption_is_rejected_before_data_access(self):
        from experiments.learning_protocol import verify_development_inputs
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'catalog.json';p.write_text('{}')
            with self.assertRaisesRegex(ValueError,'pinned catalog'):
                verify_development_inputs(Path(tmp)/'absent','femur','subject01',['04'],catalog=p)

    def test_independent_stage_failure_is_retained_and_later_stage_runs(self):
        from experiments.learning_protocol import run_stages
        with tempfile.TemporaryDirectory() as tmp:
            calls=[]
            def failure():raise RuntimeError('recorded failure')
            def success():calls.append(1);return dict(ok=True)
            rows=run_stages([('bad',failure),('good',success)],Path(tmp))
            self.assertEqual([r['status'] for r in rows],['failed','complete'])
            self.assertEqual(calls,[1])
            self.assertTrue((Path(tmp)/'stages.jsonl').is_file())


if __name__=='__main__':unittest.main()
