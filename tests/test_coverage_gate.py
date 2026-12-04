"""Review regressions for frozen acquired-image execution."""
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from experiments.coverage import digest


class CoverageGateTests(unittest.TestCase):
    def test_submitted_j34_protocol_is_unchanged(self):
        from experiments.journal_protocol import PROTOCOL,protocol_hash
        # Verified against a frozen worker inside complete-numeric-records.tar.gz.
        self.assertEqual(protocol_hash(PROTOCOL),'b75cf9ad192a55c67a62567c78b5e5c56dab411a4c6f87e1dd035eb6b5db8f80')
        self.assertEqual(len(PROTOCOL['methods']),6)
        self.assertNotIn('Random-nanodrr-K4-FP32',PROTOCOL['methods'])

    def test_forged_acquisition_manifest_is_rejected_before_target_access(self):
        import sys
        from experiments.exp35_coverage import main
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'fake.json';path.write_text('{}')
            argv=['coverage','--roster',str(path),'--hashes',str(path),'--catalog',str(path),
                '--data-root',str(Path(tmp)/'absent'),'--output',str(Path(tmp)/'output'),'--case-id','fake','--diagnostic']
            with patch.object(sys,'argv',argv),self.assertRaisesRegex(ValueError,'reviewed pinned source'):
                main()
            self.assertFalse((Path(tmp)/'output').exists())

    def test_valid_external_freeze_binds_protocol_code_and_inputs(self):
        from experiments.coverage_validation import check_external_freeze
        case=dict(id='femur_subject02_06-17',split='untouched_external_specimen')
        identity=dict(git_status='',git_commit='frozen',code_sha256={'source.py':'a'*64})
        inputs={'roster':'b'*64};protocols={case['id']:'c'*64}
        freeze=dict(git_commit='frozen',code_sha256=identity['code_sha256'],inputs_sha256=inputs,protocols=protocols,
            qualification=dict(status='qualified_full_gpu_pilot',case_id='femur_subject01_04-19',pilot_summary_sha256='d'*64,canonical_min_ncc=.99))
        check_external_freeze([case],False,freeze,identity,inputs,protocols)
        for change in [dict(protocols={}),dict(inputs_sha256={}),dict(code_sha256={})]:
            with self.assertRaises(ValueError):
                check_external_freeze([case],False,dict(freeze,**change),identity,inputs,protocols)

    def test_snapshot_is_independent_of_later_shared_input_changes(self):
        from experiments.coverage_validation import snapshot_case
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/'source';private=Path(tmp)/'private'
            case=dict(dataset='femur',subject='subject01',views=['04','19'],cameras={})
            hashes={};files=['volume.nii.gz','fiducials.pt']+[f'xrays/{v}.{ext}' for v in case['views'] for ext in ['pt','dcm']]
            for name in files:
                relative=f'femur/subject01/{name}';p=root/relative;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(name.encode())
                hashes[relative]=digest(p)
                if name.endswith('.pt') and name.startswith('xrays/'):
                    case['cameras'][Path(name).stem]=dict(sha256=digest(p))
            with patch('experiments.coverage_validation.check_decode_bounds'):
                snapshot_case(case,root,private,hashes)
            (root/'femur/subject01/volume.nii.gz').write_bytes(b'changed later')
            self.assertEqual((private/'femur/subject01/volume.nii.gz').read_bytes(),b'volume.nii.gz')

    def fixture(self, output, diagnostic=True):
        from experiments.exp35_coverage import METHODS,coverage_protocol
        from experiments.journal_protocol import protocol_hash
        import numpy as np
        case=dict(id='femur_subject01_04-19',dataset='femur',subject='subject01',views=['04','19'],
            seed=42,split='adapter_development',angle_deg=89.)
        folder=output/case['id'];folder.mkdir()
        protocol=coverage_protocol(case,diagnostic);ph=protocol_hash(protocol)
        source={'volume.nii.gz':'a'*64,'xrays/04.pt':'c'*64};identity={'git_commit':'fixture'}
        (folder/'protocol.json').write_text(json.dumps(dict(sha256=ph,source_sha256=source,code_identity=identity)))
        for method in METHODS:
            rows=[]
            for ti,tier in enumerate(protocol['tiers']):
                for ii in range(protocol['inits_per_tier']):
                    seed=case['seed']+9000+100+ti*20+ii
                    indices=np.random.default_rng(seed).choice(protocol['candidates'],size=protocol['survivors'],replace=False).tolist()
                    rows.append(dict(tier=tier[0],init_idx=ii+1,status='ok',method=method,case_id=case['id'],
                        dataset='femur',subject='subject01',pair='04+19',split=case['split'],protocol_sha256=ph,
                        initial_delta=[[0.]*6],candidate_sha256='b'*64,final_mtre_mm=1.,reg_time_s=.1,setup_s=2.,warmup_s=3.,
                        random_candidate_indices=indices if method=='Random-nanodrr-K4-FP32' else None))
            path=folder/f'{case["id"]}_{method}.json'
            path.write_text(json.dumps(dict(rows=rows,protocol_sha256=ph,source_sha256=source,code_identity=identity)))
            profile=dict(protocol_sha256=ph,result_sha256=digest(path),status='ok',returncode=0,samples=10,
                requested_interval_s=.02,max_allowed_gap_s=.5,max_sample_gap_s=.03,
                worker_wall_s=10,peak_tree_rss_bytes=100,gpu_required=not diagnostic,
                peak_process_gpu_bytes=None if diagnostic else 1000,gpu_identity=None if diagnostic else dict(uuid='GPU-fixture'))
            (folder/f'{method}.resources.json').write_text(json.dumps(profile))
        return case

    def test_summary_accepts_complete_bound_workers(self):
        from experiments.exp35_coverage import summarize
        with tempfile.TemporaryDirectory() as tmp:
            output=Path(tmp);case=self.fixture(output)
            result=summarize(output,[case],True)
            self.assertEqual(result['status'],'complete')
            self.assertTrue(all(d['below_2mm']==1 for d in result['cases'][0]['methods'].values()))

    def test_summary_recognizes_portable_source_keys_without_changing_hashes(self):
        from experiments.exp35_coverage import summarize,METHODS
        with tempfile.TemporaryDirectory() as tmp:
            output=Path(tmp);case=self.fixture(output);folder=output/case['id'];method=METHODS[0]
            path=folder/f'{case["id"]}_{method}.json';data=json.loads(path.read_text())
            data['source_sha256']={k.replace('/','\\'):v for k,v in data['source_sha256'].items()}
            path.write_text(json.dumps(data));resource=folder/f'{method}.resources.json';profile=json.loads(resource.read_text());profile['result_sha256']=digest(path);resource.write_text(json.dumps(profile))
            self.assertEqual(summarize(output,[case],True)['status'],'complete')

    def test_summary_rejects_misattribution_pool_and_random_control_changes(self):
        from experiments.exp35_coverage import summarize,METHODS
        for changed in [dict(method='wrong'),dict(candidate_sha256='c'*64),dict(random_candidate_indices=[0,0,1,2])]:
            with self.subTest(changed=changed),tempfile.TemporaryDirectory() as tmp:
                output=Path(tmp);case=self.fixture(output);folder=output/case['id'];method=METHODS[2]
                path=folder/f'{case["id"]}_{method}.json';data=json.loads(path.read_text());data['rows'][0].update(changed);path.write_text(json.dumps(data))
                resource=folder/f'{method}.resources.json';profile=json.loads(resource.read_text());profile['result_sha256']=digest(path);resource.write_text(json.dumps(profile))
                result=summarize(output,[case],True)
                self.assertEqual(result['status'],'incomplete')
                self.assertIsNone(result['cases'][0]['methods'][method]['below_2mm'])

    def test_full_summary_requires_physical_gpu_telemetry(self):
        from experiments.exp35_coverage import summarize,METHODS
        with tempfile.TemporaryDirectory() as tmp:
            output=Path(tmp);case=self.fixture(output,False)
            path=output/case['id']/f'{METHODS[0]}.resources.json';profile=json.loads(path.read_text());profile.update(gpu_identity=None,peak_process_gpu_bytes=None);path.write_text(json.dumps(profile))
            self.assertEqual(summarize(output,[case],False)['status'],'incomplete')

    def test_malformed_resource_container_does_not_prevent_attempt_accounting(self):
        from experiments.exp35_coverage import summarize,METHODS
        with tempfile.TemporaryDirectory() as tmp:
            output=Path(tmp);case=self.fixture(output)
            (output/case['id']/f'{METHODS[0]}.resources.json').write_text('[]')
            result=summarize(output,[case],True)
            self.assertEqual(result['status'],'incomplete')
            self.assertEqual(len(result['cases'][0]['methods']),3)

    def test_concurrent_acquisition_publishes_verified_bytes_without_replacement(self):
        from experiments.prepare_coverage import fetch
        from concurrent.futures import ThreadPoolExecutor
        import threading
        with tempfile.TemporaryDirectory() as tmp:
            source=Path(tmp)/'source';source.write_bytes(b'public fixture')
            root=Path(tmp)/'data';barrier=threading.Barrier(2)
            entry=dict(path='femur/LICENSE',size=source.stat().st_size,sha256=digest(source),blob_id=None)
            def download(*args,**kwargs):
                barrier.wait(timeout=5)
                return str(source)
            with patch('experiments.prepare_coverage.hf_hub_download',side_effect=download):
                with ThreadPoolExecutor(max_workers=2) as pool:list(pool.map(lambda _:fetch(entry,root),range(2)))
            self.assertEqual((root/'femur/LICENSE').read_bytes(),source.read_bytes())
            self.assertEqual(list((root/'femur').glob('.coverage-*')),[])

    def test_summary_retains_partial_trials_and_handles_empty_result(self):
        from experiments.exp35_coverage import summarize,METHODS
        case=dict(id='femur_subject01_04-19',dataset='femur',subject='subject01',views=['04','19'],
            seed=42,split='adapter_development',angle_deg=89.)
        with tempfile.TemporaryDirectory() as tmp:
            output=Path(tmp);folder=output/case['id'];folder.mkdir()
            method=METHODS[0]
            (folder/f'{case["id"]}_{method}.trials.jsonl').write_text(json.dumps(dict(tier='bounded',init_idx=1,status='ok'))+'\n')
            (folder/f'{case["id"]}_{METHODS[1]}.json').write_text('{"rows": []}')
            result=summarize(output,[case],True)
            self.assertEqual(result['status'],'incomplete')
            self.assertEqual(result['cases'][0]['methods'][method]['completed_trials'],1)
            self.assertEqual(result['cases'][0]['methods'][METHODS[1]]['completed_trials'],0)
            self.assertEqual(result['invalid_or_missing_workers'],3)

    def test_worker_must_wait_for_profiler_release(self):
        from experiments.coverage_validation import require_release
        for gated,stream in [(False,io.BytesIO(b'1')),(True,io.BytesIO(b''))]:
            with self.assertRaises(RuntimeError):
                require_release(True,gated,stream)
        require_release(True,True,io.BytesIO(b'1'))
        require_release(False,False,io.BytesIO())

    def test_duplicate_attempt_cannot_append_to_previous_evidence(self):
        from experiments.coverage_validation import reserve_attempt
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            reserve_attempt(folder,'case','method')
            journal=folder/'case_method.trials.jsonl'
            journal.write_text('preserved\n')
            with self.assertRaises(FileExistsError):
                reserve_attempt(folder,'case','method')
            self.assertEqual(journal.read_text(),'preserved\n')

    def test_symlink_escape_is_rejected(self):
        from experiments.coverage import safe_path
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/'root';root.mkdir()
            outside=Path(tmp)/'outside';outside.write_text('outside')
            try:
                (root/'link').symlink_to(outside)
            except OSError as exc:
                self.skipTest(f'OS does not permit symlink creation: {exc}')
            with self.assertRaises(ValueError):
                safe_path(root,'link')

    def test_same_size_non_lfs_corruption_is_rejected(self):
        from experiments.prepare_coverage import fetch
        import hashlib
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'femur').mkdir()
            (root/'femur/LICENSE').write_bytes(b'bad')
            entry=dict(path='femur/LICENSE',size=3,sha256=None,
                blob_id=hashlib.sha1(b'blob 3\0yes').hexdigest())
            with self.assertRaises(ValueError):
                fetch(entry,root)

    def test_bone_inventory_cannot_select_unlisted_local_camera(self):
        from experiments.prepare_coverage import camera_inventory
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);(folder/'xrays').mkdir()
            (folder/'xrays/999.pt').write_bytes(b'not in verified catalog')
            cameras,inventory=camera_inventory('femur','subject01',folder,verified_names=[])
            self.assertEqual(cameras,{})
            self.assertEqual(inventory['n_views'],0)

    def test_external_diagnostic_and_unfrozen_execution_are_rejected(self):
        from experiments.coverage_validation import check_external_freeze
        case=dict(id='femur_subject02_06-17',split='untouched_external_specimen')
        for diagnostic in [True,False]:
            with self.assertRaises(ValueError):
                check_external_freeze([case],diagnostic,None,{}, {},{})

    def test_wrong_dataset_split_is_rejected(self):
        from experiments.exp35_coverage import validate_case
        case=dict(id='femur_subject02_06-17',dataset='femur',subject='subject02',views=['06','17'],
            seed=42,split='adapter_development',angle_deg=89.)
        with self.assertRaises(ValueError):
            validate_case(case)

    def test_already_linearized_femur_cannot_use_legacy_raw_intensity_adapter(self):
        from experiments.exp35_coverage import validate_case, coverage_protocol
        from experiments.journal_protocol import protocol_hash
        case=dict(id='femur_subject04_08-21',dataset='femur',subject='subject04',views=['08','21'],
            seed=42,split='untouched_external_specimen',angle_deg=89.)
        with self.assertRaisesRegex(ValueError,'linearized'):
            validate_case(case)
        # Prospective linearized amendment explicitly qualifies femur/subject04 and changes protocol hash
        validate_case(case, intensity_adapter='prospective_linearized')
        p_leg = coverage_protocol(case, False, intensity_adapter='legacy_negated_raw')
        p_lin = coverage_protocol(case, False, intensity_adapter='prospective_linearized')
        self.assertEqual(p_lin.get('intensity_adapter'), 'prospective_linearized')
        self.assertIn('LINEARIZED-AMENDMENT', p_lin['id'])
        self.assertNotEqual(protocol_hash(p_leg), protocol_hash(p_lin))
        # Prospective linearized adapter must be rejected on non-linearized specimens
        other=dict(id='femur_subject02_06-17',dataset='femur',subject='subject02',views=['06','17'],
            seed=42,split='untouched_external_specimen',angle_deg=89.)
        with self.assertRaisesRegex(ValueError,'already-linearized'):
            validate_case(other, intensity_adapter='prospective_linearized')


if __name__=='__main__':
    unittest.main()
