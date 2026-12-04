"""Coverage contracts: deterministic metadata-only selection and fail-closed input."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from experiments.coverage import load_camera, select_pairs, random_survivors, safe_path


class CoverageTests(unittest.TestCase):
    def test_inventory_does_not_assume_ljubljana_uses_bone_camera_adapter(self):
        from experiments.prepare_coverage import camera_inventory
        from experiments.coverage import digest
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            (folder/'xrays').mkdir()
            # Inventory needs source hashes only, not a compatible camera parser.
            for view in ('frontal','lateral'):
                (folder/'xrays'/f'{view}.pt').write_bytes(b'unsupported camera format')
            cameras,inventory=camera_inventory('ljubljana','subject01',folder)
            self.assertEqual(cameras,{})
            self.assertEqual(inventory['n_views'],2)
            self.assertEqual(inventory['qualification'],'inventory_only_separate_DSA_adapter_required')
            self.assertEqual(inventory['metadata_sha256']['frontal'],digest(folder/'xrays/frontal.pt'))

    def test_pairs_are_order_independent_and_exclude_flagged_views(self):
        views = {}
        for i, angle in enumerate([0, 10, 20, 30, 40]):
            a = np.deg2rad(angle)
            views[str(i)] = np.array([np.cos(a), np.sin(a), 0.])
        pairs = select_pairs(views, excluded={'2'}, count=3)
        self.assertEqual(pairs, select_pairs(dict(reversed(list(views.items()))), excluded={'2'}, count=3))
        self.assertEqual(len({tuple(p['views']) for p in pairs}), 3)
        self.assertTrue(all('2' not in p['views'] for p in pairs))
        self.assertAlmostEqual(pairs[0]['angle_deg'], 40.)

    def test_invalid_or_insufficient_axes_are_rejected(self):
        for v in [np.zeros(3), np.array([float('nan'), 0, 1])]:
            with self.assertRaises(ValueError):
                select_pairs({'a': v, 'b': np.ones(3)})
        with self.assertRaises(ValueError):
            select_pairs({'a': np.ones(3)})

    def test_safe_paths_reject_traversal_absolute_and_symlinks(self):
        with tempfile.TemporaryDirectory() as tmp:
            for name in ['../escape', '/absolute', 'C:/outside', 'subject01/../../bad', 'a\\b']:
                with self.assertRaises(ValueError):
                    safe_path(Path(tmp), name)
            self.assertEqual(safe_path(Path(tmp), 'subject01/xrays/003.pt'), Path(tmp).resolve()/'subject01/xrays/003.pt')

    def test_camera_uses_restricted_loading_and_rejects_bad_pose(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)/'x.pt'
            intr = dict(sdd=1000., delx=.2, dely=.2, x0=0., y0=0., height=100, width=100)
            torch.save(dict(pose=torch.eye(4)[None], intrinsics=intr), p)
            camera = load_camera(p)
            np.testing.assert_allclose(camera['axis'], [0, -1, 0], atol=1e-6)
            for invalid in [torch.zeros(1, 4, 4), torch.eye(4)[None].fill_(float('nan'))]:
                torch.save(dict(pose=invalid, intrinsics=intr), p)
                with self.assertRaises(ValueError):
                    load_camera(p)

    def test_random_control_is_reproducible_unique_and_keeps_pool(self):
        pool = torch.arange(64*6).reshape(64, 6).float()
        original = pool.clone()
        selected, ids = random_survivors(pool, count=4, seed=44)
        again, ids2 = random_survivors(pool, count=4, seed=44)
        self.assertEqual(ids, ids2)
        self.assertEqual(len(set(ids)), 4)
        torch.testing.assert_close(selected, again)
        torch.testing.assert_close(pool, original)
        torch.testing.assert_close(selected, pool[ids])
        with self.assertRaises(ValueError):
            random_survivors(pool, count=65, seed=44)

    def test_axis_matches_actual_diffdrr_detector(self):
        from diffdrr.detector import Detector
        from diffdrr.pose import RigidTransform
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'cam.pt'
            intr=dict(sdd=1020.,delx=.194,dely=.194,x0=12.,y0=-6.,height=100,width=100)
            pose=torch.eye(4)[None]
            pose[0,:3,:3]=torch.tensor([[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]])
            torch.save(dict(pose=pose,intrinsics=intr),path)
            ap=torch.tensor([[1.,0,0,0],[0,0,-1.,0],[0,1.,0,0],[0,0,0,1.]])
            detector=Detector(**intr,reorient=ap)
            source,target=detector(RigidTransform(pose),calibration=None)
            actual=(target.mean(dim=1)-source[:,0])[0].numpy()
            actual/=np.linalg.norm(actual)
            np.testing.assert_allclose(load_camera(path)['axis'],actual,atol=1e-6)


class CoverageRunTests(unittest.TestCase):
    def test_summary_rejects_resource_protocol_mismatch(self):
        import json
        from experiments.exp35_coverage import summarize,coverage_protocol,METHODS
        from experiments.coverage import digest
        from experiments.journal_protocol import protocol_hash
        case=dict(id='femur_subject01_04-19',dataset='femur',subject='subject01',views=['04','19'],
                  seed=42,split='adapter_development',angle_deg=89.)
        with tempfile.TemporaryDirectory() as tmp:
            output=Path(tmp)
            folder=output/case['id'];folder.mkdir()
            protocol=coverage_protocol(case,True)
            row=dict(tier='bounded',init_idx=1,final_mtre_mm=1.,reg_time_s=.1,setup_s=2.,warmup_s=3.)
            for method in METHODS:
                path=folder/f'{case["id"]}_{method}.json'
                path.write_text(json.dumps(dict(rows=[row],protocol_sha256=protocol_hash(protocol))))
                profile=dict(result_sha256=digest(path),status='ok',returncode=0,
                    protocol_sha256='wrong',worker_wall_s=10,peak_tree_rss_bytes=100,
                    peak_process_gpu_bytes=None,gpu_identity=None)
                (folder/f'{method}.resources.json').write_text(json.dumps(profile))
            result=summarize(output,[case],True)
            self.assertEqual(result['status'],'incomplete')
            self.assertEqual(result['invalid_or_missing_workers'],3)

    def test_mtre_matches_world_frame_fiducial_error(self):
        from diffdrr.pose import convert
        from experiments.exp32_reviewer_rebuttal_gpu import _compute_mtre
        gt=convert(torch.tensor([[.2,-.4,.6]]),torch.tensor([[31.,800.,-50.]]),
                   parameterization='euler_angles',convention='ZYX')
        pred=convert(torch.tensor([[.3,-.2,.5]]),torch.tensor([[33.,795.,-45.]]),
                     parameterization='euler_angles',convention='ZYX')
        fids=torch.tensor([[[20.,-50.,100.],[60.,10.,-80.],[0.,-90.,220.]]])
        expected=(pred.inverse()(fids)-gt.inverse()(fids)).norm(dim=-1).mean().item()
        self.assertAlmostEqual(_compute_mtre(pred,gt,fids),expected,places=3)

    def test_explicit_physical_gpu_keeps_default_single_device_guard(self):
        from unittest.mock import patch
        from types import SimpleNamespace
        from experiments.process_resources import NvmlMemory
        calls=[]
        fake=SimpleNamespace(nvmlInit=lambda:None,nvmlShutdown=lambda:None,
            nvmlDeviceGetCount=lambda:2,nvmlDeviceGetHandleByIndex=lambda i:calls.append(i) or i,
            nvmlDeviceGetName=lambda h:'T4',nvmlDeviceGetUUID=lambda h:f'GPU-{h}',
            nvmlSystemGetDriverVersion=lambda:'test',nvmlDeviceGetComputeRunningProcesses=lambda h:[],
            nvmlDeviceGetGraphicsRunningProcesses=lambda h:[])
        with patch.dict('sys.modules',pynvml=fake):
            with self.assertRaises(RuntimeError):
                NvmlMemory()
            monitor=NvmlMemory(device_index=0)
            self.assertEqual(monitor.identity['uuid'],'GPU-0')
            self.assertEqual(monitor.identity['physical_index'],0)
            self.assertEqual(calls,[0])
            monitor.close()
            for bad in [-1,2,True,0.5]:
                with self.assertRaises(ValueError):
                    NvmlMemory(device_index=bad)

    def test_protocol_preserves_submitted_gpu_budget_and_labels_cpu(self):
        from experiments.exp35_coverage import coverage_protocol
        case=dict(seed=42)
        gpu=coverage_protocol(case,False)
        cpu=coverage_protocol(case,True)
        self.assertEqual((gpu['height'],gpu['candidates'],gpu['survivors']),(256,64,4))
        self.assertEqual(gpu['steps']['screen'],35)
        self.assertEqual(gpu['steps']['polish'],20)
        self.assertIn('Random-nanodrr-K4-FP32',gpu['methods'])
        self.assertIn('DIAGNOSTIC',cpu['id'])
        self.assertNotEqual(cpu['height'],gpu['height'])

    def test_case_identity_rejects_traversal_and_duplicate_views(self):
        from experiments.exp35_coverage import validate_case
        good=dict(id='femur_subject01_04-19',dataset='femur',subject='subject01',views=['04','19'],
                  seed=42,split='adapter_development',angle_deg=89.)
        validate_case(good)
        for change in [dict(id='../oops'),dict(views=['04','04']),dict(subject='../bad'),dict(angle_deg=float('nan'))]:
            with self.assertRaises(ValueError):
                validate_case(dict(good,**change))


if __name__ == '__main__':
    unittest.main()
