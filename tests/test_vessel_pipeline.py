"""Pure timing/denominator contracts; no image, CT or model loading."""
import copy
import unittest
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

from experiments.vessel_pipeline import validate_pair, timing_closure


class VesselPipelineTests(unittest.TestCase):
    def pair(self):
        rows=[dict(tier=t,init_idx=i,initial_sha256=str((t,i)),candidate_recipe_sha256='fixed',
                   final_mtre_mm=1.,status='complete') for t in ('bounded','wide') for i in (1,2)]
        base=dict(subject='subject01',gpu_uuid='same-gpu',input_sha256={'ct':'same'},protocol_sha256='same',
                  source_archive_sha256='source',software={'torch':'fixed'},
                  rows=rows,pipeline_s=12.,stages={'imports':2.,'load':3.,'search':6.},worker_wall_s=13.)
        return dict(copy.deepcopy(base),arm='spatial-C64'),dict(copy.deepcopy(base),arm='hybrid-SDS-SH80')

    def test_complete_pair_retains_all_trials_and_sums_direct_time(self):
        a,b=self.pair();b['rows'][0]['final_mtre_mm']=5.
        out=validate_pair(a,b)
        self.assertEqual(out['success'],{'spatial-C64':4,'hybrid-SDS-SH80':3})
        self.assertEqual(out['n'],4)
        self.assertEqual(timing_closure(a)['unattributed_s'],1.)
        self.assertEqual(timing_closure(a)['process_overhead_s'],1.)

    def test_missing_duplicate_or_mismatched_trials_cannot_pass(self):
        for mutation in ('missing','duplicate','start','gpu','input','nonfinite','time'):
            a,b=self.pair()
            if mutation=='missing': b['rows'].pop()
            if mutation=='duplicate': b['rows'][-1]=b['rows'][0]
            if mutation=='start': b['rows'][0]['initial_sha256']='different'
            if mutation=='gpu': b['gpu_uuid']='different'
            if mutation=='input': b['input_sha256']={}
            if mutation=='nonfinite': b['rows'][0]['final_mtre_mm']=float('nan')
            if mutation=='time': b['pipeline_s']=1.
            with self.subTest(mutation=mutation),self.assertRaises(ValueError):validate_pair(a,b)

    def test_failed_registration_stays_in_denominator(self):
        a,b=self.pair();b['rows'][0].update(status='failed',final_mtre_mm=None)
        out=validate_pair(a,b)
        self.assertEqual(out['n'],4)
        self.assertEqual(out['success']['hybrid-SDS-SH80'],3)
        self.assertEqual(out['failed']['hybrid-SDS-SH80'],1)
        self.assertFalse(out['timing_eligible'])
        self.assertIsNone(out['direct_worker_speedup'])
        self.assertIsNone(out['median_mtre_mm']['hybrid-SDS-SH80'])

    def test_source_or_gpu_mismatch_retains_both_arm_attempts(self):
        from experiments import vessel_pipeline_run as module
        from experiments.exp54_success_levers import protocol
        for mismatch in ('source','gpu'):
            with self.subTest(mismatch=mismatch),tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp);a=SimpleNamespace(subject='subject01',data_root=root/'data',output=root/'evidence',gpu_index=1)
                seen=[]
                def profile(command,output,**kwargs):
                    seen.append(kwargs['gpu_index']);arm=command[command.index('--arm')+1]
                    value=copy.deepcopy(self.pair()[0 if arm=='spatial-C64' else 1])
                    value['protocol_sha256']=module.protocol_identity(protocol(False))
                    if arm=='spatial-C64':
                        if mismatch=='source':value['source_archive_sha256']='other'
                        else:value['gpu_uuid']='other'
                    result=kwargs['result_path'];result.parent.mkdir();result.write_text(json.dumps(value))
                    return dict(status='ok',returncode=0,worker_wall_s=13.,result_sha256=module.sha(result),gpu_identity={'uuid':'GPU-same-gpu'})
                with patch.dict(os.environ,DFVR_SOURCE_SHA256='source'),patch('experiments.process_resources.run_profiled',side_effect=profile):
                    with self.assertRaises(SystemExit):module.run(a)
                terminal=json.loads((a.output/'complete.json').read_text())
                self.assertEqual(len(terminal['attempts']),2)
                self.assertEqual(seen,[1,1])
                self.assertEqual(terminal['status'],'incomplete')


if __name__=='__main__':unittest.main()
