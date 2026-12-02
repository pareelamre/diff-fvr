"""Prepared metadata cannot change commands or silently omit a dataset."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest


class PreparedRunnerTests(unittest.TestCase):
    def test_hash_and_complete_roster_required(self):
        from experiments.colab_prepared_runner import load_prepared
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'stages.jsonl'
            path.write_text(json.dumps(dict(stage='deepfluoro',status='complete',result=dict(command=['python'])))+'\n')
            with self.assertRaisesRegex(ValueError,'identity'):load_prepared(path,'0'*64)
            digest=hashlib.sha256(path.read_bytes()).hexdigest()
            with self.assertRaisesRegex(ValueError,'roster'):load_prepared(path,digest)

    def test_bound_followup_before_launch(self):
        from experiments.colab_prepared_runner import bounded_command
        command=['python','-m','experiments.exp39_qualified_pipeline','--steps','8','--output','old']
        self.assertEqual(bounded_command(command,500,Path('new'))[-4:],['--steps','500','--output','new'])
        with self.assertRaises(ValueError):bounded_command(command,5000,Path('new'))

    def test_followup_preserves_requested_candidate_count_and_deadline(self):
        from experiments.colab_prepared_runner import bounded_command
        command=['python','-m','experiments.exp39_qualified_pipeline','--steps','8','--output','old']
        result=bounded_command(command,500,Path('new'),candidates=64,timeout=3000)
        self.assertEqual(result[result.index('--candidates')+1],'64')
        self.assertEqual(result[result.index('--timeout-s')+1],'3000')
        with self.assertRaises(ValueError):bounded_command(command,500,Path('new'),candidates=8)

    def test_export_ready_binds_a_closed_readable_archive(self):
        import zipfile
        from experiments.colab_prepared_runner import export_results
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/'run';root.mkdir();(root/'terminal.json').write_text('{"status":"incomplete"}')
            result=export_results(root)
            archive=root.with_suffix('.zip')
            self.assertEqual(result['sha256'],hashlib.sha256(archive.read_bytes()).hexdigest())
            self.assertEqual(json.loads((root/'export-ready.json').read_text()),result)
            with zipfile.ZipFile(archive) as stream:self.assertEqual(stream.read('terminal.json'),b'{"status":"incomplete"}')


if __name__=='__main__':unittest.main()
