import hashlib
from pathlib import Path
import tempfile
import unittest
import os


class CollectorTests(unittest.TestCase):
    def test_connection_timeout_can_retry_before_runtime_release(self):
        import subprocess
        from unittest.mock import patch
        from experiments.colab_collect import probe_snapshot
        reply = subprocess.CompletedProcess(['colab'], 0, 'DFVR_EXPORT {"ready": null, "gpu_pids": ["42"]}')
        with patch('experiments.colab_collect.subprocess.run', side_effect=[subprocess.TimeoutExpired(['colab'], 120), reply]):
            self.assertIsNone(probe_snapshot('colab', 'owned', Path('probe.py'), '/content/qualified-gpu-owned.zip', {}))
            self.assertEqual(probe_snapshot('colab', 'owned', Path('probe.py'), '/content/qualified-gpu-owned.zip', {})['gpu_pids'], ['42'])

    @unittest.skipUnless(os.name=='nt','Windows file sharing semantics')
    def test_transient_windows_lock_does_not_lose_verified_archive(self):
        import threading
        from experiments.colab_collect import promote_download
        with tempfile.TemporaryDirectory() as tmp:
            partial=Path(tmp)/'result.partial';output=Path(tmp)/'result.zip';partial.write_bytes(b'verified')
            handle=partial.open('rb');timer=threading.Timer(.1,handle.close);timer.start()
            try:promote_download(partial,output)
            finally:timer.join();handle.close()
            self.assertEqual(output.read_bytes(),b'verified');self.assertFalse(partial.exists())

    def test_artifact_identity_required_before_release(self):
        from experiments.colab_collect import verify_download,parse_snapshot
        data=b'closed archive bytes'
        ready=dict(path='/content/qualified-gpu-followup.zip',bytes=len(data),sha256=hashlib.sha256(data).hexdigest())
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'result.zip';path.write_bytes(data)
            verify_download(path,ready)
            path.write_bytes(b'corrupt')
            with self.assertRaises(ValueError):verify_download(path,ready)
        output='DFVR_EXPORT '+__import__('json').dumps(dict(ready=ready,gpu_pids=[]))
        self.assertEqual(parse_snapshot(output,ready['path'])['ready'],ready)
        with self.assertRaises(ValueError):parse_snapshot(output,'/content/other.zip')


if __name__=='__main__':unittest.main()
