"""Behavior locks for the exp64/exp65 payload builder. Builds payloads from the repository tree or from a throwaway git
repository; reads no CT or image."""
import base64
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import tarfile
import tempfile
import unittest


def payload(code):
    """The archive bytes and META embedded in a built kernel script."""
    head = code.split('\n', 3)
    source = base64.b64decode(head[1].removeprefix("SOURCE=base64.b64decode('").removesuffix("')"))
    meta = json.loads(json.loads(head[2].removeprefix('META=json.loads(').removesuffix(')')))
    return source, meta


def repository(tmp):
    """A committed repository with one source file per archived folder, an extra and an ignored experiment file."""
    root = Path(tmp) / 'repo'
    for name, text in (('src/fvr/a.py', 'A = 1\n'), ('experiments/b.py', 'B = 2\n'), ('docs/x.md', 'plan\n'),
                       ('experiments/nested/c.py', 'C = 3\n'), ('.gitignore', 'experiments/ignored.py\n')):
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(text)
    git = ['git', '-C', str(root), '-c', 'user.name=t', '-c', 'user.email=t@localhost', '-c', 'core.autocrlf=false']
    subprocess.run(['git', 'init', '-q', str(root)], check=True)
    subprocess.run(git + ['add', '-A'], check=True)
    subprocess.run(git + ['commit', '-q', '-m', 'fixture'], check=True)
    (root / 'experiments' / 'ignored.py').write_text('SECRET = "not archived"\n')
    return root


class Payload(unittest.TestCase):
    def build(self, tmp, **changes):
        from experiments.remote_exp64 import build
        args = dict(user='someone', slug='dfvr-exp65-b', kernel='b', steps=2000, results='exp65', attempt=1, session_limit_s=43200,
                    allow_dirty=True)
        args.update(changes)
        return build(Path(tmp) / 'out', **args)

    def test_payload_carries_the_budget_patients_and_a_verified_archive(self):
        from experiments.exp64_nine_patients import KERNELS
        from experiments.remote_exp64 import CPU_TESTS
        with tempfile.TemporaryDirectory() as tmp:
            receipt = self.build(tmp)
            code = (Path(tmp) / 'out' / 'dfvr-exp65-b.py').read_text()
            metadata = json.loads((Path(tmp) / 'out' / 'kernel-metadata.json').read_text())
        source, meta = payload(code)
        self.assertEqual(hashlib.sha256(source).hexdigest(), meta['archive_sha256'])
        self.assertEqual(receipt['kernel_sha256'], hashlib.sha256(code.encode()).hexdigest())
        self.assertEqual((meta['steps'], meta['results'], meta['kernel']), (2000, 'exp65', 'b'))
        self.assertEqual([tuple(p) for p in meta['patients']], list(KERNELS['b']))
        self.assertEqual(meta['smoke'], [['femur', 'subject02']])
        with tarfile.open(fileobj=io.BytesIO(source)) as archive:
            members = {m.name: hashlib.sha256(archive.extractfile(m).read()).hexdigest() for m in archive.getmembers()}
        self.assertEqual(members, meta['files'])
        for name in ('experiments/exp64_nine_patients.py', 'experiments/exp50_fourier_training_speed.py', 'experiments/remote_exp64.py',
                     'docs/plans/2026-12-15-exp65-long-training.md', *(f'tests/{t}' for t in CPU_TESTS)):
            self.assertIn(name, members)
        self.assertFalse([n for n in members if n.endswith(('.pt', '.pth', '.nii.gz', '.dcm', '.ckpt')) or '__pycache__' in n])
        self.assertEqual((metadata['id'], metadata['is_private'], metadata['machine_shape']), ('someone/dfvr-exp65-b', True, 'NvidiaTeslaT4'))

    def test_body_passes_the_budget_and_checks_time_before_every_patient(self):
        from experiments.remote_exp64 import BODY
        self.assertIn("'--steps', 32 if smoke else META['steps']", BODY)
        self.assertIn("'--steps', META['steps'], *views", BODY)
        patient = BODY[BODY.index('def patient('):]
        self.assertLess(patient.index('may_start('), patient.index('folder.mkdir('))  # smoke and full patients alike
        self.assertTrue(BODY.lstrip().startswith('import time\nT0 = time.time()'))
        self.assertEqual([line for line in BODY.splitlines() if line.strip().startswith('assert ')], [])  # survives python -O

    def test_a_patient_starts_only_if_it_fits(self):
        from experiments.remote_exp64 import NEW_PATIENT_RESERVE_S, may_start
        limit = 43200
        self.assertTrue(may_start(limit - NEW_PATIENT_RESERVE_S, limit, NEW_PATIENT_RESERVE_S))
        self.assertFalse(may_start(limit - NEW_PATIENT_RESERVE_S + 1, limit, NEW_PATIENT_RESERVE_S))
        self.assertTrue(may_start(0, limit, NEW_PATIENT_RESERVE_S))
        self.assertGreaterEqual(NEW_PATIENT_RESERVE_S, 1.2 * (4 * (556 + 321) + 1314))  # exp64's slowest patient, 2000 updates

    def test_rejects_out_of_plan_settings(self):
        for changes in (dict(steps=32), dict(steps=1000), dict(kernel='c'), dict(slug='Bad Slug'), dict(results='../x'),
                        dict(session_limit_s=50000), dict(session_limit_s=3000)):
            with self.subTest(changes), tempfile.TemporaryDirectory() as tmp, self.assertRaises(ValueError):
                self.build(tmp, **changes)


class SourceArchive(unittest.TestCase):
    def test_archives_tracked_files_only(self):
        from experiments.remote_exp64 import source_archive
        with tempfile.TemporaryDirectory() as tmp:
            root = repository(tmp)
            raw, files, origin = source_archive(root, extras=['docs/x.md'])
        self.assertEqual(sorted(files), ['docs/x.md', 'experiments/b.py', 'src/fvr/a.py'])  # no ignored or nested experiment
        self.assertEqual(origin['dirty'], [])
        with tarfile.open(fileobj=io.BytesIO(raw)) as archive:
            self.assertEqual(sorted(m.name for m in archive.getmembers()), sorted(files))

    def test_scripts_that_draw_figures_stay_out_unless_named(self):
        import ast
        import subprocess
        from experiments.remote_exp64 import ROOT, source_archive
        with tempfile.TemporaryDirectory() as tmp:
            root = repository(tmp)
            (root / 'experiments' / 'make_figure.py').write_text('C = 1\n')
            subprocess.check_call(['git', '-C', str(root), 'add', 'experiments/make_figure.py'])
            names = [sorted(source_archive(root, allow_dirty=True, extras=['docs/x.md', *more])[1]) for more in ([], ['experiments/make_figure.py'])]
        self.assertEqual(names, [['docs/x.md', 'experiments/b.py', 'src/fvr/a.py'], ['docs/x.md', 'experiments/b.py', 'experiments/make_figure.py', 'src/fvr/a.py']])
        for name in (n for n in source_archive(allow_dirty=True)[1] if n.endswith('.py') and not n.startswith('tests/')):  # nothing that is packed needs them
            for node in ast.walk(ast.parse((ROOT / name).read_text(encoding='utf-8'))):
                modules = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or '', *(f'{node.module}.{a.name}' for a in node.names)] if isinstance(node, ast.ImportFrom) else []
                self.assertFalse([m for m in modules if m.startswith('experiments.make_')], name)

    def test_refuses_uncommitted_or_untracked_inputs(self):
        from experiments.remote_exp64 import source_archive
        with tempfile.TemporaryDirectory() as tmp:
            root = repository(tmp)
            (root / 'experiments' / 'b.py').write_text('B = 3\n')
            with self.assertRaisesRegex(ValueError, 'Uncommitted'):
                source_archive(root, extras=['docs/x.md'])
            unused_raw, files, origin = source_archive(root, allow_dirty=True, extras=['docs/x.md'])
            self.assertEqual(origin['dirty'], [' M experiments/b.py'])
            self.assertEqual(files['experiments/b.py'], hashlib.sha256(b'B = 3\n').hexdigest())
            (root / 'docs' / 'new.md').write_text('draft\n')
            with self.assertRaisesRegex(ValueError, 'not tracked'):
                source_archive(root, allow_dirty=True, extras=['docs/x.md', 'docs/new.md'])

    def test_refuses_a_symlink(self):
        from experiments.remote_exp64 import source_archive
        with tempfile.TemporaryDirectory() as tmp:
            root = repository(tmp)
            outside = Path(tmp) / 'outside.txt'
            outside.write_text('private\n')
            target = root / 'experiments' / 'b.py'
            target.unlink()
            try:
                os.symlink(outside, target)
            except OSError:
                self.skipTest('this platform does not allow symlinks here')
            with self.assertRaisesRegex(ValueError, 'regular file'):
                source_archive(root, allow_dirty=True, extras=['docs/x.md'])


class Snapshot(unittest.TestCase):
    def test_snapshot_commits_the_archive_and_nothing_else(self):
        """The payload imports from the extracted tree before the snapshot, leaving __pycache__ there (exp65 attempt 1)."""
        from experiments.remote_exp64 import commit_archive, source_archive
        with tempfile.TemporaryDirectory() as tmp:
            raw, files = source_archive(repository(tmp), extras=['docs/x.md'])[:2]
            root = Path(tmp) / 'extracted'
            with tarfile.open(fileobj=io.BytesIO(raw)) as archive:
                archive.extractall(root, filter='data')
            (root / 'experiments' / '__pycache__').mkdir()
            (root / 'experiments' / '__pycache__' / 'b.cpython-313.pyc').write_bytes(b'\0')
            subprocess.run(['git', 'init', '-q', str(root)], check=True)
            (root / '.git' / 'info' / 'exclude').write_text('*.md\n')  # an ignore rule must not drop an archived file
            head = commit_archive(root, files, 'snapshot')
            git = ['git', '-C', str(root)]
            tracked = subprocess.check_output(git + ['ls-files', '-z'], text=True).split('\0')[:-1]
            self.assertEqual(sorted(tracked), sorted(files))
            self.assertEqual(head, subprocess.check_output(git + ['rev-parse', 'HEAD'], text=True).strip())
            for name, digest in files.items():
                self.assertEqual(hashlib.sha256(subprocess.check_output(git + ['show', f'HEAD:{name}'])).hexdigest(), digest)

    def test_the_payload_snapshots_through_the_helper(self):
        from experiments.remote_exp64 import BODY
        self.assertIn("commit_archive(root, META['files']", BODY)
        self.assertNotIn("'add', '-A'", BODY)


if __name__ == '__main__':
    unittest.main()
