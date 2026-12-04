"""EMBC 2027 paper numbers come only from validated result files (adjudication adj-MFfvM07eUSnFSq-H)."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from experiments import make_embc2027_numbers as numbers

TRIALS = (('bounded', 1), ('bounded', 2), ('wide', 1), ('wide', 2))
ROLES = {'subject01': 'adapter_development', 'subject02': 'cohort_evaluation'}


def _write_case(root, subject, method, finals, search_s, wall_s, status='ok', gpu='Tesla T4', trials=TRIALS,
                role=None):
    rows = [dict(tier=t, init_idx=i, status='ok', final_mtre_mm=v) for (t, i), v in zip(trials, finals)]
    folder = root / subject / method
    folder.mkdir(parents=True)
    (folder / 'result.json').write_text(json.dumps(dict(
        cohort_role=role or ROLES[subject], methods={method: dict(rows=rows, median_registration_s=search_s)})))
    (root / subject / f'{method}.resources.json').write_text(json.dumps(
        dict(status=status, returncode=0, worker_wall_s=wall_s, gpu_identity=dict(name=gpu))))


def _ablation_part(dataset, cells, controls=(), seed=7, commit='abc', device='cpu'):
    def rows(rot):
        return [dict(pose_index=p, contrast=c, rotation_cosine=rot, translation_cosine=0.5)
                for p in range(3) for c in (1., 5., 10.)]
    summary = dict(qualified=False, n=9, median_rotation_cosine=0.5, median_translation_cosine=0.5,
                   both_positive_fraction=1.0, self_fd_pass=0, median_image_ncc=0.99)
    return dict(schema='DFVR-GRADIENT-ABLATION-1', dataset=dataset, subject='subject01', seed=seed,
                upstream_commit=commit, device=device,
                configs=[dict(blocks=b, block_res=r, summary=summary, rows=rows(rot)) for b, r, rot in cells],
                controls=[dict(name=n, summary=summary, rows=rows(0.5)) for n in controls])


class EmbcNumbersTests(unittest.TestCase):
    def test_freeze_line_endings_preserve_pinned_content_but_tampering_fails(self):
        raw = numbers.FREEZE.read_bytes().replace(b'\r\n', b'\n')
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'freeze.json'
            with mock.patch.object(numbers, 'FREEZE', path):
                for data in (raw, raw.replace(b'\n', b'\r\n')):
                    path.write_bytes(data)
                    self.assertIn('roles', numbers.load_freeze())
                path.write_bytes(raw + b' ')
                with self.assertRaises(ValueError):
                    numbers.load_freeze()

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.run_root = self.tmp / 'lj-results'
        self.run_root.mkdir()
        self.manifest(numbers.PREREGISTERED_FREEZE_SHA256)
        (self.tmp / 'paper').mkdir()
        evidence = self.tmp / 'docs/evidence'
        evidence.mkdir(parents=True)
        bone_rows = [dict(final_mtre_mm=1.0)] * 4
        (evidence / '2026-12-02-transfer.json').write_text(json.dumps(
            dict(femur=[dict(methods={'a': dict(rows=bone_rows), 'b': dict(rows=bone_rows)})])))
        (evidence / '2026-12-02-dfviews.json').write_text(json.dumps(
            dict(deepfluoro_extra_views=dict(cases=[dict(methods={'a': dict(rows=bone_rows)})]))))
        gate = [dict(pose_index=p, contrast=c, rotation_cosine=0.5, translation_cosine=0.5)
                for p in range(3) for c in (1., 5., 10.)]
        (evidence / '2026-12-02-native500.json').write_text(json.dumps(dict(datasets=[
            dict(dataset=ds, manifest=dict(seed=7, upstream=dict(commit='abc')),
                 qualification=dict(configurations=[dict(blocks=2, precision='float32', rows=gate)]))
            for ds in ('deepfluoro', 'femur')])))
        patcher = mock.patch.multiple(numbers, PAPER=self.tmp / 'paper', ROOT=self.tmp)
        patcher.start()
        self.addCleanup(patcher.stop)

    def manifest(self, digest):
        (self.run_root / 'manifest.json').write_text(json.dumps(dict(schema='DFVR-LJ-REPAIRED-COHORT-1',
                                                                     freeze_sha256=digest)))

    def cohort(self, subjects=('subject01', 'subject02')):
        for subject in subjects:
            _write_case(self.run_root, subject, 'DiffDRR-C64-FP32', [0.5, 0.6, 1.5, 9.0], 600., 3000.)
            _write_case(self.run_root, subject, 'PoU-FVR+DiffDRR-K4-FP32', [0.7, 0.8, 12.0, 9.0], 60., 600.)
            _write_case(self.run_root, subject, 'Random-DiffDRR-K4-FP32', [3.0, 8.0, 20.0, 30.0], 20., 300.)

    def tex(self):
        return (self.tmp / 'paper/ljubljana_numbers.tex').read_text()

    def test_incomplete_cohort_is_refused_without_flag(self):
        self.cohort()
        with self.assertRaises(SystemExit):
            numbers.write_ljubljana([self.run_root], allow_partial=False)
        self.assertFalse((self.tmp / 'paper/ljubljana_numbers.tex').exists())

    def test_partial_cohort_counts_and_labels(self):
        self.cohort()
        numbers.write_ljubljana([self.run_root], allow_partial=True)
        tex = self.tex()
        self.assertIn('INTERIM', tex)
        # subject02 is the only evaluation subject: full 3/4 (2 bounded, 1 wide), hybrid 2/4, raw 0/4.
        self.assertIn('full search reached 3/4 (2/2 bounded, 1/2 wide)', tex)
        self.assertIn('hybrid 2/4 (2/2, 0/2) and raw random 0/4', tex)
        self.assertIn('complete worker time 5.0--5.0$\\times$', tex)
        self.assertIn('Development subject01 scored 3/4, 2/4 and 0/4.', tex)
        # 8 femur + 4 pelvis evidence rows plus 2 subjects x 3 arms x 4 vessel rows.
        self.assertIn('\\newcommand{\\AllRegs}{36}', tex)
        evidence = json.loads((self.tmp / 'docs/evidence/2026-12-02-ljubljana-repaired.json').read_text())
        self.assertFalse(evidence['complete'])
        self.assertEqual(evidence['evaluation_subjects'], ['subject02'])

    def test_failed_worker_is_not_counted(self):
        self.cohort()
        (self.run_root / 'subject02/PoU-FVR+DiffDRR-K4-FP32.resources.json').write_text(json.dumps(
            dict(status='invalid', returncode=1, worker_wall_s=1.0)))
        _, cases, _, missing, _ = numbers.load_ljubljana([self.run_root])
        self.assertNotIn('subject02', cases['hybrid'])
        self.assertIn(('subject02', 'hybrid'), missing)

    def test_run_under_another_freeze_is_refused(self):
        self.cohort()
        self.manifest('0' * 64)
        with self.assertRaises(ValueError):
            numbers.load_ljubljana([self.run_root])

    def test_recorded_role_must_match_freeze(self):
        _write_case(self.run_root, 'subject02', 'DiffDRR-C64-FP32', [0.5] * 4, 600., 3000., role='adapter_development')
        with self.assertRaises(ValueError):
            numbers.load_ljubljana([self.run_root])

    def test_arm_without_all_planned_trials_is_missing(self):
        self.cohort(('subject01',))
        _write_case(self.run_root, 'subject02', 'DiffDRR-C64-FP32', [0.5] * 3, 600., 3000., trials=TRIALS[:3])
        _, cases, _, missing, incomplete = numbers.load_ljubljana([self.run_root])
        self.assertNotIn('subject02', cases['full'])
        self.assertIn(('subject02', 'full'), missing)
        self.assertEqual(incomplete, [('subject02', 'full')])

    def test_timing_pair_on_different_gpus_is_refused(self):
        self.cohort(('subject01',))
        _write_case(self.run_root, 'subject02', 'DiffDRR-C64-FP32', [0.5] * 4, 600., 3000.)
        _write_case(self.run_root, 'subject02', 'PoU-FVR+DiffDRR-K4-FP32', [0.5] * 4, 60., 600., gpu='NVIDIA L4')
        _write_case(self.run_root, 'subject02', 'Random-DiffDRR-K4-FP32', [5.0] * 4, 20., 300.)
        with self.assertRaises(ValueError):
            numbers.write_ljubljana([self.run_root], allow_partial=True)

    def test_partial_without_evaluation_subject_writes_interim(self):
        self.cohort(('subject01',))
        numbers.write_ljubljana([self.run_root], allow_partial=True)
        self.assertIn('n/a', self.tex())
        self.assertIn('INTERIM', self.tex())

    def write_parts(self, *parts):
        paths = []
        for k, part in enumerate(parts):
            path = self.tmp / f'part{k}.json'
            path.write_text(json.dumps(part))
            paths.append(path)
        return paths

    def test_ablation_table_requires_native_parity(self):
        paths = self.write_parts(_ablation_part('deepfluoro', [(2, 64, 0.51), (8, 32, 0.7)], ['spatial_trilinear_250_vs_500']),
                                 _ablation_part('femur', [(2, 64, 0.49), (8, 32, 0.6)], ['spatial_trilinear_250_vs_500']))
        numbers.write_ablation(paths)
        table = (self.tmp / 'paper/ablation_table.tex').read_text()
        self.assertIn('PoU $8^3$@32', table)
        self.assertIn('Spatial, 250 samples', table)
        drifted = self.write_parts(_ablation_part('deepfluoro', [(2, 64, 0.6)]), _ablation_part('femur', [(2, 64, 0.5)]))
        with self.assertRaises(ValueError):
            numbers.write_ablation(drifted)

    def test_ablation_seed_or_metadata_mismatch_is_refused(self):
        with self.assertRaises(ValueError):
            numbers.write_ablation(self.write_parts(_ablation_part('deepfluoro', [(8, 32, 0.7)], seed=8)))
        with self.assertRaises(ValueError):
            numbers.merge_ablation(self.write_parts(_ablation_part('femur', [(4, 32, 0.5)]),
                                                    _ablation_part('femur', [(8, 32, 0.5)], device='cuda')))

    def test_ablation_duplicate_control_is_refused(self):
        with self.assertRaises(ValueError):
            numbers.merge_ablation(self.write_parts(_ablation_part('femur', [(4, 32, 0.5)], ['spatial_trilinear_250_vs_500']),
                                                    _ablation_part('femur', [(8, 32, 0.5)], ['spatial_trilinear_250_vs_500'])))


if __name__ == '__main__':
    unittest.main()
