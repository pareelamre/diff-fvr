"""exp81: the instruments' shadows, the copies of the X-rays, the list of drawings, the steps of the job and the plan's rule, on made-up data."""
import argparse
from contextlib import contextmanager, nullcontext
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock
import zipfile

import numpy as np

from experiments import exp66_bone_pipeline as exp66, exp67_capture_studies as exp67, exp72_learning_ideas as exp72, exp73_short_training as exp73
from experiments import exp81_instruments as exp81, remote_exp81

PRACTICE, TEST = exp81.planned('practice'), exp81.planned('test')
PELVIS = [i for i, c in PRACTICE.items() if c['dataset'] == 'deepfluoro']
FEMUR = [i for i, c in PRACTICE.items() if c['dataset'] == 'femur']


def camera(turn=0.3, x0=-3.0, y0=5.0, size=64):
    """A camera 700 mm from the origin that looks almost at it, in the shape of ``coverage.load_camera``."""
    c, s = math.cos(turn), math.sin(turn)
    R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]]) @ np.array([[1, 0, 0], [0, math.cos(0.2), -math.sin(0.2)], [0, math.sin(0.2), math.cos(0.2)]])
    pose = np.eye(4)
    pose[:3, :3], pose[:3, 3] = R, R @ [0, 700.0, 0]
    return dict(pose=[pose.tolist()], intrinsics=dict(sdd=1000.0, delx=3.0, dely=3.0, x0=x0, y0=y0, height=size, width=size))


def solid(part, centre=(0, 0, 0), long=(1, 0, 0), wide=(0, 1, 0)):
    return dict(part=part, centre=list(map(float, centre)), long=list(map(float, long)), wide=list(map(float, wide)))


class Shadows(unittest.TestCase):
    def length(self, item, origin, direction):
        d = np.array(direction, float)
        return float(exp81.lengths(item, np.array(origin, float), (d / np.linalg.norm(d))[None])[0])

    def test_lengths_that_are_known(self):
        wire, blade = solid('wire'), solid('blade')
        self.assertAlmostEqual(self.length(wire, (0, 0, -500), (0, 0, 1)), 2.5)           # across
        self.assertAlmostEqual(self.length(wire, (-500, 0, 0), (1, 0, 0)), 150.0)         # along its axis
        self.assertAlmostEqual(self.length(wire, (-500, 0, -500), (1, 0, 1)), 2.5 * 2 ** .5, places=6)
        self.assertEqual(self.length(wire, (0, 1.3, -500), (0, 0, 1)), 0.0)               # beside it
        self.assertEqual(self.length(wire, (75.1, 0, -500), (0, 0, 1)), 0.0)              # past its end
        self.assertAlmostEqual(self.length(blade, (0, 0, -500), (0, 0, 1)), 2.0)          # through its thickness
        self.assertAlmostEqual(self.length(blade, (0, -500, 0), (0, 1, 0)), 30.0)
        self.assertAlmostEqual(self.length(blade, (-500, 0, 0), (1, 0, 0)), 100.0)

    def test_lengths_against_counting_points(self):
        rng = np.random.default_rng(3)
        for part in exp81.PARTS:
            q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
            item = solid(part, rng.normal(size=3) * 5, q[0], q[1])
            hits = 0
            for _ in range(25):
                origin = rng.normal(size=3) * 300
                aim = np.array(item['centre']) + rng.normal(size=3) * 3 + q[0] * rng.uniform(-60, 60) - origin
                d, t = aim / np.linalg.norm(aim), np.linspace(-200, 200, 40001)
                counted = exp81.inside(item, origin + (np.linalg.norm(aim) + t)[:, None] * d).sum() * 0.01
                found = self.length(item, origin, d)
                self.assertAlmostEqual(found, counted, delta=0.03, msg=part)
                hits += found > 0
            self.assertGreater(hits, 3, part)

    def test_rays_are_those_of_the_registration_s_camera(self):
        """The search compares X-ray columns in reverse order with DiffDRR's image (`_load_deepfluoro_view`): both must see the same ray."""
        import torch
        from diffdrr.detector import Detector
        from diffdrr.pose import RigidTransform
        view, size = camera(), 16
        k = view['intrinsics']
        reorient = torch.tensor([[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1.0]])
        detector = Detector(k['sdd'], size, size, k['delx'] * 64 / size, k['dely'] * 64 / size, k['x0'], k['y0'], reorient, reverse_x_axis=True)
        source, target = detector(RigidTransform(torch.tensor(view['pose'])), None)
        want = (target - source)[0].reshape(size, size, 3).flip(1).double().numpy()
        want /= np.linalg.norm(want, axis=-1, keepdims=True)
        origin, rays = exp81.rays(view, (np.arange(size) + 0.5) * 64 / size - 32)
        np.testing.assert_allclose(origin, source[0, 0].double().numpy(), atol=1e-3)
        np.testing.assert_allclose(rays, want, atol=1e-5)

    def test_a_point_is_seen_by_its_own_ray(self):
        view, points = camera(), np.array([[10.0, -20, 30], [-40, 5, 0]])
        for point, (row, column) in zip(points, exp81.project(view, points), strict=True):
            origin, rays = exp81.rays(view, np.array([row]), np.array([column]))
            d = point - origin
            np.testing.assert_allclose(rays[0, 0], d / np.linalg.norm(d), atol=1e-9)

    def test_light_behind_a_steel_wire(self):
        view = camera(x0=0.0, y0=0.0, size=300)
        view['intrinsics'].update(delx=0.2, dely=0.2)
        R = np.array(view['pose'])[0, :3, :3]
        light, share = exp81.light([solid('blade', long=R @ [1, 0, 0], wide=R @ [0, 0, 1])], view, 300)
        self.assertAlmostEqual(light[150, 150], 0.05 + 0.95 * math.exp(-0.95 * 2), places=3)
        self.assertEqual(light[0, 0], 1.0)
        self.assertAlmostEqual(share, 30 * (1000 / 700) / 0.2 / 300, delta=0.02)  # 30 mm high, longer than the image is wide
        self.assertAlmostEqual(0.05 + 0.95 * math.exp(-0.95 * 2.5), 0.14, places=2)  # the plan's figure for a wire


def dicom(path, pixels, **tags):
    import pydicom
    from pydicom.uid import ExplicitVRLittleEndian
    ds = pydicom.Dataset()
    ds.file_meta = pydicom.dataset.FileMetaDataset()
    ds.file_meta.TransferSyntaxUID, ds.file_meta.MediaStorageSOPClassUID, ds.file_meta.MediaStorageSOPInstanceUID = ExplicitVRLittleEndian, '1.2.840.10008.5.1.4.1.1.12.1', '1.2.3'
    ds.SOPClassUID, ds.SOPInstanceUID = '1.2.840.10008.5.1.4.1.1.12.1', '1.2.3'
    ds.Rows, ds.Columns = pixels.shape
    bits = pixels.dtype.itemsize * 8
    ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = bits, bits, bits - 1, int(pixels.dtype.kind == 'i')
    ds.SamplesPerPixel, ds.PhotometricInterpretation, ds.PixelSpacing, ds.DistanceSourceToDetector = 1, 'MONOCHROME2', [3.0, 3.0], 1000.0
    for k, v in tags.items():
        setattr(ds, k, v)
    ds.PixelData = pixels.tobytes()
    ds.save_as(path, enforce_file_format=True)


class Copies(unittest.TestCase):
    def alter(self, pixels, view=None, **tags):
        import pydicom
        view = view or camera(size=60)
        with tempfile.TemporaryDirectory() as t:
            a, b = Path(t) / 'a.dcm', Path(t) / 'b.dcm'
            dicom(a, pixels, **tags)
            record = exp81.alter(a, b, [solid('drill')], view)
            self.assertEqual(record['sha256'], hashlib.sha256(b.read_bytes()).hexdigest())
            return pydicom.dcmread(a), pydicom.dcmread(b), record

    def test_only_the_shadow_changes(self):
        for dtype, level in ((np.uint16, 50000), (np.uint8, 250)):
            before, after, record = self.alter(np.full((64, 64), level, dtype))
            a, b = before.pixel_array, after.pixel_array
            self.assertEqual((a.dtype, b.dtype, b.shape), (dtype, dtype, (64, 64)))
            self.assertTrue((b <= a).all())
            self.assertLess(b.min(), 0.06 * level)
            self.assertGreater((a == b).mean(), 0.5)
            self.assertAlmostEqual(record['share'], (b[2:62, 2:62] < 0.9 * level).mean(), delta=0.06)
            for tag in ('PixelSpacing', 'DistanceSourceToDetector', 'SOPInstanceUID', 'PhotometricInterpretation', 'BitsStored'):
                self.assertEqual(before[tag].value, after[tag].value)

    def test_the_shadow_lies_where_the_solid_is(self):
        view = camera(size=60)
        _, after, _ = self.alter(np.full((64, 64), 60000, np.uint16), view)
        rows, columns = np.nonzero(after.pixel_array < 10000)
        (row, column), = exp81.project(view, np.zeros((1, 3)))
        # the crop is the middle 60 x 60 pixels of the stored 64 x 64
        self.assertAlmostEqual(rows.mean(), row + 32 - 0.5, delta=1.0)
        self.assertAlmostEqual(columns.mean(), column + 32 - 0.5, delta=2.0)

    def test_x_rays_that_a_reader_would_turn_or_that_are_not_light_are_refused(self):
        with self.assertRaises(ValueError):
            self.alter(np.full((64, 64), 9, np.uint8), PatientOrientation=['P', 'F'])
        with self.assertRaises(ValueError):
            self.alter(np.full((64, 64), -9, np.int16))
        with self.assertRaises(ValueError):
            self.alter(np.full((64, 64), 9, np.uint8), PhotometricInterpretation='MONOCHROME1')

    def copy(self, t):
        here, there, files = Path(t) / 'data' / 'femur' / 'subject01', Path(t) / 'copy' / 'femur' / 'subject01', ('volume.nii.gz', 'fiducials.pt', 'warp.txt', 'xrays/01.pt', 'xrays/02.pt')
        (here / 'xrays').mkdir(parents=True)
        (there / 'xrays').mkdir(parents=True)
        for n in files:
            (here / n).write_text(n)
            os.link(here / n, there / n)
        for v in ('01', '02'):
            (there / 'xrays' / f'{v}.dcm').write_text(v)
        return here.parents[1], there.parents[1], {v: dict(sha256=hashlib.sha256(v.encode()).hexdigest(), share=0.01) for v in ('01', '02')}

    def test_a_copy_must_be_the_recorded_one(self):
        def other_image(there):
            (there / 'femur/subject01/xrays/02.dcm').write_text('x')

        def other_pose(there):  # the same bytes in another file are not accepted either
            p = there / 'femur/subject01/xrays/01.pt'
            p.unlink()
            p.write_text('xrays/01.pt')

        def other_warp(there):
            p = there / 'femur/subject01/warp.txt'
            p.unlink()
            p.write_text('warp.txt')
        for spoil in (None, other_image, other_pose, other_warp):
            with tempfile.TemporaryDirectory() as t:
                data, there, record = self.copy(t)
                if spoil:
                    spoil(there)
                with self.assertRaises(ValueError) if spoil else nullcontext():
                    exp81.check_copy(data, record, there, 'femur', 'subject01', ['01', '02'])


class Drawings(unittest.TestCase):
    def test_the_list(self):
        frozen = exp81.frozen()
        self.assertEqual({p: (sum(c['dataset'] == 'deepfluoro' for c in d.values()), sum(c['dataset'] == 'femur' for c in d.values())) for p, d in (('practice', PRACTICE), ('test', TEST))},
                         dict(practice=(24, 28), test=(45, 30)))
        pairs = [(c['dataset'], c['subject'], frozenset(c['views'])) for d in (PRACTICE, TEST) for c in d.values()]
        self.assertEqual(len(pairs), len(set(pairs)))  # no pair twice, in either order
        self.assertFalse({(c['dataset'], c['subject']) for c in PRACTICE.values()} & {(c['dataset'], c['subject']) for c in TEST.values()})
        self.assertNotIn(('femur', 'subject04'), {(c['dataset'], c['subject']) for c in TEST.values()})
        for c in frozen['practice'] + frozen['test']:
            sets = (len(c['solids']) - 2) // 3
            self.assertEqual([s['part'] for s in c['solids']], ['wire', 'wire', *['screw', 'drill', 'blade'] * sets])
            self.assertEqual(sets, math.ceil(c['tries']['tools'] / exp81.TRIES))
            for version, (low, high) in exp81.SHARE.items():
                self.assertTrue(all(low <= s <= high for s in c['share'][version]), c['id'])
            for s in c['solids']:
                long, wide = np.array(s['long']), np.array(s['wide'])
                np.testing.assert_allclose([long @ long, wide @ wide, long @ wide], [1, 1, 0], atol=1e-5)

    def test_a_drawing_depends_on_the_pair_only_and_keeps_to_the_shares(self):
        cameras, landmarks = [camera(), camera(1.2)], np.array([[9.0, 0, 0], [-3, 0, 0]])
        one, two = (exp81.drawing('a', cameras, landmarks) for _ in range(2))
        self.assertEqual(one, two)
        self.assertNotEqual(one['solids'], exp81.drawing('b', cameras, landmarks)['solids'])
        for version, (low, high) in exp81.SHARE.items():
            for view, share in zip(cameras, one['share'][version], strict=True):
                self.assertTrue(low <= share <= high)
                self.assertAlmostEqual(exp81.light(exp81.content(one, version), view, 64)[1], share, delta=0.02)

    def test_each_x_ray_s_aim_is_its_middle_at_the_depth_of_the_bone(self):
        cameras, bone = [camera(), camera(1.2, 4.0, -2.0)], np.array([[20.0, 10, 0], [0, 10, 40]])
        for c, point in zip(cameras, exp81.aims(cameras, bone), strict=True):
            np.testing.assert_allclose(exp81.project(c, point[None]), [[0, 0]], atol=1e-9)
            _, d = exp81.rays(c, np.zeros(1))
            self.assertAlmostEqual(float((point - bone.mean(0)) @ d[0, 0]), 0.0)

    def test_versions(self):
        c = next(iter(PRACTICE.values()))
        self.assertEqual([exp81.content(c, v) for v in exp81.VERSIONS], [[], c['solids'][:2], c['solids']])

    def test_a_second_set_if_one_cannot_cover_enough(self):
        apart = [camera(size=128), camera(1.2, size=128)]
        found = exp81.drawing('c', apart, np.zeros((1, 3)))
        self.assertGreater(len(found['solids']), 5)
        self.assertTrue(all(exp81.SHARE['tools'][0] <= s <= exp81.SHARE['tools'][1] for s in found['share']['tools']))


class Comparison(unittest.TestCase):
    def test_the_volume_holds_every_solid_in_its_place(self):
        q, _ = np.linalg.qr(np.random.default_rng(5).normal(size=(3, 3)))
        solids = [solid('drill', (100, -40, 20), q[0], q[1]), solid('blade', (-80, 0, 0), q[1], q[2]), solid('screw', (0, 60, 0), q[2], q[0])]
        filled, affine = exp81.voxels(solids)
        for s in solids:
            p = exp81.PARTS[s['part']]
            volume = p['length'] * (math.pi * p['radius'] ** 2 if 'radius' in p else p['width'] * p['thickness'])
            index = np.argwhere(np.isclose(filled, p['mu']))
            points = index @ affine[:3, :3].T + affine[:3, 3]
            mine = points[np.linalg.norm(points - s['centre'], axis=1) < 70]
            np.testing.assert_allclose(mine.mean(0), s['centre'], atol=0.5)
            self.assertAlmostEqual(len(mine) / volume, 1, delta=0.05)
        edges = [filled[0], filled[-1], filled[:, 0], filled[:, -1], filled[:, :, 0], filled[:, :, -1]]
        self.assertFalse(any(e.any() for e in edges))

    def test_a_shift_is_found_and_a_mirrored_image_does_not_fit(self):
        a = np.zeros((64, 64))
        a[10:40, 20:24], a[30:34, 20:50] = 1, 0.5
        self.assertEqual(exp81.offset(a, a)[:2], (0, 0))
        self.assertEqual(exp81.offset(np.roll(a, (2, -3), (0, 1)), a)[:2], (2, -3))
        self.assertGreater(exp81.offset(a, a)[2], 0.999)
        self.assertLess(exp81.offset(a[:, ::-1], a)[2], 0.7)

    def test_the_verdict_of_the_check(self):
        good = dict(shift=[1, 0], fit=0.95, mirrored_fit=0.3)
        self.assertTrue(exp81.agrees(good))
        for change in (dict(shift=[2, 0]), dict(shift=[0, -2]), dict(fit=0.8), dict(mirrored_fit=0.96)):
            self.assertFalse(exp81.agrees(dict(good, **change)))


class Network(unittest.TestCase):
    def network(self, loss=lambda k: 1.0, smoke=False, study='network'):
        log = []

        class Patient:
            module, density, folder = None, None, Path('data/femur/subject01')

            def __init__(self, args):
                self.dataset, self.subject = args.case_id.split('-')

            def trainer(self, updates):
                log.append(('trainer', updates))
                return SimpleNamespace(step=lambda k, _: [dict(dgeo=loss(k))])

            def predict(self, trainer, views):
                log.append(('predict', self.folder.as_posix(), tuple(views)))
                return {v: dict(pose=np.eye(4).tolist(), mtre_mm=5.0) for v in views}

        def updates(patient, found):
            log.append(('updates', patient.folder.as_posix()))
            for poses in found.values():
                for s in poses.values():
                    s['update'] = [0.0] * 6
        with tempfile.TemporaryDirectory() as t, mock.patch.object(exp81, 'Operated', Patient), mock.patch('experiments.native_density_cache.density_patch', lambda *a: nullcontext()), \
                mock.patch.object(exp72, 'seed_all', lambda seed: log.append(('seed', seed))), mock.patch.object(exp73, 'add_updates', updates), \
                mock.patch.object(exp81, 'check_copy', lambda data, record, root, *a: log.append(('checked', root.as_posix()))):
            record = Path(t) / 'images.json'
            record.write_text(json.dumps(dict(images={v: {i: {} for i in FEMUR} for v in ('wires', 'tools')})))
            exp81.network(argparse.Namespace(case_id='femur-subject01', output=Path(t) / 'o', images=Path('im'), data_root=Path('data'), record=record, smoke=smoke, study=study))
            return log, {v: json.loads((Path(t) / 'o' / f'roster-{v}.json').read_text()) for v in exp81.VERSIONS}, json.loads((Path(t) / 'o' / 'network.json').read_text())

    def test_one_training_and_a_prediction_for_every_pair_and_version(self):
        log, rosters, record = self.network()
        self.assertEqual(log[:2], [('seed', 20261227), ('trainer', 2000)])
        self.assertEqual(sum(e[0] == 'trainer' for e in log), 1)
        for v, roster in rosters.items():
            self.assertEqual([c['id'] for c in roster['cases']], FEMUR)
            for c in roster['cases']:
                self.assertEqual({k: x for k, x in c.items() if k != 'starts'}, exp81.bare(PRACTICE[c['id']]))
                self.assertEqual((list(c['starts']), c['starts']['trained']['view'], c['starts']['trained']['init_mtre_mm']), (['trained'], c['views'][0], 5.0))
                where = 'data/femur/subject01' if v == 'none' else f"im/{v}/{c['id']}/femur/subject01"
                k = log.index(('predict', where, (c['views'][0],)))
                self.assertEqual(log[k + 1], ('updates', where))
                if v != 'none':
                    self.assertEqual(log[k - 1], ('checked', f"im/{v}/{c['id']}"))
        self.assertEqual((record['updates'], record['seed'], record['study']), (2000, 20261227, 'network'))
        self.assertEqual(self.network(study='taught')[2]['study'], 'taught')

    def test_only_the_taught_network_sees_instruments(self):
        for study, taught in (('network', False), ('taught', True)):
            with mock.patch.object(exp72.Patient, '__init__', lambda self, args: None), mock.patch.object(exp72.Patient, 'trainer', lambda self, updates, state: f'trainer {updates}'), \
                    mock.patch('experiments.exp81_remedies.teach') as teach:
                found = exp81.Operated(argparse.Namespace(case_id='femur-subject01', smoke=False, study=study)).trainer(2000)
            self.assertEqual((found, teach.mock_calls), ('trainer 2000', [mock.call('trainer 2000', exp81.SEED)] if taught else []))

    def test_only_the_planned_x_rays_are_read(self):
        for smoke, n in ((False, 28), (True, 1)):
            patient = object.__new__(exp81.Operated)
            patient.dataset, patient.subject, patient.folder, patient.cases = 'femur', 'subject01', Path('x'), exp81.patient_cases('femur-subject01', smoke)
            with mock.patch('experiments.learning_protocol.verify_development_inputs') as inputs, mock.patch('experiments.learning_protocol.verify_warp') as warp:
                views = patient.checked_views(Path('d'))
            self.assertEqual(views, sorted({v for i in FEMUR[:n] for v in PRACTICE[i]['views']}))
            inputs.assert_called_once_with(Path('d'), 'femur', 'subject01', views)
            warp.assert_called_once_with(Path('x/warp.txt'), 'femur', 'subject01')

    def test_a_training_that_diverges_is_refused(self):
        with self.assertRaises(ValueError):
            self.network(lambda k: float('nan') if k == 3 else 1.0)

    def test_the_trial_is_short(self):
        log, rosters, _ = self.network(smoke=True)
        self.assertEqual((log[1], [len(r['cases']) for r in rosters.values()]), (('trainer', exp81.TRIAL_UPDATES), [1, 1, 1]))


def roster_of(patient, version='none'):
    found = {'trained': {c['views'][0]: dict(pose=np.eye(4).tolist(), mtre_mm=9.0, update=[0.0] * 6) for c in PRACTICE.values()}}
    return dict(schema=exp81.SCHEMA, version=version, cases=[exp73.roster([exp81.bare(c)], found, ('trained',))['cases'][0] for c in PRACTICE.values() if f"{c['dataset']}-{c['subject']}" == patient])


class Search(unittest.TestCase):
    def test_the_worker_gets_the_start_the_renderer_and_the_altered_x_rays(self):
        case, last = PRACTICE[FEMUR[0]], [dict(view=v, size=s, left_out=0.1, losses=2, shifts=int(s == 128)) for s in (256, 128) for v in 'AB']
        for study, run in [('pair', r) for r in exp81.RUNS] + [('pair-taught', 'tools'), ('pair-mask', 'tools'), ('pair-both', 'none'), ('pair-both', 'tools-spatial')]:
            (version, arm), masked, log = exp81.RUNS[run], exp81.METHODS[study][1], []
            uses = last[:2] if arm == 'spatial-C64' else last

            @contextmanager
            def left_out(log=log, uses=uses):
                log.append('begin')
                yield lambda: uses
                log.append('end')
            seen, checked = {}, []

            def worker(a, seen=seen):
                from experiments.learning_protocol import verify_development_inputs
                verify_development_inputs(a.data_root, case['dataset'], case['subject'], case['views'])
                P = exp66.exp54_protocol()
                seen.update(P=P, starts=exp67.arm_starts(P, a.arm), case=exp67.view_case(a.case_id), a=a, log=list(log))
            with tempfile.TemporaryDirectory() as t, mock.patch.dict('os.environ'), mock.patch.object(exp66, 'worker', worker), mock.patch.object(exp66, 'exp54_protocol', exp66.exp54_protocol), \
                    mock.patch('experiments.learning_protocol.verify_development_inputs', lambda root, *a: checked.append(('original', root.as_posix(), *a))), \
                    mock.patch.object(exp81, 'check_copy', lambda data, record, root, *a: checked.append(('copy', data.as_posix(), record, root.as_posix(), *a))), \
                    mock.patch('experiments.exp81_remedies.metal_left_out', left_out):
                roster, record = Path(t) / 'roster.json', Path(t) / 'images.json'
                roster.write_text(json.dumps(roster_of('femur-subject01')))
                record.write_text(json.dumps(dict(images={v: {case['id']: f'record {v}'} for v in ('wires', 'tools')})))
                exp81.search(argparse.Namespace(case_id=case['id'], run=run, study=study, roster=roster, record=record, images=Path('im'), data_root=Path('data'), output=Path(t) / 'o'))
                written = json.loads((Path(t) / 'o/metal.json').read_text())['x_rays'] if masked else (Path(t) / 'o/metal.json').exists()
            self.assertEqual((seen['log'], log, written), (['begin'], ['begin', 'end'], uses) if masked else ([], [], False))
            where, rest = 'data' if version == 'none' else f"im/{version}/{case['id']}", (case['dataset'], case['subject'], case['views'])
            self.assertEqual((seen['a'].data_root.as_posix(), seen['a'].arm, seen['a'].smoke, seen['starts']), (where, arm, False, [('trained', 1)]))
            self.assertEqual(checked, [('original', 'data', *rest)] + ([] if version == 'none' else [('copy', 'data', f'record {version}', where, *rest)]))
            self.assertEqual(seen['case'][0], exp81.bare(case))
            self.assertEqual(exp73.comparable(seen['P']), exp81.expected_protocol())

    def test_the_search_is_the_paper_s(self):
        with exp67.use_study('views'):
            paper = json.loads(json.dumps(exp66.exp54_protocol()))
        mine = exp81.expected_protocol()
        self.assertEqual({k for k in paper if k not in ('sha256', 'exp67') and paper[k] != mine[k]}, {'tiers'})
        self.assertEqual([t[1:] for t in mine['tiers']], [t[1:] for t in paper['tiers'][:1]])
        self.assertEqual({v: a for v, a in exp81.RUNS.values()}['none'], 'hybrid-SDS-SH80')
        self.assertEqual(exp81.RUNS['tools-spatial'], ('tools', 'spatial-C64'))


class Chain(unittest.TestCase):
    def run_chain(self, study, case_id, smoke=False, fail=None, times=9):
        calls = []

        def child(args, command, output, *extra, module):
            calls.append((command, output.name, args.smoke, dict(zip(extra[::2], extra[1::2], strict=True)), output.parent.name))
            self.assertEqual((module, calls[-1][3].pop('--study')), (exp81.MODULE, study))
            return int(output.name == fail and sum(c[1] == fail for c in calls) <= times)
        with tempfile.TemporaryDirectory() as t, mock.patch.object(exp72, 'child', child), mock.patch.object(exp72, 'fetch_shared') as fetched:
            stage = 'smoke' if smoke else 'full'
            args = argparse.Namespace(study=study, case_id=case_id, smoke=smoke, output=Path(t) / 'out' / stage, data_root=Path(t) / 'data', gpu_index=0, cache_root=Path(t))
            try:
                exp81.run(args)
                stopped = False
            except SystemExit:
                stopped = True
            return calls, stopped, fetched.called, json.loads((args.output / study / case_id / 'complete.json').read_text()), Path(t)

    def test_a_network_task(self):
        for smoke in (True, False):
            calls, stopped, fetched, _, t = self.run_chain('network', 'femur-subject01', smoke)
            stage = 'smoke' if smoke else 'full'
            self.assertEqual([c[:3] for c in calls], [('images', 'images', smoke), ('network', 'network', smoke)])
            self.assertEqual((stopped, fetched), (False, True))
            self.assertEqual({c[3]['--images'] for c in calls}, {t / 'exp81-images' / stage})
            self.assertEqual(calls[1][3]['--record'], t / 'out' / stage / 'network/femur-subject01/images/images.json')
        calls, stopped, *_ = self.run_chain('network', 'femur-subject01', fail='images')
        self.assertEqual((len(calls), stopped), (1, True))  # no training without the images

    def test_the_network_trained_with_instruments_predicts_on_the_same_images(self):
        calls, stopped, fetched, _, t = self.run_chain('taught', 'femur-subject01')
        self.assertEqual(([c[:3] for c in calls], stopped, fetched), ([('network', 'network', False)], False, True))
        self.assertEqual((calls[0][3]['--images'], calls[0][3]['--record']), (t / 'exp81-images/full', t / 'out/full/network/femur-subject01/images/images.json'))

    def test_every_method_has_its_network(self):
        for study, (trained, _) in exp81.METHODS.items():
            calls, *_, t = self.run_chain(study, FEMUR[0])
            self.assertEqual([c[3]['--roster'] for c in calls], [t / f'out/full/{trained}/femur-subject01/network/roster-{v}.json' for v in exp81.VERSIONS])
            self.assertEqual({c[3]['--record'] for c in calls}, {t / 'out/full/network/femur-subject01/images/images.json'})

    def test_a_single_remedy_ends_when_a_limit_is_out_of_reach(self):
        for study, ends in (('pair-mask', True), ('pair-taught', True), ('pair-both', False), ('pair', False)):
            with mock.patch.object(exp81, 'out_of_reach', lambda output, s, study=study: s == study and output.name == 'full'):
                calls, stopped, _, done, _ = self.run_chain(study, FEMUR[0])
            self.assertEqual((len(calls), stopped, len(done['attempts'])), (0, False, 0) if ends else (3, False, 1))

    def test_when_a_limit_is_out_of_reach(self):
        def found(*lost, n=40, again=False, code=0):
            with tempfile.TemporaryDirectory() as t:
                for i in list(PRACTICE)[:n]:
                    folder, runs = Path(t) / 'pair-mask' / i, {v: code if (v, i) in lost else 0 for v in exp81.VERSIONS}
                    for v in (v for v, c in runs.items() if not c):
                        exp72.write(folder / ('again' if again else '') / v / 'result.json', dict(rows=[row(2.5 if (v, i) in lost else 1.0)]))
                    exp72.write(folder / 'complete.json', dict(attempts=[dict(none=1)] * again + [runs]))
                return exp81.out_of_reach(Path(t), 'pair-mask')
        for version, dataset, allowed in (('none', PELVIS, 1), ('none', FEMUR, 0), ('wires', PELVIS, 1), ('wires', FEMUR, 2), ('tools', PELVIS, 1), ('tools', FEMUR, 2)):
            for again, code in ((False, 0), (True, 0), (True, 1)):
                self.assertFalse(found(*((version, i) for i in dataset[:allowed]), again=again, code=code))
                self.assertTrue(found(*((version, i) for i in dataset[:allowed + 1]), again=again, code=code))
        self.assertFalse(found(n=0))

    def test_a_pair_is_one_process_per_version(self):
        for case_id, runs in ((FEMUR[0], ['none', 'wires', 'tools']), (next(iter(TEST)), ['none', 'wires', 'tools', 'tools-spatial'])):
            calls, stopped, _, _, t = self.run_chain('pair', case_id)
            self.assertEqual([(c[0], c[1], c[3]['--run']) for c in calls], [('search', r, r) for r in runs])
            case = exp81.every()[case_id]
            folder = t / 'out/full/network' / f"{case['dataset']}-{case['subject']}"
            self.assertEqual([c[3]['--roster'] for c in calls], [folder / 'network' / f'roster-{exp81.RUNS[r][0]}.json' for r in runs])
            self.assertEqual({(c[3]['--record'], c[3]['--images']) for c in calls}, {(folder / 'images/images.json', t / 'exp81-images/full')})
            self.assertFalse(stopped)

    def test_a_pair_with_a_stopped_process_runs_once_more_in_every_version(self):
        calls, stopped, _, done, _ = self.run_chain('pair', FEMUR[0], fail='wires', times=1)
        self.assertEqual([(c[1], c[4]) for c in calls], [(r, where) for where in (FEMUR[0], 'again') for r in ('none', 'wires', 'tools')])
        self.assertEqual((stopped, [a['wires'] for a in done['attempts']]), (False, [1, 0]))
        calls, stopped, _, done, _ = self.run_chain('pair', FEMUR[0], fail='wires')
        self.assertEqual((len(calls), stopped, len(done['attempts'])), (6, True, 2))

    def test_the_check_of_the_drawing(self):
        calls, stopped, *_ = self.run_chain('check', FEMUR[0], smoke=True)
        self.assertEqual(([c[:2] for c in calls], stopped), ([('check', 'check')], False))
        self.assertTrue(self.run_chain('check', FEMUR[0], smoke=True, fail='check')[1])


def row(final=1.0, start=9.0, status='complete'):
    return dict(tier='trained', init_mtre_mm=start, initial_delta=[np.eye(4).tolist()], status=status, final_mtre_mm=final if status == 'complete' else None)


def results(cases, **far):
    """Every pair solved, except the first ``n`` pairs of a run and data set: ``wires_femur=2``."""
    out = {r: {i: row() for i in cases} for r in exp81.run_names(next(iter(cases)))}
    for key, n in far.items():
        run, dataset = key.rsplit('_', 1)
        for i in [i for i, c in cases.items() if c['dataset'] == dataset][:n]:
            out[run.replace('_', '-')][i] = row(5.0)
    return out


class Rule(unittest.TestCase):
    def test_the_limits_of_the_plan(self):
        self.assertEqual([exp81.needed(d, n) for d, n in (('deepfluoro', 24), ('femur', 28), ('deepfluoro', 45), ('femur', 30))], [23, 26, 43, 27])
        for cases, pelvis, femur in ((PRACTICE, 1, 2), (TEST, 2, 3)):
            self.assertEqual(exp81.judge(results(cases, wires_deepfluoro=pelvis, wires_femur=femur), cases)['passed'], dict(wires=True, tools=True))
            self.assertEqual(exp81.judge(results(cases, wires_deepfluoro=pelvis + 1), cases)['passed'], dict(wires=False, tools=True))
            self.assertEqual(exp81.judge(results(cases, tools_femur=femur + 1), cases)['passed'], dict(wires=True, tools=False))

    def test_no_verdict_if_the_pairs_are_too_hard_without_instruments(self):
        out = exp81.judge(results(PRACTICE, none_deepfluoro=2), PRACTICE)
        self.assertEqual((out['passed'], out['reached']), (dict(wires=None, tools=None), dict(none=False, wires=True, tools=True)))

    def test_a_remedy_may_not_lose_pairs_without_instruments(self):
        for study, reached in (('pair', True), ('pair-both', False)):  # 28 of 28 femoral pairs were solved by the unchanged method
            out = exp81.judge(results(PRACTICE, none_femur=1), PRACTICE, study)
            self.assertEqual((out['reached']['none'], out['every_limit'], out['passed']['wires']), (reached, reached, True if reached else None))
        self.assertTrue(exp81.judge(results(PRACTICE, none_deepfluoro=1), PRACTICE, 'pair-both')['every_limit'])
        self.assertTrue(exp81.judge(results(TEST, none_femur=3), TEST, 'pair-both')['every_limit'])  # the test has the plan's limits only

    def test_a_remedy_that_ended_early(self):
        def first(n, **far):
            return {r: dict(list(rows.items())[:n]) for r, rows in results(PRACTICE, **far).items()}
        out = exp81.judge(first(10, tools_deepfluoro=2), PRACTICE, 'pair-mask')
        self.assertEqual((out['reached'], out['every_limit'], out['searched'], out['solved']['tools']['deepfluoro']), (dict(none=None, wires=None, tools=False), False, 10, [8, 10, 23]))  # None: pairs are missing
        for n, study, far in ((10, 'pair-mask', 1), (10, 'pair-both', 2), (10, 'pair', 2), (0, 'pair-mask', 0)):  # limits within reach; a method that must be searched in full; nothing
            with self.subTest(n=n, study=study), self.assertRaises(ValueError):
                exp81.judge(first(n, tools_deepfluoro=far), PRACTICE, study)

    def test_what_is_reported(self):
        r = results(TEST, wires_femur=2, tools_deepfluoro=3, tools_spatial_deepfluoro=10)
        r['none'][list(TEST)[0]] = row(4.0)
        out = exp81.judge(r, TEST)
        first = list(TEST)[:10]
        self.assertEqual(out['solved']['wires'], dict(deepfluoro=[45, 45, 43], femur=[28, 30, 27]))
        self.assertEqual(out['lost']['tools'], sorted(first[1:3]))  # the first pair is not solved without instruments either
        self.assertEqual(out['only_with']['wires'], [first[0]])
        self.assertEqual(out['largest_mm'], dict({'none': 4.0, 'wires': 5.0, 'tools': 5.0, 'tools-spatial': 5.0}))
        self.assertEqual(out['start_mm']['tools'], dict(deepfluoro=9.0, femur=9.0))
        self.assertEqual(sum(s for s, _ in out['patients']['tools'].values()), 72)
        self.assertEqual({k: out['renderers'][k] for k in ('only_fourier', 'only_spatial')}, dict(only_fourier=7, only_spatial=0))
        self.assertAlmostEqual(out['renderers']['p'], 2 * 0.5 ** 7)
        self.assertNotIn('renderers', exp81.judge(results(PRACTICE), PRACTICE))

    def test_exactly_2_mm_and_a_failed_search_are_not_solved(self):
        r = results(PRACTICE)
        r['none'][PELVIS[0]], r['none'][PELVIS[1]] = row(2.0), row(status='failed')
        self.assertEqual(exp81.judge(r, PRACTICE)['solved']['none']['deepfluoro'], [22, 24, 23])

    def test_missing_results_are_refused(self):
        r = results(PRACTICE)
        del r['tools'][FEMUR[0]]
        with self.assertRaises(ValueError):
            exp81.judge(r, PRACTICE)
        r = results(PRACTICE)
        del r['tools']
        with self.assertRaises(ValueError):
            exp81.judge(r, PRACTICE)

    def test_the_sign_test(self):
        self.assertEqual((exp81.sign_test(0, 0), exp81.sign_test(3, 3)), (1.0, 1.0))
        self.assertAlmostEqual(exp81.sign_test(1, 7), 2 * 9 / 256)


ORIGINAL = {e['path']: e['sha256'] for e in exp81.catalog().values()}


class Aggregate(unittest.TestCase):
    USED = [dict(view=v, size=s, left_out=0.1, losses=2, shifts=int(s == 128)) for s in (256, 128) for v in 'AB']

    def archive(self, path, change=lambda where, value: value, codes=lambda i: [{r: 0 for r in exp81.run_names(i)}], study='pair', made=None):
        made, patients, (trained, masked) = made or results(PRACTICE), ('deepfluoro-subject01', 'femur-subject01'), exp81.METHODS[study]
        with zipfile.ZipFile(path, 'w') as z:
            digests, images = {}, {v: {i: {x: dict(sha256=f'{v} {i} {x}', share=PRACTICE[i]['share'][v][k]) for k, x in enumerate(PRACTICE[i]['views'])} for i in PRACTICE} for v in ('wires', 'tools')}
            for p in patients:
                mine = {v: {i: x for i, x in d.items() if i in {c['id'] for c in roster_of(p)['cases']}} for v, d in images.items()}
                z.writestr(f'full/network/{p}/images/images.json', json.dumps(change(('images', p), json.loads(json.dumps(dict(images=mine))))))
                z.writestr(f'full/{trained}/{p}/network/network.json', json.dumps(change(('trained', p), dict(study=trained))))
                for v in exp81.VERSIONS:
                    text = json.dumps(change(('network', p, v), roster_of(p, v)))
                    z.writestr(f'full/{trained}/{p}/network/roster-{v}.json', text)
                    digests[p, v] = hashlib.sha256(text.encode()).hexdigest()
            for i, c in PRACTICE.items():
                attempts, p = codes(i), f"{c['dataset']}-{c['subject']}"
                if attempts is not None:
                    z.writestr(f'full/{study}/{i}/complete.json', json.dumps(dict(case_id=i, attempts=attempts)))
                for k, attempt in enumerate(attempts or []):
                    for r in (r for r, code in attempt.items() if not code):
                        version, arm = exp81.RUNS[r]
                        P = json.loads(json.dumps(exp81.expected_protocol()))
                        P['exp67']['roster_sha256'], P['sha256'] = digests[p, version], 'depends on the roster'
                        folder = f"{c['dataset']}/{c['subject']}/"
                        seen = {n: ORIGINAL[folder + n] for n in exp66.input_names(c)}
                        if version != 'none':
                            seen.update({f'xrays/{v}.dcm': images[version][i][v]['sha256'] for v in c['views']})
                        value = dict(case=exp81.bare(c), arm=arm, smoke=False, protocol=P, rows=[made[r][i]], gpu_uuid='g', source_archive_sha256='x', input_sha256=seen)
                        where = f"full/{study}/{i}/{'again/' if k else ''}{r}/"
                        z.writestr(where + 'result.json', json.dumps(change((i, r), json.loads(json.dumps(value)))))
                        if used := change(('metal', i, r), json.loads(json.dumps(self.USED)) if masked else []):
                            z.writestr(where + 'metal.json', json.dumps(dict(x_rays=used)))
            z.writestr('smoke/pair/x/complete.json', '{}')

    def read(self, change=lambda where, value: value, study='pair', **kw):
        with tempfile.TemporaryDirectory() as t:
            self.archive(Path(t) / 'r.zip', change, study=study, **kw)
            out = exp81.aggregate(argparse.Namespace(results=Path(t) / 'r.zip', out=Path(t) / 'o.json', source_sha256='x', phase='practice', study=study))
            self.assertEqual(json.loads((Path(t) / 'o.json').read_text(encoding='utf-8'))['passed'], out['passed'])
            return out

    def test_from_the_archive_to_the_verdict(self):
        out = self.read()
        self.assertEqual((out['passed'], out['phase'], out['repeated'], out['stopped'], out['gpus']), (dict(wires=True, tools=True), 'practice', [], {}, 1))
        self.assertEqual(out['rows'][FEMUR[0]]['tools'], dict(start_mm=9.0, final_mm=1.0))

    def test_a_process_that_stops_twice_is_unsolved_and_reported(self):
        def codes(i):
            good = {r: 0 for r in exp81.run_names(i)}
            return [dict(good, wires=1)] * 2 if i == FEMUR[1] else [dict(good, tools=1), good] if i == FEMUR[2] else [good]
        out = self.read(codes=codes)
        self.assertEqual((out['stopped'], out['repeated'], out['solved']['wires']['femur'][0]), ({FEMUR[1]: ['wires']}, [FEMUR[1], FEMUR[2]], 27))

    def test_a_pair_without_a_finished_task_is_refused(self):
        with self.assertRaises(ValueError):
            self.read(codes=lambda i: None if i == FEMUR[1] else [{r: 0 for r in exp81.run_names(i)}])
        with self.assertRaises(ValueError):  # the unchanged method never ends early
            self.read(codes=lambda i: [] if i == FEMUR[1] else [{r: 0 for r in exp81.run_names(i)}])

    def test_the_remedies(self):
        for study in exp81.METHODS:
            out = self.read(study=study)
            self.assertEqual((out['study'], out['every_limit'], out['searched']), (study, True, 52))
        ended = self.read(study='pair-mask', made=results(PRACTICE, tools_deepfluoro=2), codes=lambda i: [{r: 0 for r in exp81.VERSIONS}] if i in PELVIS[:5] else [])
        self.assertEqual((ended['every_limit'], ended['searched'], list(ended['rows'])), (False, 5, PELVIS[:5]))

    def test_another_network_or_search_than_the_study_s_is_refused(self):
        def network(where, value):
            return dict(study='network') if where == ('trained', 'femur-subject01') else value

        def no_mask(where, value):
            return [] if where == ('metal', FEMUR[0], 'tools') else value

        def a_mask(where, value):
            return self.USED if where == ('metal', FEMUR[0], 'tools') else value

        def unused(where, value):
            return [dict(u, losses=0) for u in value] if where == ('metal', FEMUR[0], 'tools') else value
        for study, change in (('pair-taught', network), ('pair-both', no_mask), ('pair-mask', unused), ('pair-taught', a_mask), ('pair', a_mask)):
            with self.subTest(study), self.assertRaises(ValueError):
                self.read(change, study)

    def test_results_of_other_images_searches_or_starts_are_refused(self):
        i = FEMUR[1]
        x = f"xrays/{PRACTICE[i]['views'][1]}.dcm"

        def moved(v):
            v['rows'][0]['initial_delta'][0][0][3] += 0.5
        edits = dict(the_unaltered_x_ray=lambda v: v['input_sha256'].update({x: ORIGINAL[f'femur/subject01/{x}']}), pose=lambda v: v['input_sha256'].update({x.replace('dcm', 'pt'): '0'}),
                     size=lambda v: v['protocol'].update(candidates=16), renderer=lambda v: v.update(arm='spatial-C64'), roster=lambda v: v['protocol']['exp67'].update(roster_sha256='0'), start=moved,
                     source=lambda v: v.update(source_archive_sha256='y'), gpu=lambda v: v.update(gpu_uuid='h'), case=lambda v: v['case'].update(seed=1))
        for name, edit in edits.items():
            def change(where, value, edit=edit):
                if where == (i, 'wires'):
                    edit(value)
                return value
            with self.subTest(name), self.assertRaises(ValueError):
                self.read(change)

    def test_another_drawing_or_list_of_pairs_is_refused(self):
        def share(where, value):
            if where == ('images', 'femur-subject01'):
                value['images']['tools'][FEMUR[0]][PRACTICE[FEMUR[0]]['views'][0]]['share'] += 0.02
            return value

        def fewer(where, value):
            if where == ('network', 'femur-subject01', 'tools'):
                value['cases'].pop()
            return value
        for change in (share, fewer):
            with self.assertRaises(ValueError):
                self.read(change)


class Launch(unittest.TestCase):
    def test_the_practice_job(self):
        self.assertNotIn('experiments.exp67_capture_studies', remote_exp81.BODY)
        self.assertIn(f"'{exp81.MODULE}', 'run'", remote_exp81.BODY)
        tasks, smoke = remote_exp81.tasks('practice'), remote_exp81.smoke()
        self.assertEqual(tasks[:2], [('network', 'deepfluoro-subject01'), ('network', 'femur-subject01')])
        self.assertEqual(sorted(i for s, i in tasks[2:]), sorted(PRACTICE))
        self.assertEqual([s for s, _ in smoke], ['check', 'check', 'network', 'pair'])  # nothing full starts before the drawing has been checked on both bones
        self.assertEqual({PRACTICE[i]['dataset'] for s, i in smoke if s == 'check'}, {'deepfluoro', 'femur'})
        self.assertLessEqual({s for s, _ in tasks + smoke}, set(remote_exp81.RESERVE_S))

    def test_the_remedies_job(self):
        tasks, smoke = remote_exp81.tasks('remedies'), remote_exp81.smoke('remedies')
        self.assertEqual(tasks[:4], [(s, p) for s in ('network', 'taught') for p in ('deepfluoro-subject01', 'femur-subject01')])
        self.assertEqual([s for s, _ in tasks[4:56]], ['pair-both'] * 52)
        self.assertEqual([s for s, _ in tasks[56:]], ['pair-mask', 'pair-taught'] * 52)
        for s in ('pair-both', 'pair-mask', 'pair-taught'):
            self.assertEqual(sorted(i for study, i in tasks if study == s), sorted(PRACTICE))
        self.assertEqual([s for s, _ in smoke], ['network', 'taught', 'pair-both'])
        self.assertLessEqual({s for s, _ in tasks + smoke}, set(remote_exp81.RESERVE_S))
        self.assertEqual(remote_exp81.inputs('remedies'), remote_exp81.inputs('practice'))

    def test_the_trial_pair_is_the_one_whose_images_the_trial_makes(self):
        for phase in remote_exp81.PHASES:
            (_, patient), (_, pair) = remote_exp81.smoke(phase)[-2:]
            self.assertEqual([c['id'] for c in exp81.patient_cases(patient, smoke=True)], [pair])

    def test_the_payload_holds_no_images_networks_or_credentials(self):
        for name in remote_exp81.EXTRAS:
            self.assertTrue((exp81.ROOT / name).is_file(), name)
            self.assertFalse(name.endswith(('.pt', '.pth', '.dcm', '.gz', '.png', '.zip')), name)

    def test_the_inputs_are_what_the_steps_read(self):
        for phase, cases in (('practice', PRACTICE), ('test', TEST)):
            names = set(remote_exp81.inputs(phase))
            trial = [PRACTICE[i] for s, i in remote_exp81.smoke() if s != 'network']
            self.assertEqual(names, {f"{c['dataset']}/{c['subject']}/{n}" for c in [*cases.values(), *trial] for n in ['warp.txt', *exp66.input_names(c)]})
            self.assertLessEqual(names, set(ORIGINAL))


if __name__ == '__main__':
    unittest.main()
