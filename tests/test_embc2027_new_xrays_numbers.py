"""Checks behind the EMBC 2027 paper's macros for the shorter search on new X-rays (synthetic inputs). covers: R1, R2"""
import copy
from pathlib import Path
import re
import tempfile
import unittest

from experiments import make_embc2027_new_xrays_numbers as nn


def pair(start=20.0, turn=5.0, final=1.0):
    return dict(start_mm=start, turn_deg=turn, final_mm=final)


def group(n, solved):
    return dict(n=n, full=solved, slim=solved, lost=0, only_slim=0)


def summary():
    start = lambda main, limit: dict(passed=True, main=main, apart=group(1, 0), lost_share_limit=limit, seconds=dict(full=9.04, slim=3.26))
    rows = {'deepfluoro_subject01_001-002': (pair(105.6), pair(140.0, 118.4, 130.0)), 'deepfluoro_subject02_001-002': (pair(), pair(90.0, 12.4)),
            'deepfluoro_subject04_001-002': (pair(), pair(130.0, 160.0, 125.0)), 'deepfluoro_subject05_001-002': (pair(), pair()),
            'deepfluoro_subject03_001-002': (pair(400.0, 3.0, 3.0), pair(30.0, 90.0, 3.0))}
    return dict(schema='DFVR-EXP75-NEW-XRAYS-1', failed_starts=0, repeated=[], stopped={}, gpus=1,
                starts=dict(trained=start(group(4, 4), 0.0201), public=start(group(4, 2), 0.0226)),
                nanodrr=dict(n=1, solved={s: dict(trained=1, public=1) for s in ('full', 'slim', 'nanodrr-full', 'nanodrr-slim')},
                             seconds={'full': 9.01, 'slim': 3.33, 'nanodrr-full': 27.55, 'nanodrr-slim': 6.72}, times_faster=dict(full=3.07, slim=2.02)),
                rows={k: {s: dict(trained=dict(t), public=dict(p)) for s in ('full', 'slim')} for k, (t, p) in rows.items()})


TRAINING = {'subject01': 60.0, 'subject02': 64.0, 'subject03': 900.0, 'subject04': 66.0, 'subject05': 70.0}


class Macros(unittest.TestCase):
    def test_values_as_printed(self):
        self.assertEqual(nn.macros(summary(), TRAINING), dict(
            NewN='4', NewTrained='4/4', NewPublic='2/4', NewLimit='2.1', NewPublicLimit='2.3', NewStart='106', NewTurned='118', NewReached='12', NewApart='0/1',
            NewFullTime='9.0', NewShortTime='3.3', NewNanoN='1', NewFullNano='27.6', NewShortNano='6.7', NewFullRatio='3.1', NewShortRatio='2.0', NewTraining='65'))

    def test_the_limit_is_never_rounded_down(self):
        s = summary()
        s['starts']['trained']['lost_share_limit'] = 0.02001
        self.assertEqual(nn.macros(s, TRAINING)['NewLimit'], '2.1')

    def test_refuses_what_the_text_does_not_say(self):
        def change(path, value):
            s = summary()
            at = s
            for key in path[:-1]:
                at = at[key]
            at[path[-1]] = value
            return s
        cases = {
            'schema': change(['schema'], 'x'), 'failed start': change(['failed_starts'], 1), 'repeat': change(['repeated'], ['a']), 'stopped': change(['stopped'], {'a': 1}),
            'two GPUs': change(['gpus'], 2), 'not passed': change(['starts', 'public', 'passed'], False), 'lost': change(['starts', 'trained', 'main', 'lost'], 1),
            'only the short one': change(['starts', 'public', 'main', 'only_slim'], 1), 'searches differ': change(['starts', 'public', 'main', 'slim'], 3),
            'subject03 differs': change(['starts', 'public', 'apart', 'slim'], 1), 'starts differ on subject03': change(['starts', 'public', 'apart'], group(1, 1)),
            'unsolved by NanoDRR': change(['nanodrr', 'solved', 'nanodrr-slim', 'public'], 0),
            'ten pairs take another time': change(['nanodrr', 'seconds', 'slim'], 3.4), 'counts not those of the rows': change(['starts', 'trained', 'main'], group(4, 3))}
        for name, bad in cases.items():
            with self.subTest(name), self.assertRaises(ValueError):
                nn.macros(bad, TRAINING)

    def test_input_stays_as_it_was(self):
        s = summary()
        before = copy.deepcopy(s)
        nn.macros(s, TRAINING)
        self.assertEqual(s, before)


class Files(unittest.TestCase):
    def test_committed_results_give_the_file_twice_the_same(self):
        with tempfile.TemporaryDirectory() as folder:
            texts = []
            for name in 'ab':
                nn.main(['--out', str(Path(folder) / name / 'n.tex')])
                texts.append((Path(folder) / name / 'n.tex').read_bytes())
        self.assertEqual(*texts)
        self.assertNotIn(b'\r', texts[0])
        self.assertEqual(len(re.findall(rb'^\\newcommand\{\\New[A-Za-z]+\}\{[^{}]+\}$', texts[0], re.M)), 17)
        self.assertIn(b'\\newcommand{\\NewTrained}{143/143}', texts[0])

    def test_refuses_other_files(self):
        with tempfile.TemporaryDirectory() as folder:
            other = Path(folder) / 'x'
            other.write_bytes(b'{}')
            for option in ('--summary', '--results'):
                with self.subTest(option), self.assertRaisesRegex(ValueError, 'SHA-256'):
                    nn.main([option, str(other), '--out', str(Path(folder) / 'n.tex')])
            self.assertFalse((Path(folder) / 'n.tex').exists())


if __name__ == '__main__':
    unittest.main()
