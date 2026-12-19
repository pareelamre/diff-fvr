"""Merging and counting checks behind the EMBC 2027 capture figures (synthetic inputs). covers: R1, R2"""
import unittest

from experiments import make_embc2027_capture_figures as cf

H, C, M = cf.HYBRID, cf.BASE, cf.MATCHED


def start(tier='far', init=1, delta=0.1, dataset='femur', case='femur_subject02_06-17', **arms):
    return (dataset, case, tier, init), dict(delta=delta, arms=arms)


class Merge(unittest.TestCase):
    def test_a_repeated_start_is_counted_once_per_arm(self):
        merged = cf.merge_starts(dict([start(**{H: True, C: False})]), dict([start(**{H: True, M: False}), start(init=3, **{H: False, M: False})]))
        self.assertEqual(len(merged), 2)
        self.assertEqual(merged[start()[0]], {H: True, C: False, M: False})

    def test_refuses_another_pose_or_outcome(self):
        for other in (start(delta=0.2, **{H: True}), start(**{H: False})):
            with self.assertRaisesRegex(ValueError, 'femur_subject02.*far'):
                cf.merge_starts(dict([start(**{H: True})]), dict([other]))


class Table(unittest.TestCase):
    def test_every_arm_keeps_its_own_denominator(self):
        merged = cf.merge_starts(dict([start(**{H: True, C: False})]), dict([start(**{H: True, M: False}), start(init=3, **{H: False, M: False})]))
        table = cf.tier_table(merged)['femur']['far']
        self.assertEqual(table, {H: (1, 2), C: (0, 1), M: (0, 2)})

    def test_an_arm_that_did_not_run_is_absent(self):
        self.assertNotIn(C, cf.tier_table(cf.merge_starts({}, dict([start('far-60', **{H: True})])))['femur']['far-60'])


class Planned(unittest.TestCase):
    CASES = ('femur_subject02_06-17', 'femur_subject03_09-20')

    def merged(self, keys):
        """One start per (case, init), with the arms given for it."""
        return {('femur', case, 'far-60', init): dict.fromkeys(arms, True) for (case, init), arms in keys.items()}

    def check(self, keys):
        cf.check_starts(self.merged(keys), {'femur': self.CASES}, {'femur': {'far-60': {H: 2, M: 1}}})

    def full(self):
        return {(case, init): (H, M) if init == 1 else (H,) for case in self.CASES for init in (1, 2)}

    def test_accepts_exactly_the_planned_starts(self):
        self.check(self.full())

    def test_refuses_a_missing_start(self):
        keys = self.full()
        del keys[self.CASES[0], 2]
        with self.assertRaisesRegex(ValueError, 'femur far-60'):
            self.check(keys)

    def test_refuses_another_start_at_the_same_count(self):
        keys = self.full()
        keys[self.CASES[0], 3] = keys.pop((self.CASES[0], 2))
        with self.assertRaisesRegex(ValueError, 'femur far-60'):
            self.check(keys)

    def test_refuses_arms_that_ran_different_starts(self):
        keys = self.full()
        keys[self.CASES[0], 1], keys[self.CASES[0], 2] = (H,), (H, M)
        with self.assertRaisesRegex(ValueError, 'femur far-60'):
            self.check(keys)

    def test_refuses_an_unplanned_tier(self):
        merged = self.merged(self.full()) | {('femur', self.CASES[0], 'far-90', 1): {H: True}}
        with self.assertRaisesRegex(ValueError, 'far-90'):
            cf.check_starts(merged, {'femur': self.CASES}, {'femur': {'far-60': {H: 2, M: 1}}})


def row(study='range', case='femur_subject02_06-17', tier='far', init=1, xvr=5.0, **arms):
    return dict(study=study, dataset='femur', case_id=case, tier=tier, init_idx=init, initial_delta=0.1, xvr_single_view_mtre_mm=xvr,
                arms={a: dict(success=ok) for a, ok in arms.items()})


class FollowUp(unittest.TestCase):
    def test_a_repeated_row_is_refused(self):
        with self.assertRaisesRegex(ValueError, 'twice'):
            cf.range_starts([row(**{H: True}), row(**{H: True})])

    def test_learned_starts_must_be_the_planned_ones_in_every_arm(self):
        arms = {H: True, C: False, M: False}
        rows = [row('views', tier=tier, **arms) for tier in ('native', 'fourier')]
        case = rows[0]['case_id']
        cf.check_learned(rows, (case,))
        for bad in (rows[:1], rows + rows[:1], [rows[0], row('views', tier='fourier', **{H: True, C: False})]):
            with self.assertRaisesRegex(ValueError, 'learned starts'):
                cf.check_learned(bad, (case,))

    def test_losses_to_a_spatial_arm_or_to_xvr_are_counted(self):
        merged = dict([(start()[0], {H: False, C: True})])
        self.assertEqual(cf.paired_losses(merged, []), 1)
        self.assertEqual(cf.paired_losses({}, [row('views', xvr=1.0, **{H: False, C: False}), row('views', xvr=1.0, **{H: True})]), 1)


class Rotation(unittest.TestCase):
    def test_splits_at_the_limit(self):
        rows = [dict(rotation_deg=d, ok=ok) for d, ok in ((5, True), (14.9, False), (15.0, True), (40, False))]
        self.assertEqual(cf.rotation_split(rows, cf.GRID_LIMIT_DEG), dict(below=(1, 2), above=(1, 2)))


if __name__ == '__main__':
    unittest.main()
