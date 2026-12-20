import os
import unittest
from unittest.mock import patch

from experiments.exp66_bone_pipeline import exp54_protocol, planned_starts, protocol_identity, start_seeds


class CaptureRangeFollowup(unittest.TestCase):
    def test_expanded_roster_is_distinct_and_pinned(self):
        case = {"subject": "subject02", "seed": 1000}
        with patch.dict(os.environ, DFVR_EXP66_CAPTURE="0"):
            original = exp54_protocol()
            old_seeds = {start_seeds(case, i, j)["start"] for i in range(2) for j in range(2)}
        with patch.dict(os.environ, DFVR_EXP66_CAPTURE="1"):
            new = exp54_protocol()
            new_seeds = {start_seeds(case, i, j)["start"] for i in range(4) for j in range(2)}
        self.assertEqual(len(planned_starts(original, False)), 4)
        self.assertEqual(len(planned_starts(new, False)), 8)
        self.assertEqual([t[0] for t in new["tiers"]], ["near", "bounded", "wide", "far"])
        self.assertEqual(len(new_seeds), 8)
        self.assertTrue(old_seeds.isdisjoint(new_seeds))
        self.assertNotEqual(protocol_identity(original), protocol_identity(new))
