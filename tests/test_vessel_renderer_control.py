import copy
import unittest

import test_vessel_pipeline
from experiments.vessel_pipeline import CONTROL, validate_control


class VesselRendererControlTests(unittest.TestCase):
    def test_control_uses_same_starts_and_retains_failed_trials(self):
        baseline, hybrid = test_vessel_pipeline.VesselPipelineTests().pair()
        control = dict(copy.deepcopy(baseline), arm=CONTROL, worker_wall_s=26)
        out = validate_control(baseline, hybrid, control)
        self.assertEqual(out["success"][CONTROL], 4)
        self.assertEqual(out["control_worker_speedup"], 2)
        control["rows"][0].update(status="failed", final_mtre_mm=None)
        out = validate_control(baseline, hybrid, control)
        self.assertEqual(out["n"], 4)
        self.assertEqual(out["success"][CONTROL], 3)
        self.assertIsNone(out["control_worker_speedup"])
        control["rows"][1]["initial_sha256"] = "different"
        with self.assertRaisesRegex(ValueError, "Starting pose"):
            validate_control(baseline, hybrid, control)
