"""CPU checks for the frozen Q0S2 action-suffix diagnostic."""

import json
import math
from pathlib import Path
import sys
import unittest

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB / "adapters"))
import qat_action_suffix_probe as probe


class ActionSuffixProbeTest(unittest.TestCase):
    def test_exact_frozen_prompt_and_eight_captured_action_ids(self):
        frozen = json.loads(probe.FROZEN.read_text())
        capture = json.loads(probe.CAPTURE.read_text())
        prompt, output = probe.frozen_action_ids(frozen, capture)
        self.assertEqual(len(prompt), 2048)
        self.assertEqual(len(output), 8)
        self.assertEqual(output, [100, 45518, 107, 101, 48, 6639, 236787, 42422])
        capture["cases"][2]["selected"]["output_token_ids"] = output[:-1]
        with self.assertRaisesRegex(ValueError, "incomplete or changed"):
            probe.frozen_action_ids(frozen, capture)

    def test_action_positions_sign_and_boundaries(self):
        prefix = [-2.0] * 8
        full = prefix.copy()
        full[0] += 0.25
        full[4] -= 0.5
        result = probe.compare_actions(prefix, full)
        self.assertEqual(len(result["per_action"]), 8)
        self.assertEqual(result["per_action"][0]["selected_position"], 2048)
        self.assertEqual(result["per_action"][0]["prefix_length"], 2049)
        self.assertEqual(result["per_action"][4]["signed_delta_nats"], -0.5)
        self.assertEqual(result["per_action"][-1]["prefix_length"], 2056)
        self.assertEqual(result["max_action_index"], 4)
        self.assertAlmostEqual(result["mean_absolute_nats"], 0.75 / 8)
        self.assertFalse(result["within_provisional_action_limits"])

    def test_missing_and_nonfinite_scores_fail_closed(self):
        values = [-1.0] * 8
        with self.assertRaisesRegex(ValueError, "one prefix"):
            probe.compare_actions(values[:-1], values)
        values[3] = math.nan
        with self.assertRaisesRegex(ValueError, "Nonfinite"):
            probe.compare_actions(values, [-1.0] * 8)

    def test_manifest_is_guarded_and_no_update(self):
        manifest = json.loads((LAB / "experiments/Q0ACTIONSUFFIX/manifest.json").read_text())
        command = manifest["command"]
        self.assertIn("--nproc-per-node=6", command)
        self.assertEqual(command[command.index("--output-dir") + 1],
                         str(LAB / "experiments/Q0ACTIONSUFFIX"))
        self.assertEqual(manifest["frozen_cases_sha256"], probe.FROZEN_SHA256)
        self.assertEqual(manifest["capture_sha256"], probe.CAPTURE_SHA256)
        self.assertEqual(manifest["resource_request"]["physical_gpu_indices"], list(range(6)))
        request = manifest["resource_request"]
        self.assertEqual(request["per_gpu_peak_vram_gib_estimate_by_index"],
                         [23.0, 23.0, 21.0, 21.0, 21.0, 23.0])
        inventory = json.loads((LAB / "inventory/hardware.json").read_text())
        for index in (2, 3, 4):
            capacity_gib = inventory["gpus"][index]["memory_total_mib"] / 1024
            self.assertLess(request["per_gpu_peak_vram_gib_estimate_by_index"][index]
                            + request["per_gpu_reserve_gib"], capacity_gib)
        self.assertLessEqual(manifest["resource_request"]["timeout_seconds"], 1800)
        self.assertFalse(manifest["optimizer_step"])
        self.assertFalse(manifest["qualified_for_optimizer"])


if __name__ == "__main__":
    unittest.main()
