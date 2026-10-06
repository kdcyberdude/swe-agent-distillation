"""Same original bounded admission and changed algorithm/source controls."""

import copy
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "grpo_workstation_lab/adapters"))
sys.path.insert(0, str(ROOT / "grpo_workstation_lab/orchestration"))
import gemma_tiled_kernel_probe_v3 as probe
import gemma_tiled_kernel_launch_v3 as parent


class Candidate(unittest.TestCase):
    def test_real_frozen_source_and_pending_review_prevent_parent_admission(self):
        manifest = probe.load(probe.MANIFEST)
        probe.validate(manifest)
        with patch.object(probe, "validate", wraps=probe.validate), \
                patch.object(parent.lease_run, "launch") as called, self.assertRaisesRegex(ValueError, "Independent exact-byte review"):
            parent.launch()
        called.assert_not_called()
        self.assertFalse((probe.OUT / "parent_admission.json").exists())

    def test_precision_contract_original_cases_gates_and_versioned_globals(self):
        manifest = probe.load(probe.MANIFEST)
        for key, value in {"attention_work_dtype": "bfloat16", "bf16_input_output_preserved": False}.items():
            changed = copy.deepcopy(manifest)
            changed[key] = value
            changed["control_sha256"] = probe.control_sha(changed)
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "FP32 attention"):
                probe.validate(changed)
        self.assertEqual(probe.CASES, probe.controls.CASES)
        self.assertEqual(probe.GATE, probe.controls.GATE)
        self.assertEqual(probe.SEED, probe.controls.SEED)
        self.assertIs(probe.run.__globals__["validate"], probe.validate)
        self.assertIs(probe.run.__globals__["owned_lease"], probe.owned_lease)
        self.assertIs(parent.launch.__globals__["probe"], probe)
        self.assertIn("gemma_tiled_efficient_training_v2", probe.run.__code__.co_names)
        self.assertEqual(probe.owned_lease.__code__, probe.controls.owned_lease.__code__)


if __name__ == "__main__":
    unittest.main()
