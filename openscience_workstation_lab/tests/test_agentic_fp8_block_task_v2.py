"""CPU-only checks for the versioned dynamic FP8-block W8A8 task gate."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

LAB = Path(__file__).resolve().parents[1]
ROOT = LAB.parent
sys.path.insert(0, str(LAB / "adapters"))
import agentic_fp8_block_task_v2 as task


class FP8BlockTaskV2(unittest.TestCase):
    def test_exact_source_and_runner_contract(self):
        manifest = json.loads(task.MANIFEST.read_text())
        task.validate(manifest)
        self.assertEqual(manifest["server_argv"][manifest["server_argv"].index("--quantization") + 1],
                         "fp8_per_block")
        self.assertEqual(manifest["server_argv"][manifest["server_argv"].index("--linear-backend") + 1],
                         "triton")
        self.assertEqual(manifest["runner_argv"], task.runner_args())
        self.assertEqual(manifest["resource_request"]["physical_gpu_indices"], [2, 3, 4])
        self.assertEqual(manifest["resource_request"]["docker_slots"], 1)
        self.assertEqual(manifest["episode_deadline_seconds"], 900)
        self.assertEqual(manifest["runner_argv"][manifest["runner_argv"].index("--max-output-tokens") + 1], "65536")
        self.assertNotIn("--max-steps", manifest["runner_argv"])
        self.assertNotIn("--temperature", manifest["runner_argv"])

    def test_source_drift_fails_closed(self):
        with patch.object(task, "digest", return_value="0" * 64):
            with self.assertRaisesRegex(RuntimeError, "Source drift"):
                task.validate(json.loads(task.MANIFEST.read_text()))

    def test_live_kernel_and_module_coverage_gate(self):
        saved = (ROOT / "openscience_workstation_lab/experiments/AGENTICFP8TASK4/server.log").read_text()
        block = saved.replace("Fp8PtpcOnlineLinearMethod", "Fp8PerBlockOnlineLinearMethod")
        block = block.replace("CutlassFP8ScaledMMLinearKernel", "TritonFp8BlockScaledMMKernel")
        block = block.replace("fp8_per_channel", "fp8_per_block")
        block = block.replace("fp8_per_channel_static", "fp8_per_block_static")
        row = task.check_live_block_load(block)
        self.assertEqual(row["kernels"], ["TritonFp8BlockScaledMMKernel"])
        self.assertEqual(row["pp_quantized_layers"], {0: 210, 1: 215, 2: 209})
        self.assertEqual(row["runtime_path"], "W8A8_block")
        repeated_triton = block + "\n(Worker_PP2 pid=999) Selected TritonFp8BlockScaledMMKernel for Fp8PerBlockOnlineLinearMethod\n"
        self.assertEqual(task.check_live_block_load(repeated_triton)["kernels"],
                         ["TritonFp8BlockScaledMMKernel"])
        marlin = block.replace("TritonFp8BlockScaledMMKernel", "MarlinFP8ScaledMMLinearKernel")
        mixed = block + "\n(Worker_PP2 pid=999) Selected MarlinFP8ScaledMMLinearKernel for Fp8PerBlockOnlineLinearMethod\n"
        cutlass = block.replace("TritonFp8BlockScaledMMKernel", "CutlassFp8BlockScaledMMKernel")
        mixed_cutlass = block + "\n(Worker_PP2 pid=999) Selected CutlassFp8BlockScaledMMKernel for Fp8PerBlockOnlineLinearMethod\n"
        for bad in (marlin, mixed, cutlass, mixed_cutlass):
            with self.subTest(kernel_case=bad[-100:]), self.assertRaisesRegex(RuntimeError, "kernel"):
                task.check_live_block_load(bad)
        for bad in (block.replace("TritonFp8BlockScaledMMKernel", "UnknownKernel"),
                    block.replace("linear_attn.in_proj_ba:", "missing_ba:", 1),
                    block.replace("Quantized 210 layers", "Quantized 209 layers"),
                    block.replace("fp8_per_block_static", "fp8_per_channel_static", 1),
                    block.replace("linear_attn.in_proj_ba: 17", "linear_attn.in_proj_ba: 16", 1)):
            with self.subTest(case=bad[:50]), self.assertRaises(RuntimeError):
                task.check_live_block_load(bad)

    def test_match_budget_and_quantization_are_distinct(self):
        self.assertTrue(task.matched_budget({"max_steps": None,
            "max_output_tokens_per_call": 65536,
            "sampling": {"temperature": None, "top_p": None, "seed": None},
            "tool_timeout_seconds": None}))
        self.assertFalse(task.matched_budget({"max_steps": 8,
            "max_output_tokens_per_call": 65536,
            "sampling": {"temperature": None, "top_p": None, "seed": None},
            "tool_timeout_seconds": None}))
        self.assertNotIn("fp8_per_channel", task.SERVER_ARGS)
        self.assertIn("fp8_per_block", task.SERVER_ARGS)


if __name__ == "__main__":
    unittest.main()
