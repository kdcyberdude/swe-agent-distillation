"""CPU-only shape, comparison, sentinel, and lease checks for QAT architecture probe."""

import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "grpo_workstation_lab/adapters"))
import qat_arch_parity as probe


class QATArchParityTest(unittest.TestCase):
    def test_stage_order_and_selected_states(self):
        self.assertEqual(len(probe.stage_names()), 182)
        self.assertEqual(probe.stage_names()[:4], ["embedding", "layer_00.attention",
                                                   "layer_00.mlp", "layer_00.output"])
        states = torch.arange(8 * 3).reshape(1, 8, 3)
        self.assertTrue(torch.equal(probe.selected_tensor((states, None)), states[:, (4, 6)]))
        with self.assertRaisesRegex(ValueError, "shape"):
            probe.selected_tensor(states[:, :7])

    def test_pair_metrics_localize_first_difference_and_groups(self):
        names = probe.stage_names(2)
        traces = torch.zeros(6, len(names), 2, 4, dtype=torch.bfloat16)
        traces[2:5, 2, 0, 0] = 0.125
        pairs = probe.pair_metrics(traces, names)
        self.assertEqual(len(pairs), 15)
        within_5090 = next(pair for pair in pairs if pair["ranks"] == [0, 1])
        within_4090 = next(pair for pair in pairs if pair["ranks"] == [2, 3])
        cross = next(pair for pair in pairs if pair["ranks"] == [0, 2])
        self.assertIsNone(within_5090["first_nonzero_stage"])
        self.assertIsNone(within_4090["first_nonzero_stage"])
        self.assertEqual(cross["group"], "cross_arch")
        self.assertEqual(cross["first_above_abs_screen_stage"], names[2])
        self.assertAlmostEqual(cross["stages"][2]["max_abs"], 0.125)

    def test_sentinel_exact_tiles(self):
        weight = torch.arange(20 * 20, dtype=torch.bfloat16).reshape(20, 20)
        original = probe.weight_sentinel(weight)
        weight[0, 0] += 1
        self.assertNotEqual(probe.weight_sentinel(weight)["tile_sha256"], original["tile_sha256"])

    def test_checkpoint_projection_layout(self):
        sys.path.insert(0, str(ROOT / "benchmarks"))
        import resum_training as resum

        policy = resum.make_policy(probe.BASE, rank=32, alpha=64, attention_backend="sdpa")
        adapters = [(index, name) for index, layer in enumerate(policy.text_model.layers)
                    for name in ("q_proj", "v_proj")
                    if hasattr(getattr(layer.self_attn, name), "lora_B")]
        self.assertEqual(len(adapters), 110)
        self.assertIn((58, "v_proj"), adapters)
        self.assertNotIn((59, "v_proj"), adapters)

    def test_lease_rejects_wrong_order(self):
        env = {"QAT_LAB_GPU_LEASE": "1", "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
               "CUDA_VISIBLE_DEVICES": "0,1,2,3,4,5", "WORLD_SIZE": "6"}
        with patch.dict(os.environ, env, clear=True):
            probe.require_lease(probe.BASE)
        with patch.dict(os.environ, {**env, "CUDA_DEVICE_ORDER": "FASTEST_FIRST"}, clear=True):
            with self.assertRaisesRegex(RuntimeError, "PCI_BUS_ID"):
                probe.require_lease(probe.BASE)


if __name__ == "__main__":
    unittest.main()
