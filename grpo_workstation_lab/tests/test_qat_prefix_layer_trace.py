"""CPU-only checks for bounded BF16 layer trace and frozen input identity."""

import json
from pathlib import Path
import sys
import unittest

import torch

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB / "adapters"))
import qat_prefix_layer_trace as probe


class PrefixLayerTraceTest(unittest.TestCase):
    def test_stage_order_and_memory_bound(self):
        names = probe.stage_names()
        self.assertEqual(len(names), 68)
        self.assertEqual(names[:3], ["embedding", "layer_00.input_layernorm",
                                     "layer_00.attention"])
        self.assertEqual(names[-2:], ["layer_59.output", "final_norm"])
        baseline_bytes = len(names) * probe.PREFIX_LENGTH * 5376 * 2
        self.assertLess(baseline_bytes, 2**30)

    def test_first_difference_including_position_zero(self):
        short = torch.zeros(probe.PREFIX_LENGTH, 3, dtype=torch.bfloat16)
        extended = short.clone()
        extended[0, 1] = 0.5
        extended[1300, 2] = -1
        result = probe.difference_metrics(short, extended)
        self.assertEqual(result["first_divergent_position_0based"], 0)
        self.assertEqual(result["max_position_0based"], 1300)
        self.assertEqual(result["max_abs_bf16"], 1)
        self.assertAlmostEqual(result["mean_abs_bf16"], 1.5 / short.numel())
        self.assertIsNone(probe.difference_metrics(short, short)["first_divergent_position_0based"])

    def test_nonfinite_and_shape_rejected(self):
        short = torch.zeros(probe.PREFIX_LENGTH, 2, dtype=torch.bfloat16)
        with self.assertRaisesRegex(ValueError, "shapes"):
            probe.difference_metrics(short, short[:-1])
        bad = short.clone()
        bad[1, 0] = float("nan")
        with self.assertRaisesRegex(ValueError, "Nonfinite"):
            probe.difference_metrics(short, bad)

    def test_captures_only_shared_bf16_positions(self):
        full = torch.zeros(1, probe.EXTENDED_LENGTH, 2, dtype=torch.bfloat16)
        selected = probe.shared_states((full, None), probe.EXTENDED_LENGTH)
        self.assertEqual(tuple(selected.shape), (probe.PREFIX_LENGTH, 2))
        full[0, 0, 0] = 1
        self.assertEqual(selected[0, 0], 0)
        with self.assertRaisesRegex(ValueError, "BF16"):
            probe.shared_states(full.float(), probe.EXTENDED_LENGTH)

    def test_mask_samples_actual_rows_and_position_ids(self):
        length = probe.EXTENDED_LENGTH
        mask = torch.tril(torch.ones(length, length, dtype=torch.bool)).reshape(1, 1, length, length)
        positions = torch.arange(length).reshape(1, -1)
        result = probe.mask_snapshot(mask, positions, length)
        self.assertEqual(result["mask_shape"], [1, 1, length, length])
        self.assertEqual([row["position_id"] for row in result["positions"]], [694, 938, 944])
        self.assertEqual([row["last_allowed_key_0based"] for row in result["positions"]],
                         [694, 938, 944])
        self.assertTrue(all(row["future_allowed_key_count"] == 0 for row in result["positions"]))
        absent = probe.mask_snapshot(None, positions, length)
        self.assertIn("absent", absent["positions"][0]["allowed_keys_unavailable_reason"])

    def test_paired_hooks_find_first_stage_and_remove_themselves(self):
        class Attention(torch.nn.Module):
            def forward(self, value):
                return value + (value.shape[1] == probe.EXTENDED_LENGTH), None

        class FirstLayer(torch.nn.Module):
            def __init__(self):
                super().__init__()
                for name in ("input_layernorm", "post_attention_layernorm",
                             "pre_feedforward_layernorm", "mlp", "post_feedforward_layernorm"):
                    setattr(self, name, torch.nn.Identity())
                self.self_attn = Attention()

            def forward(self, value, **_kwargs):
                value = self.input_layernorm(value)
                value, _ = self.self_attn(value)
                value = self.post_attention_layernorm(value)
                value = self.pre_feedforward_layernorm(value)
                value = self.mlp(value)
                return self.post_feedforward_layernorm(value)

        class Policy(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.text_model = torch.nn.Module()
                self.text_model.embed_tokens = torch.nn.Embedding(2, 3, dtype=torch.bfloat16)
                self.text_model.layers = torch.nn.ModuleList([FirstLayer(), torch.nn.Identity()])
                self.text_model.norm = torch.nn.Identity()

            def forward(self, ids):
                value = self.text_model.embed_tokens(ids)
                positions = torch.arange(ids.shape[1]).reshape(1, -1)
                value = self.text_model.layers[0](value, position_ids=positions, attention_mask=None)
                value = self.text_model.layers[1](value)
                return self.text_model.norm(value)

        policy = Policy()
        short = torch.zeros(probe.PREFIX_LENGTH, dtype=torch.long)
        extended = torch.zeros(probe.EXTENDED_LENGTH, dtype=torch.long)
        stages, masks = probe.trace_pair(policy, short, extended)
        self.assertEqual([row["name"] for row in stages], probe.stage_names(2))
        self.assertEqual(next(row["name"] for row in stages if row["max_abs_bf16"]),
                         "layer_00.attention")
        self.assertEqual(stages[2]["first_divergent_position_0based"], 0)
        self.assertEqual(masks["short"]["positions"][0]["position_id"], 694)
        self.assertEqual(len(policy.text_model.embed_tokens._forward_hooks), 0)

    def test_manifest_pins_inputs_and_no_update(self):
        manifest = json.loads((LAB / "experiments/Q0PREFIXLAYER/manifest.json").read_text())
        command = manifest["command"]
        self.assertIn("--nproc-per-node=6", command)
        self.assertEqual(manifest["frozen_cases_sha256"], probe.FROZEN_SHA256)
        self.assertEqual(manifest["capture_sha256"], probe.CAPTURE_SHA256)
        self.assertEqual(manifest["resource_request"]["physical_gpu_indices"], list(range(6)))
        self.assertFalse(manifest["optimizer_step"])
        self.assertFalse(manifest["qualified_for_optimizer"])


if __name__ == "__main__":
    unittest.main()
