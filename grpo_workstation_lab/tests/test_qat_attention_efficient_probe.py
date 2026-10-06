"""CPU-only contract checks for the guarded Gemma4 FlexAttention probe."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
import unittest


LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB / "adapters"))
import qat_attention_efficient_probe as probe


class QATAttentionEfficientProbeTest(unittest.TestCase):
    def test_fixed_eight_token_and_source_guard(self):
        probe.validate_args(argparse.Namespace(base=probe.BASE, max_seconds=1800))
        with self.assertRaisesRegex(ValueError, "1..1800"):
            probe.validate_args(argparse.Namespace(base=probe.BASE, max_seconds=1801))
        with self.assertRaisesRegex(ValueError, "exact local"):
            probe.validate_args(argparse.Namespace(base=Path("/tmp/other"), max_seconds=1800))
        self.assertEqual(probe.LENGTH, 8)


    def test_root_reference_screen_uses_same_architecture(self):
        exact = probe.compare_to_root(probe.REFERENCE_LOGPROBS["5090"], "5090")
        self.assertTrue(exact["provisional_screen_pass"])
        other = probe.compare_to_root(probe.REFERENCE_LOGPROBS["4090"], "5090")
        self.assertFalse(other["provisional_screen_pass"])
        self.assertGreater(other["max_abs_delta"], 0.10)


    def test_layer_mask_sequence_requires_every_block_mask(self):
        kinds = ["sliding_attention"] * 50 + ["full_attention"] * 10
        rows = [{"index": i, "layer_type": kind, "mask_type": "BlockMask"}
                for i, kind in enumerate(kinds)]
        probe.check_masks(rows, kinds)
        with self.assertRaisesRegex(RuntimeError, "Flex mask mismatch"):
            probe.check_masks(rows[:-1] + [{**rows[-1], "mask_type": "Tensor"}], kinds)
        with self.assertRaisesRegex(RuntimeError, "Incomplete"):
            probe.check_masks(rows[:-1], kinds)

    def test_flex_mask_hook_preserves_root_kernel_options(self):
        import torch

        class Text(torch.nn.Module):
            def forward(self, input_ids, use_cache=False, kernel_options=None, attention_mask=None):
                self.assert_mask = attention_mask
                return input_ids.float()

        class Policy(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.text_model = Text()

            def forward(self, input_ids):
                return self.text_model(input_ids=input_ids, use_cache=False,
                                       kernel_options={"num_stages": 1})

        ids = torch.tensor([[1, 2, 3]])
        mask = torch.ones_like(ids)
        policy = Policy()
        seen = []
        handle = policy.text_model.register_forward_pre_hook(
            probe.inject_flex_mask(ids, mask, seen, {"num_stages": 1}), with_kwargs=True)
        try:
            policy(ids)
        finally:
            handle.remove()
        self.assertEqual(seen, [True])
        self.assertIs(policy.text_model.assert_mask, mask)
        with self.assertRaisesRegex(RuntimeError, "Unexpected"):
            probe.inject_flex_mask(ids, mask, [], {"num_stages": 1})(
                None, (), {"input_ids": ids, "use_cache": False})


    def test_installed_gemma4_flex_mask_api_and_checkpoint_topology(self):
        import torch
        sys.path.insert(0, str(probe.ROOT / "benchmarks"))
        import resum_training as resum
        from transformers.integrations import flex_attention
        from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS

        policy = resum.make_policy(probe.BASE, rank=32, alpha=64, attention_backend="flex_attention")
        self.assertEqual(policy.config.sliding_window, 1024)
        self.assertEqual(policy.config.layer_types.count("sliding_attention"), 50)
        self.assertEqual(policy.config.layer_types.count("full_attention"), 10)
        self.assertEqual(policy.config.attention_dropout, 0)
        self.assertTrue(callable(flex_attention.compile_friendly_flex_attention))
        self.assertTrue(callable(ALL_MASK_ATTENTION_FUNCTIONS["flex_attention"]))
        self.assertEqual(resum.FLEX_KERNEL_OPTIONS["num_stages"], 1)
        self.assertEqual(resum.FLEX_KERNEL_OPTIONS["BLOCK_M"], 32)
        self.assertTrue(torch.__version__.startswith("2.13.0"))

    def test_manifest_is_bounded_and_pins_probe(self):
        manifest = json.loads((LAB / "experiments/Q0AEFFICIENT/manifest.json").read_text())
        script = LAB / "adapters/qat_attention_efficient_probe.py"
        self.assertEqual(manifest["code_sha256"]["grpo_workstation_lab/adapters/qat_attention_efficient_probe.py"],
                         hashlib.sha256(script.read_bytes()).hexdigest())
        self.assertEqual(manifest["sequence_tokens"], 8)
        self.assertEqual(manifest["selected_positions"], [6, 7])
        self.assertEqual(manifest["attention_backend"], "flex_attention")
        self.assertFalse(manifest["optimizer_step"])
        self.assertEqual(manifest["resource_request"]["excluded_gpu_index"], 6)
        request = manifest["resource_request"]
        self.assertLess(max(request["per_gpu_peak_vram_gib_estimate_by_index"][2:5]) +
                        request["per_gpu_reserve_gib"], 23)


if __name__ == "__main__":
    unittest.main()
