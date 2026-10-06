"""CPU checks for staged QAT attention qualification guards."""

import argparse
import sys
from pathlib import Path
import unittest
from unittest.mock import Mock

import torch


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "grpo_workstation_lab/adapters"))
import qat_attention_probe as probe


class AttentionProbeTest(unittest.TestCase):
    def test_checkpointing_diagnostic_changes_only_enable_call(self):
        policy = Mock()
        self.assertFalse(probe.configure_gradient_checkpointing(policy, disabled=True))
        policy.text_model.gradient_checkpointing_enable.assert_not_called()
        self.assertTrue(probe.configure_gradient_checkpointing(policy, disabled=False))
        policy.text_model.gradient_checkpointing_enable.assert_called_once_with(
            gradient_checkpointing_kwargs={"use_reentrant": False})

    def test_stage_and_deadline_guards(self):
        args = argparse.Namespace(base=probe.BASE, mode="long", max_seconds=1800,
                                  allow_long=False)
        with self.assertRaisesRegex(ValueError, "allow-long"):
            probe.validate_args(args)
        args.allow_long = True
        probe.validate_args(args)
        args.max_seconds = 1801
        with self.assertRaisesRegex(ValueError, "1800"):
            probe.validate_args(args)
        with self.assertRaises(TimeoutError):
            probe.check_deadline(0, 1)

    def test_sliding_boundary_and_mask_types(self):
        config = argparse.Namespace(layer_types=["sliding_attention"] * 50 +
                                    ["full_attention"] * 10, sliding_window=1024)
        self.assertEqual(probe.mask_contract(config)["sliding_window"], 1024)
        config.sliding_window = 2048
        with self.assertRaisesRegex(RuntimeError, "topology"):
            probe.mask_contract(config)
        with self.assertRaisesRegex(RuntimeError, "lost its boundary"):
            probe.check_backend_mask(None, "sdpa", "sliding_attention", 1025)
        with self.assertRaisesRegex(RuntimeError, "Expected SDPA tensor"):
            probe.check_backend_mask(object(), "sdpa", "full_attention", 1025)
        probe.check_backend_mask(torch.ones(1), "sdpa", "sliding_attention", 1025)
        BlockMask = type("BlockMask", (), {})
        probe.check_backend_mask(BlockMask(), "flex_attention", "sliding_attention", 1025)
        with self.assertRaisesRegex(RuntimeError, "Expected Flex BlockMask"):
            probe.check_backend_mask(torch.ones(1), "flex_attention", "sliding_attention", 1025)

    def test_selected_positions_cross_boundary(self):
        self.assertEqual(probe.selected_positions(8), (6, 7))
        self.assertEqual(probe.selected_positions(1025), (1023, 1024))
        self.assertEqual(probe.selected_positions(2048), (2046, 2047))


if __name__ == "__main__":
    unittest.main()
