"""Partial-prefill regression with total_len already initialized to P."""
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "adapters"))
import native_autoregressive_trace_witness_v2 as witness


class PartialPrefillChecks(unittest.TestCase):
    def test_discarded_chunk_bypasses_action_witness_but_final_prefill_is_observed(self):
        import torch
        prompt_len = 12109
        sampler = SimpleNamespace(_grpo_trace_requests={"native": {"prompt_token_count": prompt_len}},
            req_states=SimpleNamespace(total_len=SimpleNamespace(gpu=torch.tensor([prompt_len])),
                prompt_len=SimpleNamespace(gpu=torch.tensor([prompt_len]))))
        batch = SimpleNamespace(req_ids=["native"], num_draft_tokens=0,
            positions=torch.tensor([2046, 2047]), logits_indices=torch.tensor([1]), idx_mapping_np=[0])
        discarded = SimpleNamespace(num_sampled=torch.tensor([0]))
        original = Mock(return_value=discarded)
        with patch.object(witness, "_observe_action", return_value="observed") as action:
            self.assertIs(witness.observe_native_call(original, sampler, None, batch), discarded)
            original.assert_called_once_with(sampler, None, batch)
            action.assert_not_called()
            batch.positions = torch.tensor([prompt_len - 1])
            batch.logits_indices = torch.tensor([0])
            self.assertEqual(witness.observe_native_call(original, sampler, None, batch), "observed")
            action.assert_called_once_with(original, sampler, None, batch)
        self.assertFalse(torch.cuda.is_initialized())


if __name__ == "__main__":
    unittest.main()
