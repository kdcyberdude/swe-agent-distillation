"""CPU common-row full-vocabulary reference without actual head weight loading."""

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'adapters'))
import genuine_outlier_common_head_5090_v1 as entry


class CommonHeadTests(unittest.TestCase):
    def test_all_batches_preserve_first_eight_and_full_vocab_normalization(self):
        import torch
        import torch.nn.functional as F
        torch.manual_seed(41)
        rows = torch.randn(8, 16, dtype=torch.bfloat16)
        weight = torch.randn(37, 16, dtype=torch.bfloat16)
        targets = torch.tensor([0, 3, 12, 36, 9, 1, 20, 28])
        with torch.no_grad():
            raw = F.linear(rows, weight)
            capped = torch.tanh(raw/30.)*30.
            expected = torch.log_softmax(capped.float(), dim=-1).gather(1, targets[:, None]).squeeze(1)
            for batch in (1, 8, 128):
                result = entry.head_details(rows, targets, lambda states: F.linear(states, weight), batch, 30.)
                torch.testing.assert_close(torch.tensor(result['selected_scores']), expected, rtol=0, atol=0)
                self.assertEqual(result['full_vocabulary_size'], 37)
                self.assertEqual(result['padding_rows'], 120 if batch == 128 else 0)
                self.assertEqual(result['direct_vs_frozen_scorer_max_abs'], 0.)
        self.assertFalse(torch.cuda.is_initialized())


if __name__ == '__main__':
    unittest.main()
