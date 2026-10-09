"""Masked next-token targets must match ordinary causal cross entropy."""
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "benchmarks"))
import resum_training as resum


class MaskedLossTest(unittest.TestCase):
    def test_only_final_assistant_tokens_and_correct_shift(self):
        import torch
        torch.manual_seed(7)
        hidden = torch.randn(8, 5, requires_grad=True)
        head = torch.nn.Linear(5, 11, bias=False)
        head.requires_grad_(False)
        ids = torch.tensor([1, 3, 4, 7, 6, 3, 9, 2])
        positions = torch.arange(5, 8)
        actual = -resum.selected_logprobs(hidden, head, ids, positions, chunk_size=2, softcap=3.).mean()
        logits = head(hidden[:-1]).float()
        logits = 3 * torch.tanh(logits / 3)
        labels = ids[1:].clone()
        labels[:4] = -100
        expected = torch.nn.functional.cross_entropy(logits, labels)
        self.assertTrue(torch.allclose(actual, expected, atol=1e-7))
        actual.backward()
        self.assertTrue(torch.equal(hidden.grad[:4], torch.zeros_like(hidden.grad[:4])))
        self.assertIsNone(head.weight.grad)


if __name__ == "__main__":
    unittest.main()
