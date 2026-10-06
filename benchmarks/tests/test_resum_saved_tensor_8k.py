"""CPU checks for the bounded saved-tensor memory diagnostic."""

import importlib.util
import math
from pathlib import Path
import unittest

import torch


SCRIPT = Path(__file__).resolve().parents[1] / "patches/resum_saved_tensor_8k.py"
SPEC = importlib.util.spec_from_file_location("resum_saved_tensor_8k", SCRIPT)
diagnostic = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(diagnostic)


class SavedTensorDiagnosticTests(unittest.TestCase):
    def test_meter_preserves_forward_and_backward(self):
        x = torch.tensor([2.0, -3.0], requires_grad=True)
        stats = {}
        with diagnostic.measured_save_on_cpu(stats, min_host_available_gib=0):
            loss = x.square().sum()
        loss.backward()
        self.assertEqual(loss.item(), 13.0)
        self.assertTrue(torch.equal(x.grad, torch.tensor([4.0, -6.0])))
        self.assertEqual(stats["cuda_bytes"], 0)
        self.assertEqual(stats["cuda_tensors"], 0)

    def test_rank32_lora_starts_at_frozen_base_and_has_gradient(self):
        torch.manual_seed(7)
        base = torch.nn.Linear(8, 5, bias=False)
        base.weight.requires_grad_(False)
        wrapped = diagnostic.LoRALinear(base)
        self.assertEqual(wrapped.lora_A.weight.shape, (32, 8))
        self.assertEqual(wrapped.lora_B.weight.shape, (5, 32))
        self.assertEqual(wrapped.scaling, 2)
        x = torch.randn(4, 8)
        self.assertTrue(torch.equal(wrapped(x), base(x)))
        wrapped(x).square().sum().backward()
        self.assertIsNone(base.weight.grad)
        self.assertTrue(math.isfinite(wrapped.lora_B.weight.grad.norm().item()))
        self.assertGreater(wrapped.lora_B.weight.grad.norm().item(), 0)

    def test_host_available_is_positive(self):
        self.assertGreater(diagnostic.host_available_gib(), 0)


if __name__ == "__main__":
    unittest.main()
