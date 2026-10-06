"""CPU-only checks for bounded selected-token backward probe math and guards."""

import importlib.util
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "grpo_workstation_lab/adapters"))
sys.path.insert(0, str(ROOT / "benchmarks"))
spec = importlib.util.spec_from_file_location(
    "qat_backward_probe", ROOT / "grpo_workstation_lab/adapters/qat_backward_probe.py")
probe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(probe)
import resum_training as resum


class QATBackwardProbeTest(unittest.TestCase):
    def test_guard_requires_lease_and_pci_order(self):
        env = {"QAT_LAB_GPU_LEASE": "1", "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
               "CUDA_VISIBLE_DEVICES": "0,1,2,3,4,5", "WORLD_SIZE": "6"}
        with patch.dict(os.environ, env, clear=True):
            probe.require_lease(probe.BASE)
        with patch.dict(os.environ, {**env, "CUDA_DEVICE_ORDER": "FASTEST_FIRST"}, clear=True):
            with self.assertRaisesRegex(RuntimeError, "PCI_BUS_ID"):
                probe.require_lease(probe.BASE)

    def test_selected_logprob_and_hidden_gradient_match_dense_softcapped_reference(self):
        torch.manual_seed(4)
        head = torch.nn.Linear(7, 19, bias=False, dtype=torch.float32)
        hidden = torch.randn(8, 7, requires_grad=True)
        ids = torch.tensor([2, 3, 4, 5, 6, 7, 8, 9])
        positions = torch.tensor(probe.SELECTED_POSITIONS)
        _, result = probe.compare_reference(
            hidden, head, ids, positions, 3.0, resum.selected_logprobs,
            logprob_tolerance=1e-6, gradient_tolerance=1e-6)
        self.assertLess(result["max_abs_logprob_delta"], 1e-6)
        self.assertLess(result["max_relative_hidden_gradient_delta"], 1e-6)
        without_softcap = probe.dense_selected_reference(hidden, head, ids, positions, None)
        self.assertFalse(torch.equal(without_softcap.detach(),
                                     torch.tensor(result["reference_logprobs"])))

    def test_reference_mismatch_fails_closed(self):
        head = torch.nn.Linear(3, 11, bias=False)
        hidden = torch.randn(8, 3, requires_grad=True)
        ids = torch.tensor([1, 2, 3, 4, 5, 6, 7, 8])
        positions = torch.tensor(probe.SELECTED_POSITIONS)

        def wrong(*args, **kwargs):
            return probe.dense_selected_reference(hidden, head, ids, positions, 2.0) + 0.1

        with self.assertRaisesRegex(RuntimeError, "log-probability mismatch"):
            probe.compare_reference(hidden, head, ids, positions, 2.0, wrong)


if __name__ == "__main__":
    unittest.main()
