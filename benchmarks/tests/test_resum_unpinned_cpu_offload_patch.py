"""CPU checks for the integrated opt-in unpinned saved-tensor probe."""

import importlib.util
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch


BENCHMARKS = Path(__file__).resolve().parents[1]
TRAINER = BENCHMARKS / "resum_training.py"


class UnpinnedOffloadPatchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec = importlib.util.spec_from_file_location("resum_unpinned_patch_test", TRAINER)
        cls.module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = cls.module
        spec.loader.exec_module(cls.module)

    @classmethod
    def tearDownClass(cls):
        sys.modules.pop("resum_unpinned_patch_test", None)

    def test_pinned_default_and_unpinned_hook_preserve_cpu_gradient(self):
        real = torch.autograd.graph.save_on_cpu
        for pinned in (True, False):
            x = torch.tensor([2.0, -3.0], requires_grad=True)
            stats = {}
            calls = []

            def capture(*, pin_memory):
                calls.append(pin_memory)
                return real(pin_memory=pin_memory)

            with mock.patch.object(torch.autograd.graph, "save_on_cpu", side_effect=capture), \
                 mock.patch.object(self.module, "host_available_gib", return_value=200):
                with self.module.measured_save_on_cpu(
                        stats, min_host_available_gib=32, pin_memory=pinned):
                    loss = x.square().sum()
                loss.backward()
            self.assertEqual(calls, [pinned])
            self.assertTrue(torch.equal(x.grad, torch.tensor([4.0, -6.0])))
            self.assertEqual(stats["cuda_bytes"], 0)

    def test_measured_hook_defaults_to_pinned(self):
        real = torch.autograd.graph.save_on_cpu
        calls = []

        def capture(*, pin_memory):
            calls.append(pin_memory)
            return real(pin_memory=pin_memory)

        with mock.patch.object(torch.autograd.graph, "save_on_cpu", side_effect=capture), \
             mock.patch.object(self.module, "host_available_gib", return_value=200):
            with self.module.measured_save_on_cpu({}, min_host_available_gib=32):
                pass
        self.assertEqual(calls, [True])

    def test_flag_is_probe_only_and_defaults_to_pinned(self):
        captured = []
        with mock.patch.object(self.module, "gpu_probe", captured.append), \
             mock.patch.object(sys, "argv", ["resum_training.py", "probe",
                                            "--probe-lengths", "32768",
                                            "--memory-diagnostic"]):
            self.module.main()
        self.assertFalse(captured[0].unpinned_cpu_offload)
        with mock.patch.object(self.module, "gpu_probe", captured.append), \
             mock.patch.object(sys, "argv", ["resum_training.py", "probe",
                                            "--probe-lengths", "32768",
                                            "--memory-diagnostic", "--unpinned-cpu-offload"]):
            self.module.main()
        self.assertTrue(captured[1].unpinned_cpu_offload)
        with mock.patch.object(sys, "argv", ["resum_training.py", "train-step",
                                               "--unpinned-cpu-offload"]), \
             mock.patch("sys.stderr"), self.assertRaises(SystemExit):
            self.module.main()

    def test_unpinned_requires_isolated_memory_diagnostic(self):
        args = SimpleNamespace(group_checkpoint_four=False, rank=32, alpha=64,
                               probe_lengths="8192", memory_diagnostic=False,
                               unpinned_cpu_offload=True, output=None,
                               min_host_available_gib=32, selected_tokens=256,
                               chunked_lora_delta=False, fsdp_cpu_offload_first_layers=0)
        with self.assertRaisesRegex(ValueError, "requires --memory-diagnostic"):
            self.module.gpu_probe(args)


if __name__ == "__main__":
    unittest.main()
