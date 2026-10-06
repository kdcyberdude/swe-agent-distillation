"""Narrow V2 hardware-scope/error check; original kernel review reused."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB / 'tests'))
import torch
import test_persistent_MLP_input_vjp_megakernel_v2 as author


class Peer(unittest.TestCase):
    def test_hardware_queries_use_operand_context_before_warmup(self):
        checked = []
        class Scoped(author.CUDAProxy):
            def get_device_capability(self, device):
                assert self.current == device.index == 5
                checked.append('capability'); return super().get_device_capability(device)
            def get_device_properties(self, device):
                assert self.current == device.index == 5
                checked.append('properties'); return super().get_device_properties(device)
        fixture = author.CPU()
        with patch.object(author, 'CUDAProxy', Scoped):
            cuda, events, result = fixture.run_proxy()
        self.assertEqual(checked, ['capability', 'properties'])
        self.assertEqual(events, [('warmup', 5), ('launch', 5), ('readback', 5)])
        self.assertEqual(cuda.current, 0)
        self.assertFalse(torch.cuda.is_initialized())

    def test_hardware_failure_restores_prior_context_before_any_compute(self):
        class Failed(author.CUDAProxy):
            def get_device_properties(self, device):
                assert self.current == device.index == 5
                raise RuntimeError('CPU proxy hardware-read failure')
        fixture = author.CPU()
        with patch.object(author, 'CUDAProxy', Failed):
            with self.assertRaisesRegex(RuntimeError, 'hardware-read failure'): fixture.run_proxy()
        self.assertEqual(fixture.last_cuda.current, 0)
        self.assertEqual(fixture.last_events, [])
        self.assertEqual(fixture.last_cuda.calls[-1], ('restore', 0))
        self.assertFalse(torch.cuda.is_initialized())


if __name__ == '__main__': unittest.main()
