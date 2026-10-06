"""CPU checks for the 32k allocator-trim diagnostic."""

import importlib.util
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch


BENCHMARKS = Path(__file__).resolve().parents[1]
PATCH = BENCHMARKS / "patches/resum_cache_trim_probe.patch"
TRAINER = BENCHMARKS / "resum_training.py"
GIB = 2**30


class CacheTrimProbePatchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        target = Path(cls.temp.name) / "benchmarks/resum_training.py"
        target.parent.mkdir()
        shutil.copy2(TRAINER, target)
        if "def _probe_forward_gpu_headroom" not in target.read_text():
            subprocess.run(["patch", "--forward", "--batch", "--silent", "-d", cls.temp.name,
                            "-p1", "--input", str(PATCH)], check=True)
        spec = importlib.util.spec_from_file_location("resum_cache_trim_patch_test", target)
        cls.module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = cls.module
        spec.loader.exec_module(cls.module)

    @classmethod
    def tearDownClass(cls):
        sys.modules.pop("resum_cache_trim_patch_test", None)
        cls.temp.cleanup()

    def test_default_uses_peak_and_does_not_trim(self):
        with mock.patch.object(torch.cuda, "get_device_properties",
                               return_value=SimpleNamespace(total_memory=23.5 * GIB)), \
             mock.patch.object(torch.cuda, "max_memory_reserved", return_value=22.8 * GIB), \
             mock.patch.object(torch.cuda, "empty_cache") as empty:
            result = self.module._probe_forward_gpu_headroom("cuda:2", trim_cache=False)
        self.assertAlmostEqual(result["headroom_gib"], 0.7)
        empty.assert_not_called()

    def test_trim_uses_current_reservation_and_actual_free(self):
        with mock.patch.object(torch.cuda, "get_device_properties",
                               return_value=SimpleNamespace(total_memory=23.5 * GIB)), \
             mock.patch.object(torch.cuda, "max_memory_reserved", return_value=22.8 * GIB), \
             mock.patch.object(torch.cuda, "memory_reserved", return_value=21.8 * GIB), \
             mock.patch.object(torch.cuda, "mem_get_info", return_value=(1.3 * GIB, 23.5 * GIB)), \
             mock.patch.object(torch.cuda, "empty_cache") as empty, \
             mock.patch.object(torch.cuda, "synchronize") as synchronize:
            result = self.module._probe_forward_gpu_headroom("cuda:2", trim_cache=True)
        self.assertAlmostEqual(result["peak_reserved_gib"], 22.8)
        self.assertAlmostEqual(result["current_reserved_gib"], 21.8)
        self.assertAlmostEqual(result["headroom_gib"], 1.3)
        empty.assert_called_once_with()
        synchronize.assert_called_once_with("cuda:2")

    def test_trim_respects_device_free_limit(self):
        with mock.patch.object(torch.cuda, "get_device_properties",
                               return_value=SimpleNamespace(total_memory=23.5 * GIB)), \
             mock.patch.object(torch.cuda, "max_memory_reserved", return_value=22.8 * GIB), \
             mock.patch.object(torch.cuda, "memory_reserved", return_value=21.8 * GIB), \
             mock.patch.object(torch.cuda, "mem_get_info", return_value=(0.8 * GIB, 23.5 * GIB)), \
             mock.patch.object(torch.cuda, "empty_cache"), \
             mock.patch.object(torch.cuda, "synchronize"):
            result = self.module._probe_forward_gpu_headroom("cuda:2", trim_cache=True)
        self.assertAlmostEqual(result["headroom_gib"], 0.8)

    def test_flag_is_restricted_to_isolated_32k_diagnostic(self):
        args = SimpleNamespace(group_checkpoint_four=False, rank=32, alpha=64,
                               probe_lengths="8192", memory_diagnostic=True,
                               trim_cache_before_backward=True, output=None,
                               min_host_available_gib=32, selected_tokens=256)
        with self.assertRaisesRegex(ValueError, "isolated 32768 memory diagnostic"):
            self.module.gpu_probe(args)
        args.probe_lengths = "32768"
        args.memory_diagnostic = False
        with self.assertRaisesRegex(ValueError, "isolated 32768 memory diagnostic"):
            self.module.gpu_probe(args)

    def test_flag_is_probe_only(self):
        captured = []
        with mock.patch.object(self.module, "gpu_probe", captured.append), \
             mock.patch.object(sys, "argv", ["resum_training.py", "probe", "--probe-lengths",
                                            "32768", "--memory-diagnostic",
                                            "--trim-cache-before-backward"]):
            self.module.main()
        self.assertTrue(captured[0].trim_cache_before_backward)
        with mock.patch.object(sys, "argv", ["resum_training.py", "train-step",
                                               "--trim-cache-before-backward"]), \
             mock.patch("sys.stderr"), self.assertRaises(SystemExit):
            self.module.main()


if __name__ == "__main__":
    unittest.main()
