"""CPU-only checks for the unapplied three-RTX5090 FSDP diagnostic patch."""

import importlib.util
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch
import torch.distributed as dist


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "benchmarks/resum_training.py"
PATCH = Path(__file__).with_name("resum_three_5090_rank_diagnostic_candidate.patch")
SOURCE_SHA256 = "59a03ec232a52a6cfcb9f08ca338639100da3edffffcdb4a16645b76e7c3fb10"


class Three5090RankDiagnosticTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import hashlib

        cls.temp = tempfile.TemporaryDirectory()
        target = Path(cls.temp.name) / "benchmarks/resum_training.py"
        target.parent.mkdir()
        shutil.copy2(SOURCE, target)
        if hashlib.sha256(SOURCE.read_bytes()).hexdigest() == SOURCE_SHA256:
            subprocess.run(["patch", "--forward", "--batch", "--silent", "-d", cls.temp.name,
                            "-p1", "--input", str(PATCH)], check=True)
        else:
            assert "def _init_distributed(*, three_5090_rank_diagnostic:" in target.read_text()
        spec = importlib.util.spec_from_file_location("resum_three_5090_candidate", target)
        cls.module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = cls.module
        spec.loader.exec_module(cls.module)

    @classmethod
    def tearDownClass(cls):
        sys.modules.pop("resum_three_5090_candidate", None)
        cls.temp.cleanup()

    def parse_probe(self, *extra):
        captured = []
        with mock.patch.object(self.module, "gpu_probe", captured.append), \
             mock.patch.object(sys, "argv", ["resum_training.py", "probe", *extra]):
            self.module.main()
        return captured[0]

    def test_flag_is_probe_only_and_defaults_off(self):
        self.assertFalse(self.parse_probe().three_5090_rank_diagnostic)
        self.assertTrue(self.parse_probe("--three-5090-rank-diagnostic").three_5090_rank_diagnostic)
        with mock.patch.object(sys, "argv", ["resum_training.py", "train-step",
                                             "--three-5090-rank-diagnostic"]), \
             mock.patch.object(sys, "stderr"), self.assertRaises(SystemExit):
            self.module.main()

    def test_three_rank_preflight_rejects_other_configurations(self):
        for options, visibility, error in (
            ([], "0,1,5", "--memory-diagnostic"),
            (["--memory-diagnostic", "--rank", "16"], "0,1,5", "rank 32"),
            (["--memory-diagnostic", "--alpha", "32"], "0,1,5", "alpha 64"),
            (["--memory-diagnostic"], "0,1,2", "CUDA_VISIBLE_DEVICES=0,1,5"),
        ):
            with self.subTest(options=options, visibility=visibility):
                args = self.parse_probe("--three-5090-rank-diagnostic", *options)
                with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": visibility}), \
                     self.assertRaisesRegex(ValueError, error):
                    self.module.gpu_probe(args)

    def test_valid_three_rank_probe_reaches_distributed_gate(self):
        args = self.parse_probe("--three-5090-rank-diagnostic", "--memory-diagnostic",
                                "--probe-lengths", "8192")
        with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "0,1,5"}), \
             mock.patch.object(self.module, "host_available_gib", return_value=200), \
             mock.patch.object(self.module, "_init_distributed", side_effect=RuntimeError("stopped")) as gate, \
             self.assertRaisesRegex(RuntimeError, "stopped"):
            self.module.gpu_probe(args)
        gate.assert_called_once_with(three_5090_rank_diagnostic=True)

    def test_distributed_rank_gate_preserves_six_rank_default(self):
        with mock.patch.dict(os.environ, {"RESUM_ENABLE_GPU": "1", "LOCAL_RANK": "0"}), \
             mock.patch.object(torch.cuda, "is_available", return_value=True), \
             mock.patch.object(torch.cuda, "set_device"), \
             mock.patch.object(torch.cuda, "is_bf16_supported", return_value=True), \
             mock.patch.object(dist, "init_process_group"), \
             mock.patch.object(dist, "get_world_size") as world_size:
            for size, diagnostic, accepted in ((6, False, True), (3, False, False),
                                                (3, True, True), (6, True, False)):
                with self.subTest(size=size, diagnostic=diagnostic):
                    world_size.return_value = size
                    if accepted:
                        self.assertEqual(str(self.module._init_distributed(
                            three_5090_rank_diagnostic=diagnostic)), "cuda:0")
                    else:
                        with self.assertRaisesRegex(RuntimeError, "exactly [36] FSDP ranks"):
                            self.module._init_distributed(
                                three_5090_rank_diagnostic=diagnostic)

    def test_first60_pre_forward_guard_scales_only_for_three_rank_32k(self):
        cases = ((True, "32768", 80, 96),
                 (False, "32768", 144, 160),
                 (True, "8192", 48, 64))
        for diagnostic, length, cgroup, system in cases:
            with self.subTest(diagnostic=diagnostic, length=length):
                options = ["--memory-diagnostic", "--probe-lengths", length,
                           "--fsdp-cpu-offload-first-layers", "60"]
                if diagnostic:
                    options.append("--three-5090-rank-diagnostic")
                args = self.parse_probe(*options)
                with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "0,1,5"}), \
                     mock.patch.object(self.module, "host_available_gib", return_value=300), \
                     mock.patch.object(self.module, "_init_distributed", return_value="cuda:0"), \
                     mock.patch.object(self.module, "_build_distributed", return_value=(None, None, None)), \
                     mock.patch.object(self.module, "_diagnostic_collective_memory_guard",
                                       side_effect=RuntimeError("stopped")) as guard, \
                     self.assertRaisesRegex(RuntimeError, "stopped"):
                    self.module.gpu_probe(args)
                guard.assert_called_once_with("cuda:0", min_cgroup_gib=cgroup,
                                              min_system_gib=system, stage="pre_forward",
                                              offloaded_layers=60)

    def test_first60_three_rank_32k_precheck_uses_same_allowance(self):
        options = ["--memory-diagnostic", "--probe-lengths", "32768",
                   "--fsdp-cpu-offload-first-layers", "60"]
        three = self.parse_probe("--three-5090-rank-diagnostic", *options)
        six = self.parse_probe(*options)
        with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "0,1,5"}), \
             mock.patch.object(self.module, "host_available_gib", return_value=100), \
             mock.patch.object(self.module, "_init_distributed",
                               side_effect=RuntimeError("reached distributed gate")):
            with self.assertRaisesRegex(RuntimeError, "reached distributed gate"):
                self.module.gpu_probe(three)
            with self.assertRaisesRegex(RuntimeError, "Less than 128 GiB extra host headroom"):
                self.module.gpu_probe(six)


if __name__ == "__main__":
    unittest.main()
