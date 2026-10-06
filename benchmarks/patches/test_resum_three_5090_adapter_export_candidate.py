"""CPU-only preflight checks for the unapplied three-RTX5090 adapter export patch."""

import hashlib
import importlib.util
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "benchmarks/resum_training.py"
PATCH = Path(__file__).with_name("resum_three_5090_adapter_export_candidate.patch")
SOURCE_SHA256 = "9013eb270fe50b6b7ae97c9d7eb830450784efdca2e443f2299dc2fee2de7504"
PROVEN_FLAGS = (
    "--three-5090-rank-diagnostic", "--memory-diagnostic", "--probe-lengths", "32768",
    "--rank", "32", "--alpha", "64", "--fsdp-cpu-offload-first-layers", "60",
    "--chunked-lora-delta", "--lora-delta-chunk-size", "1024",
    "--unpinned-cpu-offload", "--trim-cache-before-backward",
    "--attention-backend", "flex_attention", "--chunk-size", "128",
    "--selected-tokens", "256", "--min-host-available-gib", "32",
)


class Three5090AdapterExportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        target = Path(cls.temp.name) / "benchmarks/resum_training.py"
        target.parent.mkdir()
        shutil.copy2(SOURCE, target)
        if hashlib.sha256(SOURCE.read_bytes()).hexdigest() == SOURCE_SHA256:
            subprocess.run(["patch", "--forward", "--batch", "--silent", "-d", cls.temp.name,
                            "-p1", "--input", str(PATCH)], check=True)
        else:
            assert "adapter_export_diagnostic = (" in target.read_text()
        spec = importlib.util.spec_from_file_location("resum_three_5090_export_candidate", target)
        cls.module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = cls.module
        spec.loader.exec_module(cls.module)

    @classmethod
    def tearDownClass(cls):
        sys.modules.pop("resum_three_5090_export_candidate", None)
        cls.temp.cleanup()

    def parse_probe(self, *extra):
        captured = []
        with mock.patch.object(self.module, "gpu_probe", captured.append), \
             mock.patch.object(sys, "argv", ["resum_training.py", "probe", *extra]):
            self.module.main()
        return captured[0]

    def preflight(self, *extra):
        args = self.parse_probe("--output", "adapter", *extra)
        with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "0,1,5"}), \
             mock.patch.object(self.module, "_file_sha256", return_value="test-helper-sha"), \
             mock.patch.object(self.module, "host_available_gib", return_value=300), \
             mock.patch.object(self.module, "_init_distributed",
                               side_effect=LookupError("passed preflight")) as gate:
            try:
                self.module.gpu_probe(args)
            finally:
                self.assertLessEqual(gate.call_count, 1)
        return gate

    def test_exact_diagnostic_export_passes_to_distributed_gate(self):
        with self.assertRaisesRegex(LookupError, "passed preflight"):
            self.preflight(*PROVEN_FLAGS)

    def test_other_memory_diagnostic_exports_stay_rejected(self):
        cases = (
            ("--memory-diagnostic", "--probe-lengths", "32768"),
            ("--three-5090-rank-diagnostic", "--memory-diagnostic",
             "--probe-lengths", "8192"),
            ("--three-5090-rank-diagnostic", "--memory-diagnostic",
             "--probe-lengths", "8192,32768"),
        )
        for options in cases:
            with self.subTest(options=options), self.assertRaisesRegex(ValueError,
                                                                        "adapter export|one isolated length"):
                self.preflight(*options)

    def test_export_rejects_any_changed_proven_layout_setting(self):
        changes = (
            ("--fsdp-cpu-offload-first-layers", "48"),
            ("--lora-delta-chunk-size", "512"),
            ("--attention-backend", "sdpa"),
            ("--chunk-size", "64"),
            ("--selected-tokens", "128"),
            ("--min-host-available-gib", "33"),
            ("--reclaim-file-cache-gib", "1"),
            ("--group-checkpoint-four",),
        )
        for change in changes:
            with self.subTest(change=change), self.assertRaisesRegex(ValueError,
                                                                      "adapter export"):
                self.preflight(*PROVEN_FLAGS, *change)

        for flag in ("--chunked-lora-delta", "--unpinned-cpu-offload",
                     "--trim-cache-before-backward"):
            options = tuple(item for item in PROVEN_FLAGS if item != flag)
            with self.subTest(removed=flag), self.assertRaisesRegex(ValueError,
                                                                     "adapter export"):
                self.preflight(*options)

    def test_rank_alpha_and_memory_guards_remain(self):
        cases = (
            ("--three-5090-rank-diagnostic", "--probe-lengths", "32768"),
            ("--three-5090-rank-diagnostic", "--memory-diagnostic",
             "--probe-lengths", "32768", "--rank", "16"),
            ("--three-5090-rank-diagnostic", "--memory-diagnostic",
             "--probe-lengths", "32768", "--alpha", "32"),
        )
        for options in cases:
            with self.subTest(options=options), self.assertRaises(ValueError):
                self.preflight(*options)


if __name__ == "__main__":
    unittest.main()
