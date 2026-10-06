"""CPU checks for the unapplied, isolated 32k memory-diagnostic patch."""

import importlib.util
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock


BENCHMARKS = Path(__file__).resolve().parents[1]
PATCH = BENCHMARKS / "patches/resum_32k_memory_diagnostic.patch"
TRAINER = BENCHMARKS / "resum_training.py"


class MemoryDiagnostic32kPatchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        target = Path(cls.temp.name) / "benchmarks/resum_training.py"
        target.parent.mkdir()
        shutil.copy2(TRAINER, target)
        if "isolated 32768 probe requires --memory-diagnostic" not in target.read_text():
            subprocess.run(["patch", "--forward", "--batch", "--silent",
                            "-d", cls.temp.name, "-p1", "--input", str(PATCH)], check=True)
        spec = importlib.util.spec_from_file_location("resum_training_32k_patch_test", target)
        cls.module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = cls.module
        spec.loader.exec_module(cls.module)

    @classmethod
    def tearDownClass(cls):
        sys.modules.pop("resum_training_32k_patch_test", None)
        cls.temp.cleanup()

    def probe(self, lengths, diagnostic=True, available=200, **overrides):
        args = dict(probe_lengths=lengths, memory_diagnostic=diagnostic,
                    output=None, min_host_available_gib=32, selected_tokens=256,
                    group_checkpoint_four=False, rank=32, alpha=64)
        args.update(overrides)
        with mock.patch.object(self.module, "host_available_gib", return_value=available), \
             mock.patch.object(self.module, "_init_distributed",
                               side_effect=LookupError("passed preflight")):
            return self.module.gpu_probe(SimpleNamespace(**args))

    def test_isolated_32k_requires_memory_diagnostic_and_reserve(self):
        with self.assertRaisesRegex(ValueError, "requires --memory-diagnostic"):
            self.probe("32768", diagnostic=False)
        with self.assertRaisesRegex(RuntimeError, "128 GiB extra host headroom"):
            self.probe("32768", available=159)
        with self.assertRaisesRegex(LookupError, "passed preflight"):
            self.probe("32768", available=160)

    def test_8k_baseline_retains_32_gib_extra_reserve(self):
        with self.assertRaisesRegex(RuntimeError, "32 GiB extra host headroom"):
            self.probe("8192", available=63)
        with self.assertRaisesRegex(LookupError, "passed preflight"):
            self.probe("8192", available=64)

    def test_diagnostic_rejects_combined_lengths_and_export(self):
        with self.assertRaisesRegex(ValueError, "one isolated length"):
            self.probe("8192,32768")
        with self.assertRaisesRegex(ValueError, "no adapter export"):
            self.probe("32768", output=Path("adapter"))

    def test_original_combined_non_diagnostic_path_passes_preflight(self):
        with self.assertRaisesRegex(LookupError, "passed preflight"):
            self.probe("8192,32768", diagnostic=False, available=0)

    def test_32k_flag_is_probe_only(self):
        captured = []
        with mock.patch.object(self.module, "gpu_probe", captured.append), \
             mock.patch.object(sys, "argv", ["resum_training.py", "probe",
                                            "--probe-lengths", "32768",
                                            "--memory-diagnostic"]):
            self.module.main()
        self.assertEqual(captured[0].probe_lengths, "32768")
        self.assertTrue(captured[0].memory_diagnostic)


if __name__ == "__main__":
    unittest.main()
