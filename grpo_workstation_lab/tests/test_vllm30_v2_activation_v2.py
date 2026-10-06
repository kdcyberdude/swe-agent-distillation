"""CPU-only import/opt-in checks for the resident V2 staged overlay."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

LAB = Path(__file__).resolve().parents[1]
ROOT = LAB.parent
ADAPTERS = LAB / "adapters"
BOOT = ADAPTERS / "vllm30_v2_activation_site_v2"
STAGED = ADAPTERS / "vllm30_v2_capture_staged_v2"
PYTHON = ROOT / "benchmarks/.venv/bin/python"
sys.path.insert(0, str(ADAPTERS))
from vllm30_v2_activation_v2 import PINNED, activate, validate_lab_helpers  # noqa: E402


class ActivationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        for relative in ("imports", "capture", "resident"):
            (self.root / relative).mkdir(mode=0o700)
        self.addCleanup(self.temp.cleanup)

    def _run(self, *, enabled="1", resident=True):
        env = os.environ.copy()
        env.update({"CUDA_VISIBLE_DEVICES": "", "PYTHONPATH": f"{BOOT}:{ADAPTERS}",
                    "GRPO_LAB_V2_IMPORT_DIR": str(self.root / "imports"),
                    "GRPO_LAB_CAPTURE_DIR": str(self.root / "capture")})
        if enabled is None:
            env.pop("GRPO_LAB_V2_RESIDENT_ENABLE", None)
        else:
            env["GRPO_LAB_V2_RESIDENT_ENABLE"] = enabled
        if resident:
            env["GRPO_LAB_V2_RESIDENT_DIR"] = str(self.root / "resident")
        else:
            env.pop("GRPO_LAB_V2_RESIDENT_DIR", None)
        code = ("import json, hashlib; "
                "import vllm.v1.worker.gpu.model_runner as w; "
                "import vllm.v1.engine.output_processor as t; "
                "print(json.dumps({k: [v.__file__, hashlib.sha256(open(v.__file__, 'rb').read()).hexdigest()] "
                "for k, v in [('worker', w), ('terminal', t)]}))")
        return subprocess.run([str(PYTHON), "-c", code], cwd=ROOT, env=env,
                              capture_output=True, text=True, timeout=45)

    def test_real_python_imports_exact_v2_bytes_and_receipts(self):
        result = self._run()
        self.assertEqual(result.returncode, 0, result.stderr)
        imported = json.loads(result.stdout.splitlines()[-1])
        for key, name in (("worker", "vllm.v1.worker.gpu.model_runner"),
                          ("terminal", "vllm.v1.engine.output_processor")):
            relative, _, digest = PINNED[name]
            self.assertEqual(imported[key], [str(STAGED / relative), digest])
        rows = [json.loads(path.read_text()) for path in (self.root / "imports").glob("*.json")]
        self.assertEqual(len(rows), 3)
        self.assertEqual({row["event"] for row in rows}, {"module_imported", "overlay_activated"})
        self.assertEqual(len({row["pid"] for row in rows}), 1)
        self.assertEqual(len({row["boot_id"] for row in rows}), 1)

    def test_inert_without_opt_in(self):
        result = self._run(enabled=None)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(list((self.root / "imports").iterdir()), [])

    def test_missing_resident_dir_and_bad_opt_in_fail_closed(self):
        self.assertEqual(self._run(resident=False).returncode, 86)
        self.assertEqual(self._run(enabled="0").returncode, 86)

    def test_helper_drift_and_version_drift_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaisesRegex(RuntimeError, "lab helper pin differs"):
                validate_lab_helpers(Path(temp))
        with patch("vllm30_v2_activation_v2.importlib.metadata.version", return_value="0.30.1"):
            with self.assertRaisesRegex(RuntimeError, "vLLM version differs"):
                activate()


if __name__ == "__main__":
    unittest.main()
