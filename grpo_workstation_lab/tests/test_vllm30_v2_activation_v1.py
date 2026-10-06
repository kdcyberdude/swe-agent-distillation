"""CPU-only subprocess checks for the opt-in V2 import overlay."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

LAB = Path(__file__).resolve().parents[1]
ROOT = LAB.parent
ADAPTERS = LAB / "adapters"
BOOT = ADAPTERS / "vllm30_v2_activation_site_v1"
STAGED = ADAPTERS / "vllm30_v2_capture_staged_v1"
SITE = ROOT / "benchmarks/.venv/lib/python3.12/site-packages"
PYTHON = ROOT / "benchmarks/.venv/bin/python"
sys.path.insert(0, str(ADAPTERS))
from vllm30_v2_activation_v1 import PINNED, activate, validate_pins  # noqa: E402


class ActivationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.folder = Path(self.temp.name)
        self.import_dir = self.folder / "imports"
        self.capture_dir = self.folder / "capture"
        self.import_dir.mkdir(mode=0o700)
        self.capture_dir.mkdir(mode=0o700)

    def tearDown(self):
        self.temp.cleanup()

    def _run(self, *, enabled="1", import_dir=True, code=None):
        env = os.environ.copy()
        env.update({
            "CUDA_VISIBLE_DEVICES": "",
            "PYTHONPATH": f"{BOOT}:{ADAPTERS}",
            "GRPO_LAB_CAPTURE_DIR": str(self.capture_dir),
        })
        if enabled is None:
            env.pop("GRPO_LAB_V2_CAPTURE_ENABLE", None)
        else:
            env["GRPO_LAB_V2_CAPTURE_ENABLE"] = enabled
        if import_dir:
            env["GRPO_LAB_V2_IMPORT_DIR"] = str(self.import_dir)
        else:
            env.pop("GRPO_LAB_V2_IMPORT_DIR", None)
        if code is None:
            code = ("import json, hashlib; "
                    "import vllm.v1.worker.gpu.model_runner as w; "
                    "import vllm.v1.engine.output_processor as t; "
                    "print(json.dumps({k: [v.__file__, hashlib.sha256(open(v.__file__, 'rb').read()).hexdigest()] "
                    "for k, v in [('worker', w), ('terminal', t)]}))")
        return subprocess.run([str(PYTHON), "-c", code], cwd=ROOT, env=env,
                              capture_output=True, text=True, timeout=45)

    def test_real_subprocess_imports_exact_staged_bytes(self):
        result = self._run()
        self.assertEqual(result.returncode, 0, result.stderr)
        imported = json.loads(result.stdout.splitlines()[-1])
        for key, name in (("worker", "vllm.v1.worker.gpu.model_runner"),
                          ("terminal", "vllm.v1.engine.output_processor")):
            relative, _, stage_sha = PINNED[name]
            self.assertEqual(imported[key], [str(STAGED / relative), stage_sha])
        receipts = list(self.import_dir.glob("*.json"))
        self.assertEqual(len(receipts), 3)
        rows = [json.loads(path.read_text()) for path in receipts]
        self.assertEqual({row["event"] for row in rows},
                         {"overlay_activated", "module_imported"})
        self.assertEqual({row["module"] for row in rows if row["event"] == "module_imported"},
                         set(PINNED))
        self.assertEqual(len({row["pid"] for row in rows}), 1)

    def test_bootstrap_is_inert_without_opt_in(self):
        result = self._run(enabled=None)
        self.assertEqual(result.returncode, 0, result.stderr)
        imported = json.loads(result.stdout.splitlines()[-1])
        self.assertTrue(all(str(SITE) in path for path, _ in imported.values()))
        self.assertEqual(list(self.import_dir.iterdir()), [])

    def test_exec_restarts_sitecustomize_under_same_pid(self):
        code = ("import os, sys; os.execv(sys.executable, "
                "[sys.executable, '-c', 'import vllm.v1.engine.output_processor as p; print(p.__file__)'])")
        result = self._run(code=code)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(),
                         str(STAGED / PINNED["vllm.v1.engine.output_processor"][0]))
        rows = [json.loads(path.read_text()) for path in self.import_dir.glob("*.json")]
        self.assertEqual(sum(row["event"] == "overlay_activated" for row in rows), 2)
        self.assertEqual(sum(row["event"] == "module_imported" for row in rows), 1)
        self.assertEqual(len({row["pid"] for row in rows}), 1)

    def test_missing_receipt_directory_fails_closed(self):
        result = self._run(import_dir=False)
        self.assertEqual(result.returncode, 86)
        self.assertIn("activation failed", result.stderr)

    def test_wrong_opt_in_value_fails_closed(self):
        result = self._run(enabled="0")
        self.assertEqual(result.returncode, 86)
        self.assertIn("opt-in must be 1", result.stderr)

    def test_source_and_staged_drift_are_rejected(self):
        source = self.folder / "site"
        stage = self.folder / "stage"
        for relative, _, _ in PINNED.values():
            (source / relative).parent.mkdir(parents=True, exist_ok=True)
            (stage / relative).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(SITE / relative, source / relative)
            shutil.copyfile(STAGED / relative, stage / relative)
        validate_pins(source, stage)
        relative = next(iter(PINNED.values()))[0]
        with (source / relative).open("ab") as stream:
            stream.write(b"\n# drift\n")
        with self.assertRaisesRegex(RuntimeError, "source pin differs"):
            validate_pins(source, stage)
        shutil.copyfile(SITE / relative, source / relative)
        with (stage / relative).open("ab") as stream:
            stream.write(b"\n# drift\n")
        with self.assertRaisesRegex(RuntimeError, "source pin differs"):
            validate_pins(source, stage)

    def test_vllm_version_drift_is_rejected(self):
        with patch("vllm30_v2_activation_v1.importlib.metadata.version", return_value="0.30.1"):
            with self.assertRaisesRegex(RuntimeError, "vLLM version differs"):
                activate()


if __name__ == "__main__":
    unittest.main()
