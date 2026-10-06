"""CPU subprocess checks for scoped QATSERVICEV2 activation."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
LAB = ROOT / "grpo_workstation_lab"
sys.path.insert(0, str(LAB / "adapters"))
import qatservicev2_launcher as launcher  # noqa: E402


class ActivationTests(unittest.TestCase):
    def run_site(self, *, inherited_strict: bool = False, wrong_scope: bool = False,
                 spawn_child: bool = False, import_staged: bool = False,
                 missing_directory: str | None = None):
        with tempfile.TemporaryDirectory() as directory:
            fake_lab = Path(directory) / "grpo_workstation_lab"
            site = fake_lab / "adapters/qatservicev2_activation_site"
            site.mkdir(parents=True)
            shutil.copyfile(launcher.SITE / "sitecustomize.py", site / "sitecustomize.py")
            artifact = fake_lab / "experiments/QATSERVICEV2"
            for name in ("imports", "capture", "resident"):
                (artifact / name).mkdir(parents=True, mode=0o700)
            if missing_directory:
                (artifact / missing_directory).rmdir()
            env = {key: value for key, value in os.environ.items()
                   if key not in {"GRPO_LAB_CAPTURE_DIR", "GRPO_LAB_V2_RESIDENT_ENABLE"}}
            env.update({"PYTHONPATH": f"{site}:{LAB / 'adapters'}",
                        "PYTHONDONTWRITEBYTECODE": "1", "CUDA_VISIBLE_DEVICES": "",
                        "GRPO_LAB_V2_RESIDENT_ENABLE": "1",
                        "GRPO_LAB_V2_IMPORT_DIR": str(artifact / "imports"),
                        "GRPO_LAB_V2_RESIDENT_DIR": str(artifact / "resident"),
                        "GRPO_LAB_QATSERVICEV2_ACTIVATION_CAPTURE_DIR":
                        str(artifact / ("resident" if wrong_scope else "capture")),
                        "INVOCATION_ID": "a" * 32})
            if inherited_strict:
                env["GRPO_LAB_CAPTURE_DIR"] = str(artifact / "capture")
            code = ("import os,sys; assert 'GRPO_LAB_CAPTURE_DIR' not in os.environ; "
                    "assert any(type(f).__name__ == '_OverlayFinder' for f in sys.meta_path); "
                    "print('scoped-activation-ok')")
            if import_staged:
                code += "; import vllm.v1.worker.gpu.model_runner"
            if spawn_child:
                code += ("; import subprocess; "
                    "r=subprocess.run([sys.executable,'-c',\"import os; assert 'GRPO_LAB_CAPTURE_DIR' not in os.environ\"],capture_output=True); "
                    "assert r.returncode == 0, r.stderr")
            command = [str(ROOT / "benchmarks/.venv/bin/python"), "-c", code]
            result = subprocess.run(command, env=env, capture_output=True,
                                    text=True, timeout=20)
            receipts = list((artifact / "imports").glob("activate-*.json"))
            scopes = list((artifact / "imports").glob("eval-scope-*.json"))
            imports = list((artifact / "imports").glob("import-*.json"))
            return result, [json.loads(path.read_text()) for path in receipts], [
                json.loads(path.read_text()) for path in scopes], [
                json.loads(path.read_text()) for path in imports]

    def test_actual_pinned_activation_imports_and_removes_strict_capture(self):
        result, receipts, scopes, imports = self.run_site(import_staged=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("scoped-activation-ok", result.stdout)
        self.assertEqual(len(receipts), 1)
        self.assertEqual(len(scopes), 1)
        self.assertEqual(receipts[0]["event"], "overlay_activated")
        self.assertTrue(scopes[0]["strict_capture_env_absent"])
        self.assertEqual([row["module"] for row in imports], ["vllm.v1.worker.gpu.model_runner"])

    def test_inherited_strict_capture_fails_closed(self):
        result, _, scopes, _ = self.run_site(inherited_strict=True)
        self.assertEqual(result.returncode, 86)
        self.assertEqual(scopes, [])

    def test_child_python_repeats_activation_with_capture_suppressed(self):
        result, receipts, scopes, _ = self.run_site(spawn_child=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(len(receipts), 2)
        self.assertEqual(len(scopes), 2)
        self.assertEqual({row["pid"] for row in scopes}, {row["pid"] for row in receipts})

    def test_wrong_capture_binding_fails_closed(self):
        result, _, scopes, _ = self.run_site(wrong_scope=True)
        self.assertEqual(result.returncode, 86)
        self.assertEqual(scopes, [])

    def test_missing_import_or_resident_directory_fails_closed(self):
        for directory in ("imports", "resident"):
            result, _, scopes, _ = self.run_site(missing_directory=directory)
            self.assertEqual(result.returncode, 86, directory)
            self.assertEqual(scopes, [])

    def test_launcher_preserves_activation_requirement_without_training_tap(self):
        env = launcher.launch_env({"INVOCATION_ID": "a" * 32})
        self.assertEqual(env["GRPO_LAB_V2_RESIDENT_ENABLE"], "1")
        self.assertEqual(env["GRPO_LAB_QATSERVICEV2_ACTIVATION_CAPTURE_DIR"],
                         str(launcher.ARTIFACT / "capture"))
        self.assertNotIn("GRPO_LAB_CAPTURE_DIR", env)
        source = (LAB / "adapters/vllm30_v2_capture_staged_v5/vllm/v1/worker/gpu/model_runner.py").read_text()
        self.assertIn('environ.get("GRPO_LAB_CAPTURE_DIR")', source)


if __name__ == "__main__":
    unittest.main()
