"""CPU-only admission checks for the V3 launcher on the frozen natural probe."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "grpo_workstation_lab/adapters/vllm30_v2_natural_resident_launcher_v3.py"
spec = importlib.util.spec_from_file_location("vllm30_v2_natural_launcher_v3", SOURCE)
launcher = importlib.util.module_from_spec(spec)
spec.loader.exec_module(launcher)


class NaturalV3Tests(unittest.TestCase):
    def test_dry_run_preserves_existing_and_shared_files(self):
        root_before = sorted(p.name for p in launcher.ARTIFACT.iterdir())
        preflight_before = hashlib.sha256(launcher.PREFLIGHT.read_bytes()).hexdigest()
        shared = ROOT / "benchmarks/results/gemma-4-31b-it-qat-w4a16-ct/server_config.json"
        shared_before = hashlib.sha256(shared.read_bytes()).hexdigest()
        result = subprocess.run([sys.executable, str(SOURCE), "--dry-run"],
                                cwd=ROOT, capture_output=True, text=True, check=True)
        data = json.loads(result.stdout)
        self.assertEqual(data["experiment_id"], "VLLM30V2NATURAL0")
        self.assertEqual(data["service_unit_required"], "grpo-lab-vllm30v2natural0.service")
        self.assertEqual(data["artifact_root"], str(launcher.ARTIFACT))
        self.assertEqual(data["environment"]["GRPO_LAB_V2_RESIDENT_DIR"],
                         str(launcher.ARTIFACT / "resident"))
        self.assertEqual(data["environment"]["GRPO_LAB_V2_RESIDENT_ENABLE"], "1")
        self.assertEqual(data["model_full_hash_preflight_sha256"], preflight_before)
        self.assertEqual(sorted(p.name for p in launcher.ARTIFACT.iterdir()), root_before)
        self.assertEqual(hashlib.sha256(launcher.PREFLIGHT.read_bytes()).hexdigest(),
                         preflight_before)
        self.assertEqual(hashlib.sha256(shared.read_bytes()).hexdigest(), shared_before)

    def test_exact_cgroup_component(self):
        unit = launcher.UNIT
        self.assertTrue(launcher._unit_in_cgroup(f"0::/user.slice/app.slice/{unit}\n"))
        self.assertFalse(launcher._unit_in_cgroup(f"0::/user.slice/{unit}-other\n"))
        self.assertFalse(launcher._unit_in_cgroup(f"0::/user.slice/prefix-{unit}\n"))
        self.assertFalse(launcher._unit_in_cgroup(f"1:cpu:/user.slice/{unit}\n"))
        with mock.patch.dict(os.environ, {"INVOCATION_ID": "owned"}):
            with mock.patch.object(Path, "read_text", return_value=f"0::/user.slice/{unit}-other\n"):
                with self.assertRaisesRegex(RuntimeError, "not running inside"):
                    launcher.require_parent_lease()

    def test_existing_root_and_preflight_permissions_are_required(self):
        row = json.loads(launcher.PREFLIGHT.read_text())
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            preflight = root / "model_full_hash_preflight.json"
            preflight.write_text(json.dumps(row))
            preflight.chmod(0o600)
            with mock.patch.object(launcher, "ARTIFACT", root), mock.patch.object(
                    launcher, "PREFLIGHT", preflight):
                self.assertEqual(launcher.verify_preflight()["sha256"],
                                 launcher.WEIGHT_SHA256_RECORDED)
                root.chmod(0o755)
                with self.assertRaisesRegex(RuntimeError, "not private"):
                    launcher.verify_preflight()

    def test_pinned_v2_sources_and_full_hash_identity(self):
        preflight = launcher.verify_sources()
        self.assertEqual(preflight["sha256"], launcher.WEIGHT_SHA256_RECORDED)
        self.assertEqual(launcher.PINNED_SHA256[
            "grpo_workstation_lab/adapters/vllm30_v2_capture_staged_v2/vllm/v1/worker/gpu/model_runner.py"],
            "6e18ede854b74236c02b1fff3c829f9a80e2b4b5fd566fc95a60b6ab67db4377")
        with mock.patch.object(launcher, "sha256", return_value="0" * 64):
            with self.assertRaisesRegex(RuntimeError, "pinned source changed"):
                launcher.verify_sources()

    def test_unleased_execute_fails_before_any_write(self):
        before = sorted(p.name for p in launcher.ARTIFACT.iterdir())
        env = os.environ.copy()
        env.pop("INVOCATION_ID", None)
        result = subprocess.run([sys.executable, str(SOURCE), "--execute"],
                                cwd=ROOT, env=env, capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("systemd lease invocation ID is required", result.stderr)
        self.assertEqual(sorted(p.name for p in launcher.ARTIFACT.iterdir()), before)
        env["INVOCATION_ID"] = "unowned-test"
        result = subprocess.run([sys.executable, str(SOURCE), "--execute"],
                                cwd=ROOT, env=env, capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("not running inside the owned", result.stderr)
        self.assertEqual(sorted(p.name for p in launcher.ARTIFACT.iterdir()), before)


if __name__ == "__main__":
    unittest.main()
