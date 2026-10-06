"""CPU checks for the versioned, unlaunched resident V2 service command."""
from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import unittest
from unittest import mock


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "grpo_workstation_lab/adapters/vllm30_v2_resident_launcher_v2.py"
spec = importlib.util.spec_from_file_location("vllm30_v2_resident_launcher_v2", SOURCE)
launcher = importlib.util.module_from_spec(spec)
spec.loader.exec_module(launcher)


class LauncherTests(unittest.TestCase):
    def test_dry_run_is_read_only_and_exact(self):
        existed = launcher.ARTIFACT.exists()
        result = subprocess.run([sys.executable, str(SOURCE), "--dry-run"],
                                cwd=ROOT, capture_output=True, text=True, check=True)
        data = json.loads(result.stdout)
        self.assertEqual(launcher.ARTIFACT.exists(), existed)
        self.assertEqual(data["experiment_id"], "VLLM30V2RESIDENT0")
        self.assertEqual(data["argv"][2], str(launcher.MODEL))
        self.assertEqual(data["environment"]["GRPO_LAB_V2_RESIDENT_ENABLE"], "1")
        self.assertEqual(data["environment"]["GRPO_LAB_V2_RESIDENT_DIR"],
                         str(launcher.ARTIFACT / "resident"))
        self.assertEqual(data["environment"]["CUDA_VISIBLE_DEVICES"], "0,1,5")
        self.assertEqual(data["source_sha256"], launcher.PINNED_SHA256)
        self.assertFalse(data["generation_or_context_qualification"])

    def test_archived_service_flags_unchanged_except_port(self):
        archived = json.loads((ROOT / "grpo_workstation_lab/experiments/APV3SERVE0/server_config_frozen.json").read_text())
        expected = archived["argv"].copy()
        expected[expected.index("--port") + 1] = "8023"
        self.assertEqual(launcher.argv(), expected)

    def test_source_drift_and_unleased_execution_fail_closed(self):
        with mock.patch.object(launcher, "sha256", return_value="0" * 64):
            with self.assertRaisesRegex(RuntimeError, "pinned source changed"):
                launcher.verify_sources()
        env = os.environ.copy()
        env.pop("INVOCATION_ID", None)
        result = subprocess.run([sys.executable, str(SOURCE), "--execute"],
                                cwd=ROOT, env=env, capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("systemd lease invocation ID is required", result.stderr)

    def test_scrubbed_environment_and_private_paths(self):
        env = launcher.launch_env({"OPENAI_API_KEY": "sentinel", "HF_TOKEN": "sentinel"})
        self.assertNotIn("OPENAI_API_KEY", env)
        self.assertNotIn("HF_TOKEN", env)
        for key in ("GRPO_LAB_V2_IMPORT_DIR", "GRPO_LAB_CAPTURE_DIR",
                    "GRPO_LAB_V2_RESIDENT_DIR", "TMPDIR", "HF_HOME"):
            self.assertTrue(Path(env[key]).is_relative_to(launcher.ARTIFACT), key)
        self.assertEqual(env["PYTHONPATH"], f"{launcher.SITE}:{launcher.ADAPTERS}")


if __name__ == "__main__":
    unittest.main()
