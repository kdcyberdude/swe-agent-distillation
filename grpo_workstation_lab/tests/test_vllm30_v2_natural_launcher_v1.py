"""CPU-only checks for the lab-scoped V2 natural-call command."""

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
SOURCE = ROOT / "grpo_workstation_lab/adapters/vllm30_v2_natural_launcher_v1.py"
spec = importlib.util.spec_from_file_location("vllm30_v2_natural_launcher_v1", SOURCE)
assert spec and spec.loader
launcher = importlib.util.module_from_spec(spec)
spec.loader.exec_module(launcher)


class NaturalLauncherTests(unittest.TestCase):
    def test_dry_run_is_read_only_and_exact(self):
        shared = ROOT / "benchmarks/results/gemma-4-31b-it-qat-w4a16-ct/server_config.json"
        before = hashlib.sha256(shared.read_bytes()).hexdigest()
        experiment_existed = launcher.ARTIFACT.exists()
        proc = subprocess.run(
            [sys.executable, str(SOURCE), "--dry-run"],
            cwd=ROOT, capture_output=True, text=True, check=True,
        )
        data = json.loads(proc.stdout)
        self.assertEqual(hashlib.sha256(shared.read_bytes()).hexdigest(), before)
        self.assertEqual(launcher.ARTIFACT.exists(), experiment_existed)
        self.assertEqual(data["argv"][0], str(launcher.VLLM))
        self.assertEqual(data["argv"][2], str(launcher.MODEL))
        self.assertNotIn("benchmarks/serve_model.py", " ".join(data["argv"]))
        self.assertEqual(data["environment"]["CUDA_VISIBLE_DEVICES"], "0,1,5")
        self.assertEqual(data["environment"]["GRPO_LAB_V2_CAPTURE_ENABLE"], "1")
        self.assertEqual(data["environment"]["GRPO_LAB_V2_IMPORT_DIR"], str(launcher.ARTIFACT / "imports"))
        self.assertEqual(data["environment"]["GRPO_LAB_CAPTURE_DIR"], str(launcher.ARTIFACT / "capture"))
        self.assertEqual(data["source_sha256"], launcher.PINNED_SHA256)
        self.assertEqual(data["context_total_configured_tokens"], 65536)
        self.assertFalse(data["generation_or_context_qualification"])

    def test_matches_archived_serving_flags_except_port(self):
        old = json.loads((ROOT / "grpo_workstation_lab/experiments/APV3SERVE0/server_config_frozen.json").read_text())
        old_argv = old["argv"].copy()
        old_argv[old_argv.index("--port") + 1] = "8023"
        self.assertEqual(launcher.argv(), old_argv)

    def test_matches_frozen_natural_contract(self):
        contract = json.loads((ROOT / "grpo_workstation_lab/configs/vllm30_v2_natural_contract_v1.json").read_text())
        serving = contract["serving"]
        args = launcher.argv()
        for flag, value in (("--host", serving["host"]), ("--port", serving["port"]),
                            ("--pipeline-parallel-size", serving["pipeline_parallel_size"]),
                            ("--max-model-len", serving["max_model_len"]),
                            ("--max-num-seqs", serving["max_num_seqs"]),
                            ("--gpu-memory-utilization", serving["gpu_memory_utilization"]),
                            ("--logprobs-mode", serving["logprobs_mode"])):
            self.assertEqual(args[args.index(flag) + 1], str(value))
        self.assertEqual(launcher.launch_env({})["CUDA_VISIBLE_DEVICES"],
                         ",".join(map(str, serving["physical_gpu_indices"])))
        self.assertEqual(str(launcher.MODEL), contract["model_path"])

    def test_source_drift_fails_closed(self):
        with mock.patch.object(launcher, "sha256", return_value="0" * 64):
            with self.assertRaisesRegex(RuntimeError, "pinned source changed"):
                launcher.verify_sources()

    def test_unleased_execute_fails_before_artifact_creation(self):
        env = os.environ.copy()
        env.pop("INVOCATION_ID", None)
        proc = subprocess.run(
            [sys.executable, str(SOURCE), "--execute"],
            cwd=ROOT, env=env, capture_output=True, text=True,
        )
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("systemd lease invocation ID is required", proc.stderr)

    def test_private_dirs_are_create_only(self):
        with tempfile.TemporaryDirectory(dir=ROOT / "grpo_workstation_lab/tests") as base:
            path = Path(base) / "private"
            launcher.private_directory(path)
            self.assertEqual(path.stat().st_mode & 0o777, 0o700)
            with self.assertRaises(FileExistsError):
                launcher.private_directory(path)

    def test_scrubs_provider_tokens_and_scopes_writable_paths(self):
        env = launcher.launch_env({"OPENAI_API_KEY": "test-only", "HF_TOKEN": "test-only"})
        self.assertNotIn("OPENAI_API_KEY", env)
        self.assertNotIn("HF_TOKEN", env)
        for key in ("GRPO_LAB_V2_IMPORT_DIR", "GRPO_LAB_CAPTURE_DIR", "XDG_CACHE_HOME",
                    "HF_HOME", "TRITON_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR",
                    "TORCH_EXTENSIONS_DIR", "CUDA_CACHE_PATH", "VLLM_CACHE_ROOT", "TMPDIR"):
            self.assertTrue(Path(env[key]).is_relative_to(launcher.ARTIFACT), key)
        self.assertEqual(env["PYTHONPATH"], f"{launcher.SITE}:{launcher.ADAPTERS}")


if __name__ == "__main__":
    unittest.main()
