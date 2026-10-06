"""CPU-only admission checks for an updated QAT rollout server."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch


sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmarks"))
import run_one


MODEL = "gemma-4-31b-it-qat-w4a16-ct"


class UpdatedQatRunnerTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.base = self.root / "models" / MODEL
        self.base.mkdir(parents=True)
        (self.base / "model.safetensors").write_bytes(b"qat source")
        base_sha = hashlib.sha256(b"qat source").hexdigest()
        self.adapter = self.root / "adapter"
        self.adapter.mkdir()
        (self.adapter / "adapter_model.safetensors").write_bytes(b"rank32 LoRA")
        adapter_file_sha = hashlib.sha256(b"rank32 LoRA").hexdigest()
        self.checkpoint = "a" * 64
        (self.adapter / "adapter_manifest.json").write_text(json.dumps({
            "tensor_sha256": self.checkpoint, "safetensors_file_sha256": adapter_file_sha}))
        (self.adapter / "adapter_config.json").write_text(json.dumps({
            "r": 32, "lora_alpha": 64, "target_modules": ["q_proj", "v_proj"],
            "base_model_name_or_path": str(self.base)}))
        (self.adapter / "training_state.json").write_text(json.dumps({
            "rank": 32, "alpha": 64, "base_model": MODEL, "base_sha256": base_sha,
            "policy_version": "update-1", "adapter_sha256": self.checkpoint}))
        self.config = self.root / "server.json"
        self.argv = ["/bin/vllm", "serve", str(self.base), "--served-model-name", MODEL,
                     "--host", "127.0.0.1", "--port", "8021", "--max-model-len", "65536",
                     "--enable-lora", "--max-lora-rank", "32", "--lora-modules",
                     "qat-update-1=" + str(self.adapter)]
        self.write_config()
        self.args = argparse.Namespace(model=MODEL, harness="mini-swe-agent",
                                       history_mode="summary", capture_training_data=True,
                                       server_config=self.config, base_url="http://127.0.0.1:8021/v1",
                                       context=65536, served_model_alias="qat-update-1",
                                       policy_version="update-1", policy_checkpoint=self.checkpoint)

    def write_config(self):
        self.config.write_text(json.dumps({"model_path": str(self.base), "argv": self.argv}))

    def validate(self):
        with patch.object(run_one, "ROOT", self.root), patch.dict(os.environ, {"GRPO_LAB_BOUNDED_DOCKER": "1"}):
            run_one.validate_qat_updated_policy(self.args)

    def test_accepts_exact_local_rank32_adapter(self):
        self.validate()

    def test_rejects_wrong_rank_alias_and_adapter_bytes(self):
        self.argv[self.argv.index("--max-lora-rank") + 1] = "16"
        self.write_config()
        with self.assertRaisesRegex(ValueError, "rank-32"):
            self.validate()
        self.argv[self.argv.index("--max-lora-rank") + 1] = "32"
        self.argv[-1] = "wrong=" + str(self.adapter)
        self.write_config()
        with self.assertRaisesRegex(ValueError, "alias"):
            self.validate()
        self.argv[-1] = "qat-update-1=" + str(self.adapter)
        self.write_config()
        self.argv.append("unexpected=" + str(self.adapter))
        self.write_config()
        with self.assertRaisesRegex(ValueError, "exactly one"):
            self.validate()
        self.argv.pop()
        self.write_config()
        (self.adapter / "adapter_model.safetensors").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "bytes differ"):
            self.validate()

    def test_rejects_unbounded_capture_or_wrong_base(self):
        with patch.object(run_one, "ROOT", self.root), patch.dict(os.environ, {"GRPO_LAB_BOUNDED_DOCKER": "0"}):
            with self.assertRaisesRegex(ValueError, "lab-bounded"):
                run_one.validate_qat_updated_policy(self.args)
        self.args.capture_training_data = False
        with self.assertRaisesRegex(ValueError, "summary capture"):
            self.validate()
        self.args.capture_training_data = True
        self.argv[2] = "/other/model"
        self.write_config()
        with self.assertRaisesRegex(ValueError, "model, alias"):
            self.validate()


if __name__ == "__main__":
    unittest.main()
