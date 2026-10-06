"""CPU-only tests for serving provenance without a model load or HTTP call."""

import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "adapters"))
import server_identity as identity


class ServerIdentityTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.model = self.root / identity.MODEL
        self.model.mkdir()
        (self.model / "model.safetensors").write_bytes(b"packed QAT fixture")
        (self.model / "config.json").write_text("{}")
        (self.model / "generation_config.json").write_text('{"top_k":64,"top_p":0.95}')
        (self.model / "tokenizer_config.json").write_text("{}")
        (self.model / "chat_template.jinja").write_text("{{ messages }}")
        self.source_sha = identity.sha256(self.model / "model.safetensors")
        self.argv = ["/bin/vllm", "serve", str(self.model), "--served-model-name", identity.MODEL,
                     "--host", "127.0.0.1", "--port", "8021", "--pipeline-parallel-size", "3",
                     "--max-model-len", "65536", "--max-num-seqs", "1"]
        self.server = self.root / "server.json"
        self.server.write_text(json.dumps({"model_path": str(self.model), "argv": self.argv,
                                           "vllm_version": "0.30.0"}))
        self.models = {"data": [{"id": identity.MODEL, "root": str(self.model),
                                  "max_model_len": 65536}]}

    def capture(self):
        with patch.object(identity, "MODEL_PATH", self.model):
            return identity.capture(server_config=self.server,
                                    base_url="http://127.0.0.1:8021/v1", pid=4321,
                                    source_sha256=self.source_sha, policy_version="base",
                                    models_response=self.models,
                                    process_identity={"pid": 4321, "start_ticks": 99,
                                                      "cmdline_sha256": "fixture"})

    def test_capture_binds_files_process_and_endpoint_without_loaded_byte_claim(self):
        captured = self.capture()
        self.assertEqual(captured["source_sha256"], self.source_sha)
        self.assertEqual(captured["generation_defaults"]["top_k"], 64)
        self.assertFalse(captured["loaded_bytes_verified"])
        self.assertEqual(captured["process"]["start_ticks"], 99)
        self.assertIn("chat_template.jinja", captured["model_files_sha256"])
        self.models["data"][0]["root"] = "/wrong/model"
        with self.assertRaisesRegex(ValueError, "/models base root differs"):
            self.capture()

    def test_compare_rejects_policy_and_sampler_drift(self):
        captured = self.capture()
        run = self.root / "attempt"
        run.mkdir()
        result = {"status": "complete", "server_config_sha256": captured["server_config_sha256"],
                  "served_model_alias": identity.MODEL, "policy_version": "base",
                  "policy_checkpoint": captured["policy_checkpoint"], "model_calls": 1}
        (run / "result.json").write_text(json.dumps(result))
        call = {"served_model": identity.MODEL, "checkpoint_id": captured["policy_checkpoint"],
                "policy_version": "base", "sampling": {"top_k": 0, "temperature": 1.0,
                                                     "top_p": 1.0}}
        (run / "training_calls.jsonl").write_text(json.dumps(call) + "\n")
        self.assertEqual(identity.compare(captured, captured, [run])["status"], "configuration_matched")
        call["sampling"]["top_k"] = 64
        (run / "training_calls.jsonl").write_text(json.dumps(call) + "\n")
        with self.assertRaisesRegex(ValueError, "sampler differs"):
            identity.compare(captured, captured, [run])
        changed = dict(captured, process={"pid": 4321, "start_ticks": 100})
        with self.assertRaisesRegex(ValueError, "process"):
            identity.compare(captured, changed, [run])

    def test_updated_adapter_manifest_and_version_are_bound(self):
        directory = self.root / "adapter"
        directory.mkdir()
        weights = directory / "adapter_model.safetensors"
        weights.write_bytes(b"rank32 adapter fixture")
        tensor_sha = "a" * 64
        (directory / "adapter_config.json").write_text(json.dumps({
            "r": 32, "lora_alpha": 64, "base_model_name_or_path": str(self.model)}))
        (directory / "adapter_manifest.json").write_text(json.dumps({
            "tensor_sha256": tensor_sha, "safetensors_file_sha256": identity.sha256(weights)}))
        (directory / "training_state.json").write_text(json.dumps({
            "policy_version": "update-1", "adapter_sha256": tensor_sha}))
        with patch.object(identity, "MODEL_PATH", self.model):
            accepted = identity.adapter_identity(directory, expected_sha=tensor_sha,
                                                 version="update-1")
            self.assertEqual(accepted["rank"], 32)
            weights.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "adapter bytes"):
                identity.adapter_identity(directory, expected_sha=tensor_sha,
                                          version="update-1")


if __name__ == "__main__":
    unittest.main()
