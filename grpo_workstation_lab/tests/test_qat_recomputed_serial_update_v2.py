"""Actual tiny BF16 export against the installed runner's provenance validator."""

import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from urllib.parse import urlsplit

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "grpo_workstation_lab/adapters"))
import qat_recomputed_serial_update_v1 as old
import qat_recomputed_serial_update_v2 as learner


def runner_validator(root):
    tree = ast.parse((ROOT / "benchmarks/run_one.py").read_text())
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "validate_qat_updated_policy")
    scope = {"argparse": argparse, "Path": Path, "ROOT": root, "json": json,
             "os": os, "hashlib": hashlib, "urlsplit": urlsplit}
    exec(compile(ast.Module(body=[node], type_ignores=[]), "actual_runner_validator", "exec"), scope)
    return scope["validate_qat_updated_policy"]


class CheckpointMetadata(unittest.TestCase):
    def test_actual_export_passes_actual_runner_after_three_metadata_fields(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            base = root / "models" / learner.BASE.name
            base.mkdir(parents=True)
            (base / "model.safetensors").write_bytes(b"CPU fixture only; no actual checkpoint values")
            policy = torch.nn.Module()
            policy.q_proj = torch.nn.Module()
            policy.q_proj.lora_A = torch.nn.Linear(16, 32, bias=False, dtype=torch.bfloat16)
            policy.q_proj.lora_B = torch.nn.Linear(32, 16, bias=False, dtype=torch.bfloat16)
            output = root / "adapter"
            checksum = learner.save_adapter(policy, output, base)
            raw = {"schema_version": 1, "contract": learner.CONTRACT,
                "base_sha256": learner.old.file_sha256(base / "model.safetensors"),
                "policy_version": "fixture_u1", "adapter_sha256": checksum,
                "rank_state_sha256": {}, "applied_prepared_sha256": []}
            state = output / "training_state.json"
            state.write_text(json.dumps(raw))
            server_path = root / "server_config.json"
            server_path.write_text(json.dumps({"model_path": str(base), "argv": ["python", "serve.py", str(base),
                "--served-model-name", learner.BASE.name, "--host", "127.0.0.1", "--port", "8021",
                "--max-model-len", "32768", "--enable-lora", "--max-lora-rank", "32",
                "--lora-modules", "fixture_alias=" + str(output)]}))
            args = SimpleNamespace(model=learner.BASE.name, harness="mini-swe-agent", history_mode="summary",
                capture_training_data=True, server_config=server_path, base_url="http://127.0.0.1:8021/v1",
                context=32768, served_model_alias="fixture_alias", policy_version="fixture_u1", policy_checkpoint=checksum)
            validate = runner_validator(root)
            with patch.dict(os.environ, GRPO_LAB_BOUNDED_DOCKER="1"):
                with self.assertRaisesRegex(ValueError, "rank, base, version"):
                    validate(args)
                # Use the exact serializer bound to production update, rather
                # than manually filling fields in a fabricated state object.
                state.write_text(learner.update.__globals__["json"].dumps(raw))
                validate(args)
            saved = json.loads(state.read_text())
            self.assertEqual((saved["rank"], saved["alpha"], saved["base_model"]), (32, 64, learner.BASE.name))
            self.assertEqual(saved["adapter_sha256"], checksum)
            self.assertFalse(torch.cuda.is_initialized())

    def test_numerical_and_resume_bytecode_unchanged_with_local_serialization_only(self):
        for name in ("update", "backward_segment", "audit_rollout_parity", "restore_resume", "save_adapter"):
            self.assertIs(getattr(learner, name).__code__, getattr(old, name).__code__)
        self.assertIs(old.json, json)
        self.assertNotEqual(learner.SOURCE_RECORD, old.SOURCE_RECORD)
        self.assertNotEqual(learner.ADMISSIONS, old.ADMISSIONS)
        plain = {"event": "segment_backward_complete", "rank": 4}
        self.assertEqual(learner.export_json(plain), json.dumps(plain))


if __name__ == "__main__":
    unittest.main()
