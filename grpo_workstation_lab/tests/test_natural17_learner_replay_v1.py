"""CPU-only exact-capture and no-update rejection tests."""

import copy
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "grpo_workstation_lab/adapters"))
import natural17_learner_replay_v1 as candidate  # noqa: E402
sys.path.insert(0, str(ROOT / "grpo_workstation_lab/orchestration"))
import natural17_learner_replay_monitor_v1 as monitor  # noqa: E402


class Natural17Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest = json.loads(candidate.MANIFEST.read_text())

    def fixture(self, directory):
        root = Path(directory)
        for name in self.manifest["natural17_sha256"]:
            shutil.copyfile(candidate.CAPTURE / name, root / name)
        return root

    def repin(self, root, manifest, *names):
        for name in names:
            manifest["natural17_sha256"][name] = candidate.replay.file_sha(root / name)

    def test_exact_capture_and_no_update_contract(self):
        case = candidate.validate_capture(candidate.CAPTURE, self.manifest)
        self.assertEqual((len(case["prompt"]), len(case["generated"])), (1302, 183))
        self.assertEqual(case["generated"][-1], 50)
        self.assertEqual(case["action_mask"].count(1), 183)
        self.assertFalse(self.manifest["optimizer_step"])
        self.assertFalse(self.manifest["qualified_for_optimizer"])
        candidate.validate_sources(self.manifest)

    def test_changed_token_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = self.fixture(directory)
            path = root / "action.response.body"
            row = json.loads(path.read_text())
            row["choices"][0]["token_ids"][20] += 1
            path.write_text(json.dumps(row))
            http = root / "action.http.json"
            meta = json.loads(http.read_text())
            meta["response_sha256"] = candidate.replay.file_sha(path)
            http.write_text(json.dumps(meta))
            manifest = copy.deepcopy(self.manifest)
            self.repin(root, manifest, "action.response.body", "action.http.json")
            with self.assertRaisesRegex(ValueError, "Exact token"):
                candidate.validate_capture(root, manifest)

    def test_missing_terminal_token_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = self.fixture(directory)
            path = root / "natural_join.json"
            row = json.loads(path.read_text())
            row["result"]["generated_token_ids"].pop()
            path.write_text(json.dumps(row))
            post = root / "post_request_attestation.json"
            receipt = json.loads(post.read_text())
            receipt["natural_join_sha256"] = candidate.replay.file_sha(path)
            post.write_text(json.dumps(receipt))
            manifest = copy.deepcopy(self.manifest)
            self.repin(root, manifest, "natural_join.json", "post_request_attestation.json")
            with self.assertRaisesRegex(ValueError, "Exact token"):
                candidate.validate_capture(root, manifest)

    def test_nonfinite_raw_score_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = self.fixture(directory)
            path = root / "natural_join.json"
            row = json.loads(path.read_text())
            row["result"]["raw_model_logprobs"][0] = float("nan")
            path.write_text(json.dumps(row))
            post = root / "post_request_attestation.json"
            receipt = json.loads(post.read_text())
            receipt["natural_join_sha256"] = candidate.replay.file_sha(path)
            post.write_text(json.dumps(receipt))
            manifest = copy.deepcopy(self.manifest)
            self.repin(root, manifest, "natural_join.json", "post_request_attestation.json")
            with self.assertRaisesRegex(ValueError, "finite neutral density"):
                candidate.validate_capture(root, manifest)

    def test_wrong_service_identity_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = self.fixture(directory)
            path = root / "pre_request_attestation.json"
            row = json.loads(path.read_text())
            row["unit"] = "grpo-lab-foreign.service"
            path.write_text(json.dumps(row))
            post = root / "post_request_attestation.json"
            receipt = json.loads(post.read_text())
            receipt["pre_request_attestation_sha256"] = candidate.replay.file_sha(path)
            post.write_text(json.dumps(receipt))
            manifest = copy.deepcopy(self.manifest)
            self.repin(root, manifest, "pre_request_attestation.json", "post_request_attestation.json")
            with self.assertRaisesRegex(ValueError, "Wrong service identity"):
                candidate.validate_capture(root, manifest)

    def test_source_hash_mismatch_is_rejected(self):
        manifest = copy.deepcopy(self.manifest)
        manifest["code_sha256"]["grpo_workstation_lab/adapters/replay_v3_first.py"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "Source hash mismatch"):
            candidate.validate_sources(manifest)

    def test_no_update_semantics_cannot_be_overridden(self):
        manifest = copy.deepcopy(self.manifest)
        manifest["optimizer_step"] = True
        with self.assertRaisesRegex(ValueError, "No-update"):
            candidate.validate_sources(manifest)
        manifest["optimizer_step"] = False
        manifest["qualified_for_optimizer"] = True
        with self.assertRaisesRegex(ValueError, "No-update"):
            candidate.validate_sources(manifest)

    def test_frozen_numerical_gate_cannot_be_relaxed(self):
        manifest = copy.deepcopy(self.manifest)
        manifest["numerical_gate"]["max_absolute_nat_max"] = 0.21
        with self.assertRaisesRegex(ValueError, "Frozen 0.02/0.10"):
            candidate.validate_capture(candidate.CAPTURE, manifest)

    def test_monitor_refuses_foreign_invocation_stop(self):
        with patch.object(monitor, "properties", return_value={
                "ActiveState": "active", "InvocationID": "b" * 32,
                "ControlGroup": "/user.slice/foreign.service"}), patch.object(
                monitor.subprocess, "run") as called:
            with self.assertRaisesRegex(RuntimeError, "refusing foreign stop"):
                monitor.stop_exact("a" * 32, "/user.slice/" + monitor.UNIT, "test")
            called.assert_not_called()


if __name__ == "__main__":
    unittest.main()
