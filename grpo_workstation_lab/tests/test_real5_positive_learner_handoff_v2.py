"""Synthetic CPU receipt fixtures exercise the positive handoff validator only."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock


LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB / "adapters"))
sys.path.insert(0, str(LAB / "tests"))
import real5_positive_learner_handoff_v2 as positive
from test_real5_binary_reward_bridge_v1 import BridgeTests

H = "a" * 64


class PositiveTests(unittest.TestCase):
    def setUp(self):
        self.fixture = BridgeTests("test_mixed_group_joins_real_masks_and_binary_outcomes")
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        self.source_sha = positive.prior.MODEL_DIGEST.read_text().split()[0]
        self.scored = self.fixture.score()
        self.patcher = mock.patch.object(positive.prior.bridge, "score_complete_group",
                                         return_value=self.scored)
        self.patcher.start()
        self.addCleanup(self.patcher.stop)
        self.records, self.dry = positive.prior.build_dry_run(
            self.fixture.group_path, source_sha256=self.source_sha)
        self.receipt_dir = Path(tempfile.mkdtemp())
        self.addCleanup(lambda: __import__("shutil").rmtree(self.receipt_dir))
        self.index = self.make_attestations()
        self.write_parent_manifest()

    def common(self, kind):
        return {"schema_version": 2, "kind": f"real5_{kind}_live_v2", "status": "pass",
                "origin": "live_observation", "synthetic": False,
                "group_sha256": self.dry["binary_bridge_group_sha256"],
                "prepared_sha256": self.dry["output_sha256"],
                "source_model_sha256": self.source_sha,
                "independent_review_status": "pass", "independent_review_sha256": H}

    def make_attestations(self):
        identity = {**self.common("identity"), "task_number": 5,
                    "instance_id": "fastapi_14301",
                    "snapshot_sha256": self.fixture.manifest["snapshot_sha256"],
                    "server_config_sha256": self.fixture.manifest["server_config_sha256"],
                    "policy_version": "base", "policy_checkpoint": "checkpoint-a",
                    "rollout_ids": [r["rollout_id"] for r in self.records],
                    "grader_version": "grader-v1", "grader_image_id": "image-a",
                    "loaded_bytes_verified": True, "model_file_full_hash_verified": True,
                    "sampler_density_verified": True, "stop_tokens_accounted": True,
                    "capture_complete": True, "no_selective_retry": True,
                    "adapter_request": None, "resident_readout_sha256": H,
                    "workers": [{"gpu_uuid": f"GPU-{i}", "pid": i + 10,
                                 "start_ticks": i + 100, "cgroup": "/serve"} for i in range(3)]}
        segments = []
        for record in self.records:
            for ordinal, segment in enumerate(record["segments"]):
                import hashlib
                digest = hashlib.sha256(json.dumps(segment, sort_keys=True,
                            separators=(",", ":")).encode()).hexdigest()
                count = sum(segment["action_mask"])
                segments.append({"rollout_id": record["rollout_id"], "ordinal": ordinal,
                                 "segment_sha256": digest, "action_count": count,
                                 "ranks": [{"rank": i, "evaluated_action_count": count,
                                            "mean_abs_delta": .001, "max_abs_delta": .005,
                                            "suffix_mean_abs_delta": .001,
                                            "suffix_max_abs_delta": .005} for i in range(6)]})
        parity = {**self.common("parity"), "effective_weight_parity_pass": True,
                  "attention_correctness_pass": True, "segments": segments}
        backward = {**self.common("backward"), "original_context": True,
                    "max_segment_tokens_qualified": self.dry["longest_segment_tokens"],
                    "global_q_grad_norm": 1, "global_v_grad_norm": 1,
                    "ranks": [{"rank": i, "q_grad_norm": 0 if i == 1 else 1, "v_grad_norm": 0 if i == 1 else 1,
                               "frozen_base_gradients_none": True} for i in range(6)]}
        resources = {**self.common("resources"), "lease_reconciled": True,
                     "zero_host_swap": True, "no_concurrent_service": True,
                     "gpus": [{"rank": i, "gpu_uuid": f"GPU-{i}",
                               "minimum_physical_free_gib": 3} for i in range(6)]}
        index = {}
        for kind, receipt in (("identity", identity), ("parity", parity),
                              ("backward", backward), ("resources", resources)):
            review_path = self.receipt_dir / f"{kind}_review.json"
            review = {"status": "pass", "kind": kind,
                "group_sha256": self.dry["binary_bridge_group_sha256"],
                "prepared_sha256": self.dry["output_sha256"], "synthetic": False}
            review_path.write_text(json.dumps(review))
            receipt["independent_review_path"] = str(review_path)
            receipt["independent_review_sha256"] = positive._sha(review_path)
            path = self.receipt_dir / f"{kind}.json"
            path.write_text(json.dumps(receipt))
            index[kind] = {"path": str(path), "sha256": positive._sha(path)}
        return index

    def test_complete_linked_fixture_produces_positive_proof_but_no_launch_authorization(self):
        records, proof = self.build_positive()
        self.assertEqual(len(records), 6)
        self.assertTrue(proof["learner_compatible"])
        self.assertTrue(proof["optimizer_admission"])
        self.assertFalse(proof["independent_update_launch_authorized"])
        output = self.receipt_dir / "prepared"
        positive.write_positive(output, records, proof)
        self.assertEqual(positive._sha(output / positive.OUTPUT_NAME), proof["output_sha256"])
        with self.assertRaisesRegex(ValueError, "independently admitted v3"):
            positive.prior.learner.verify_preparation(
                output / positive.OUTPUT_NAME, output / positive.PROOF_NAME, self.source_sha)

    def write_parent_manifest(self):
        self.parent_manifest_path = self.receipt_dir / "parent_manifest.json"
        self.parent_manifest_path.write_text(json.dumps({
            "kind": "real5_positive_handoff_parent_manifest_v2", "status": "frozen",
            "synthetic": False, "task_number": 5,
            "group_path": str(self.fixture.group_path.resolve()),
            "group_sha256": self.dry["binary_bridge_group_sha256"],
            "prepared_sha256": self.dry["output_sha256"],
            "source_model_sha256": self.source_sha, "attestations": self.index,
            "independent_review_status": "pass", "gpu_update_launch_authorized": False}))
        self.parent_manifest_sha = positive._sha(self.parent_manifest_path)

    def build_positive(self, *, index=None, manifest_sha=None):
        return positive.build_positive(self.fixture.group_path,
            source_sha256=self.source_sha, attestations=self.index if index is None else index,
            parent_manifest_path=self.parent_manifest_path,
            parent_manifest_sha256=self.parent_manifest_sha if manifest_sha is None else manifest_sha)

    def test_parent_manifest_or_review_tamper_rejects(self):
        with self.assertRaisesRegex(ValueError, "parent manifest bytes changed"):
            self.build_positive(manifest_sha=H)
        review_path = Path(json.loads(Path(self.index["parity"]["path"]).read_text())["independent_review_path"])
        review = json.loads(review_path.read_text())
        review["status"] = "fail"
        review_path.write_text(json.dumps(review))
        with self.assertRaisesRegex(ValueError, "review bytes changed"):
            self.build_positive()

    def test_missing_tampered_or_synthetic_receipt_rejected(self):
        for change in ("missing", "tampered", "synthetic", "wrong_group", "parity_omission"):
            with self.subTest(change=change):
                index = {k: dict(v) for k, v in self.index.items()}
                path = Path(index["parity"]["path"])
                original = path.read_text()
                try:
                    if change == "missing":
                        index.pop("resources")
                    elif change == "tampered":
                        path.write_text(original + " ")
                    else:
                        receipt = json.loads(original)
                        if change == "synthetic": receipt["synthetic"] = True
                        elif change == "wrong_group": receipt["group_sha256"] = H
                        else: receipt["segments"].pop()
                        path.write_text(json.dumps(receipt))
                        index["parity"]["sha256"] = positive._sha(path)
                    with self.assertRaises(ValueError):
                        self.build_positive(index=index)
                finally:
                    path.write_text(original)

    def test_parity_backward_and_resource_limits_reject(self):
        for kind, field, value in (("parity", "max_abs_delta", .101),
                                   ("backward", "global_q_grad_norm", 0),
                                   ("resources", "minimum_physical_free_gib", 1.9)):
            with self.subTest(kind=kind):
                path = Path(self.index[kind]["path"])
                original = path.read_text()
                try:
                    receipt = json.loads(original)
                    if kind == "parity": receipt["segments"][0]["ranks"][0][field] = value
                    elif kind == "resources": receipt["gpus"][0][field] = value
                    else: receipt[field] = value
                    path.write_text(json.dumps(receipt))
                    self.index[kind]["sha256"] = positive._sha(path)
                    self.write_parent_manifest()
                    with self.assertRaises(ValueError):
                        self.build_positive()
                finally:
                    path.write_text(original)
                    self.index[kind]["sha256"] = positive._sha(path)
                    self.write_parent_manifest()

    def test_zero_variance_rejected_before_attestation(self):
        for i, result in enumerate(self.fixture.results):
            result["verification"] = {"resolved": False, "failure_stage": "pytest",
                                      "pytest_exit_code": 1}
            run = self.fixture.group_dir / f"attempt_{i:02d}_seed_{self.fixture.manifest['seeds'][i]}"
            (run / "result.json").write_text(json.dumps(result))
            self.fixture.manifest["attempts"][i]["resolved"] = False
        self.fixture.save()
        self.patcher.stop()
        self.scored = self.fixture.score()
        self.patcher = mock.patch.object(positive.prior.bridge, "score_complete_group",
                                         return_value=self.scored)
        self.patcher.start()
        with self.assertRaisesRegex(ValueError, "update signal"):
            self.build_positive()


if __name__ == "__main__": unittest.main()
