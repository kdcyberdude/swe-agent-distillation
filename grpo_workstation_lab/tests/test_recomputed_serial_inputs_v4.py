"""Frozen summary identities with actual incremental reconstruction, CPU only."""

from contextlib import ExitStack
import copy
import json
from pathlib import Path
import sys
import tempfile
from types import FunctionType
import unittest
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "grpo_workstation_lab/adapters"))
sys.path.insert(0, str(ROOT / "grpo_workstation_lab/orchestration"))
import qat_recomputed_serial_execution_v4 as control
import prepare_recomputed_serial_rollouts_v3 as producer
import qat_recomputed_serial_worker_v4 as worker
import recomputed_serial_execution_v4 as parent
import grpo_workstation_lab.tests.test_recomputed_serial_inputs_v3 as old
import grpo_workstation_lab.tests.test_prepare_qat_rollouts as chunks

_fixture = FunctionType(old.RawBehavior.fixture.__code__, dict(old.__dict__, producer=producer, control=control))


class SummaryIdentity(unittest.TestCase):
    def fixture(self, root, stack):
        path, manifest, lab = _fixture(self, root, stack)
        directory = Path(manifest["episodes"][0]["run_dir"])
        result = control.load(directory / "result.json")
        original_call = control.load(directory / "training_calls.jsonl")
        original_request = control.load(directory / "context_requests.jsonl")
        requests, calls, events = chunks.near_limit_trace()
        trajectory = chunks.trajectory_for(requests)
        for request in requests:
            if request["request_kind"] == "agent":
                source = dict(original_request)
                source.update(request)
                request.clear()
                request.update(source)
            else:
                request.update(task_id=manifest["task_id"], rollout_id=result["rollout_id"],
                    policy_base=control.BASE.name, policy_precision="quantized", served_model=control.BASE.name,
                    policy_version="frozen_base", checkpoint_id=control.BASE_SHA)
                request["chunk_id"] = request["chunk_id"].replace("attempt/", result["rollout_id"] + "/", 1)
        for event in events:
            if "chunk_id" in event:
                event["chunk_id"] = event["chunk_id"].replace("attempt/", result["rollout_id"] + "/", 1)
        for call in calls:
            source = copy.deepcopy(original_call)
            source.update(call)
            source["response"]["prompt_token_ids"] = call["prompt_token_ids"]
            source["response"]["choices"][0]["logprobs"]["content"] = [
                {"token": f"token_id:{token}", "logprob": probability}
                for token, probability in zip(call["completion_token_ids"], call["selected_logprobs"])]
            call.clear()
            call.update(source)
        def write_rows(name, rows):
            (directory / name).write_text("".join(json.dumps(row) + "\n" for row in rows))
        write_rows("context_requests.jsonl", requests)
        write_rows("training_calls.jsonl", calls)
        write_rows("context_events.jsonl", events)
        old.old.fixtures.write(directory / "trajectory.json", {"messages": trajectory})
        result["model_calls"] = 2
        old.old.fixtures.write(directory / "result.json", result)
        manifest["episodes"][0]["result_sha256"] = control.sha(directory / "result.json")
        old.old.fixtures.write(path, manifest)
        return path, manifest, lab, directory, requests

    def test_real_incremental_summary_and_resumed_actor_are_accepted(self):
        with tempfile.TemporaryDirectory() as temporary, ExitStack() as stack:
            path, manifest, lab, _, _ = self.fixture(Path(temporary), stack)
            with patch.object(control, "LAB", lab):
                records, proof = producer.collect(path)
                control.verify_episode_sources(proof, records, control.argparse.Namespace(maximum_segment_tokens=32768))
            self.assertEqual(len(records), 6)
            self.assertEqual(records[0]["policy_version"], manifest["policy_version"])
            self.assertNotEqual(manifest["served_model_alias"], control.BASE.name)
            self.assertEqual(len(records[0]["segments"]), 2)
            self.assertEqual(proof["compaction_details_by_rollout"][records[0]["rollout_id"]]["compactions"][0]["retry_count"], 1)
            self.assertFalse(torch.cuda.is_initialized())

    def test_every_summary_identity_and_request_kind_rejects_mutation(self):
        with tempfile.TemporaryDirectory() as temporary, ExitStack() as stack:
            path, _, lab, directory, requests = self.fixture(Path(temporary), stack)
            for kind in ("summary_chunk", "summary_chunk_rejected", "summary", "summary_rejected"):
                for key, value in {"task_id": "other", "rollout_id": "other", "policy_base": "other",
                        "policy_precision": "bf16", "served_model": "trainable_alias",
                        "policy_version": "trainable", "checkpoint_id": "other"}.items():
                    mutated = copy.deepcopy(requests)
                    row = next(row for row in mutated if row["request_kind"].startswith("summary"))
                    row["request_kind"], row[key] = kind, value
                    (directory / "context_requests.jsonl").write_text("".join(json.dumps(r) + "\n" for r in mutated))
                    with self.subTest(kind=kind, key=key), patch.object(control, "LAB", lab), \
                            self.assertRaisesRegex(ValueError, "Frozen compactor"):
                        producer.collect(path)

    def test_original_unit_and_new_producer_routes_share_the_unchanged_learner(self):
        self.assertIs(parent.contract, control)
        self.assertIs(worker.control, control)
        self.assertIs(worker.learner, old.learner)
        self.assertEqual(parent.ADMISSIONS, old.learner.ADMISSIONS)
        self.assertIn("prepare_recomputed_serial_rollouts_v3", control.validate.__code__.co_names)
        self.assertEqual(control.draft()["summary_provenance"], "all_accepted_rejected_frozen_compactor_identity_v3")


if __name__ == "__main__":
    unittest.main()
