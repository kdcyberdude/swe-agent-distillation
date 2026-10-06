"""CPU tests for the new all-PP resident hook and source rendering."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ADAPTERS = Path(__file__).resolve().parents[1] / "adapters"
sys.path.insert(0, str(ADAPTERS))
import vllm30_v2_resident_hook_v4 as hook  # noqa: E402
import vllm30_v2_resident_patch_v4 as renderer  # noqa: E402


class FakeManager:
    def __init__(self):
        self.ids = set()

    def list_adapters(self):
        return self.ids


class FakeRunner:
    def __init__(self):
        self.lora_manager = FakeManager()


class FakeRequest:
    def __init__(self, req_id="opaque-1", ids=None, lora=None):
        self.req_id = req_id
        self.prompt_token_ids = ids if ids is not None else [10, 20, 30]
        self.lora_request = lora


class HookTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.path = Path(self.temp.name)
        self.path.chmod(0o700)
        self.environment = patch.dict(os.environ, {
            "GRPO_LAB_V2_RESIDENT_DIR": str(self.path), "INVOCATION_ID": "owned-invocation"
        })
        self.environment.start()
        self.addCleanup(self.environment.stop)
        self.addCleanup(self.temp.cleanup)
        self.rank_patch = patch.object(hook, "_rank", return_value=1)
        self.boot_patch = patch.object(hook, "_boot_id", return_value="boot-123")
        self.rank_patch.start()
        self.boot_patch.start()
        self.addCleanup(self.rank_patch.stop)
        self.addCleanup(self.boot_patch.stop)
        self.runner = FakeRunner()

    def _loaded(self):
        stub = {"pid": os.getpid(), "pp_rank": 1,
                "invocation_id": "owned-invocation", "policy_version": "base"}
        with patch.object(hook, "capture_base_resident", return_value=stub):
            record = hook.after_model_load(self.runner)
        return record

    def test_all_rank_resident_and_request_receipts_join(self):
        record = self._loaded()
        request = FakeRequest()
        row = hook.before_request(self.runner, request, request.req_id)
        resident = list(self.path.glob("resident-pp1-*.json"))
        request_files = list(self.path.glob("request-pp1-*.json"))
        self.assertEqual(len(resident), 1)
        self.assertEqual(len(request_files), 1)
        self.assertEqual(row, json.loads(request_files[0].read_text()))
        self.assertEqual(record["boot_id"], row["boot_id"])
        self.assertEqual(record["pid"], row["pid"])
        self.assertEqual(record["invocation_id"], row["invocation_id"])
        self.assertEqual(row["native_request_id"], "opaque-1")
        self.assertEqual(row["resident_receipt_sha256"],
                         hashlib.sha256(resident[0].read_bytes()).hexdigest())
        self.assertEqual(row["prompt_sha256"], hashlib.sha256(b"[10,20,30]").hexdigest())

    def test_duplicate_request_fails_closed(self):
        self._loaded()
        request = FakeRequest()
        hook.before_request(self.runner, request, request.req_id)
        with self.assertRaises(FileExistsError):
            hook.before_request(self.runner, request, request.req_id)

    def test_no_resident_or_wrong_invocation_fails(self):
        with self.assertRaisesRegex(ValueError, "resident witness missing"):
            hook.before_request(self.runner, FakeRequest(), "opaque-1")
        self._loaded()
        with patch.dict(os.environ, {"INVOCATION_ID": "changed"}):
            with self.assertRaisesRegex(ValueError, "process identity changed"):
                hook.before_request(self.runner, FakeRequest(), "opaque-1")

    def test_nonzero_lora_fails_before_receipt(self):
        self._loaded()
        with self.assertRaisesRegex(ValueError, "has a LoRA"):
            hook.before_request(self.runner, FakeRequest(lora=object()), "opaque-1")
        self.assertEqual(list(self.path.glob("request-*.json")), [])
        self.runner.lora_manager.ids = {7}
        with self.assertRaisesRegex(ValueError, "adapter became loaded"):
            hook.before_request(self.runner, FakeRequest(), "opaque-1")

    def test_native_id_mismatch_and_invalid_ids_fail(self):
        self._loaded()
        with self.assertRaisesRegex(ValueError, "native request identity differs"):
            hook.before_request(self.runner, FakeRequest(), "other")
        with self.assertRaisesRegex(ValueError, "exact request prompt IDs missing"):
            hook.before_request(self.runner, FakeRequest(ids=[10, -1]), "opaque-1")

    def test_second_resident_load_fails_closed(self):
        self._loaded()
        with self.assertRaisesRegex(ValueError, "already recorded"):
            hook.after_model_load(self.runner)

    def test_attributable_guard_failure_receipt(self):
        error = hook.ResidentGuardError("outer_model_class", "expected", "observed")
        with patch.object(hook, "capture_base_resident", side_effect=error):
            with self.assertRaisesRegex(ValueError, "outer_model_class"):
                hook.after_model_load(self.runner)
        receipts = list(self.path.glob("guard-failure-pp1-*.json"))
        self.assertEqual(len(receipts), 1)
        row = json.loads(receipts[0].read_text())
        self.assertEqual(row["guard"], "outer_model_class")
        self.assertEqual(row["expected"], "expected")
        self.assertEqual(row["observed"], "observed")
        self.assertEqual(list(self.path.glob("resident-*.json")), [])

    def test_native_finish_rechecks_same_request_and_creates_one_post_receipt(self):
        self._loaded()
        hook.before_request(self.runner, FakeRequest(), "opaque-1")
        after = {"selected_tensors": [{"sha256": "a" * 64}],
                 "quant_samples": {"packed": {"sample_sha256": "b" * 64}},
                 "selected_base_identity_unchanged": True}
        with patch.object(hook, "capture_after_request", return_value=after):
            row = hook.after_request_finished(self.runner, "opaque-1")
        files = list(self.path.glob("post-request-pp1-*.json"))
        self.assertEqual(len(files), 1)
        self.assertEqual(row, json.loads(files[0].read_text()))
        self.assertEqual(row["event"], "selected_base_unchanged_after_native_finish")
        self.assertEqual(row["native_request_id"], "opaque-1")
        with patch.object(hook, "capture_after_request", return_value=after):
            with self.assertRaises(FileExistsError):
                hook.after_request_finished(self.runner, "opaque-1")

    def test_foreign_or_missing_native_finish_fails_closed(self):
        self._loaded()
        with self.assertRaisesRegex(ValueError, "native process/request identity"):
            hook.after_request_finished(self.runner, "opaque-1")
        hook.before_request(self.runner, FakeRequest(), "opaque-1")
        with self.assertRaisesRegex(ValueError, "native process/request identity"):
            hook.after_request_finished(self.runner, "other")
        self.assertEqual(list(self.path.glob("post-request-*.json")), [])

    def test_post_byte_drift_creates_guard_failure_not_success(self):
        self._loaded()
        hook.before_request(self.runner, FakeRequest(), "opaque-1")
        with patch.object(hook, "capture_after_request", side_effect=ValueError("post-request selected base identity differs")):
            with self.assertRaisesRegex(ValueError, "selected base identity differs"):
                hook.after_request_finished(self.runner, "opaque-1")
        self.assertEqual(len(list(self.path.glob("guard-failure-*.json"))), 1)
        self.assertEqual(list(self.path.glob("post-request-*.json")), [])

    def test_renderer_keeps_v2_bytes_and_insertion_order(self):
        rendered = renderer.render()
        worker = rendered["vllm/v1/worker/gpu/model_runner.py"]
        self.assertEqual(worker.count("after_model_load(self)"), 1)
        self.assertEqual(worker.count("vllm30_v2_resident_hook_v4"), 3)
        self.assertEqual(worker.count("before_request(self, new_req_data, req_id)"), 1)
        self.assertLess(worker.index("self.model = self.load_lora_model("),
                        worker.index("after_model_load(self)"))
        finish_requests = worker[worker.index("    def finish_requests("):worker.index("    def free_states(")]
        self.assertIn("for finished_req_id in sorted(finished_req_ids):", finish_requests)
        self.assertLess(finish_requests.index("after_request_finished(self, finished_req_id)"),
                        finish_requests.index("self._remove_request(req_id)"))
        self.assertLess(finish_requests.index("after_request_finished(self, finished_req_id)"),
                        finish_requests.index("preempted_req_ids = scheduler_output.preempted_req_ids"))
        add_requests = worker[worker.index("    def add_requests("):]
        self.assertLess(add_requests.index("before_request(self, new_req_data, req_id)"),
                        add_requests.index("self._remove_request(req_id)"))
        self.assertLess(add_requests.index("before_request(self, new_req_data, req_id)"),
                        add_requests.index("self.lora_state.add_request(req_id"))
        for relative, source in rendered.items():
            stage = ADAPTERS / "vllm30_v2_capture_staged_v4" / relative
            self.assertEqual(stage.read_text(), source)
            self.assertEqual(hashlib.sha256(source.encode()).hexdigest(),
                             hashlib.sha256(stage.read_bytes()).hexdigest())


if __name__ == "__main__":
    unittest.main()
