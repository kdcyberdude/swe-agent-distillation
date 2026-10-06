"""Stream token-count controls; no HTTP, service, CUDA or lease operations."""

import sys
from pathlib import Path
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "adapters"))
from resum32k_combined_probe_v2 import consume, wait_for_lease


from competition_context_budget_v1 import output_budget


class CombinedBudget(unittest.TestCase):
    def test_prompt_leaves_dynamic_output_room(self):
        self.assertEqual(output_budget(16384, 16384), 16384)
        self.assertEqual(output_budget(24576, 32768), 8192)
        self.assertEqual(output_budget(32767, 32768), 1)
        for prompt, requested in ((32768, 1), (0, 1), (True, 1), (1, False), (1, 0)):
            with self.subTest(prompt=prompt, requested=requested), self.assertRaises(ValueError):
                output_budget(prompt, requested)


class StreamCounts(unittest.TestCase):
    def events(self):
        return [{"choices": [{"index": 0, "prompt_token_ids": [1, 2, 3], "token_ids": [4]}]},
                {"choices": [{"index": 0, "token_ids": [5, 6], "finish_reason": "length"}]},
                {"choices": [], "usage": {"prompt_tokens": 3, "completion_tokens": 3, "total_tokens": 6}}]

    def test_actual_ids_and_usage_are_required(self):
        result = consume(self.events(), [1, 2, 3])
        self.assertEqual((result["input_tokens"], result["output_tokens"]), (3, 3))
        for kind in ("prompt", "missing_ids", "short_output", "usage", "finish"):
            events = self.events()
            if kind == "prompt":
                events[0]["choices"][0]["prompt_token_ids"] = [9, 2, 3]
            elif kind == "missing_ids":
                del events[0]["choices"][0]["prompt_token_ids"]
            elif kind == "short_output":
                events[1]["choices"][0]["token_ids"] = [5]
            elif kind == "usage":
                events[-1]["usage"]["completion_tokens"] = 2
            else:
                events[1]["choices"][0]["finish_reason"] = "stop"
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                consume(events, [1, 2, 3])

    def test_duplicate_prompt_and_error_do_not_pass(self):
        events = self.events()
        events[1]["choices"][0]["prompt_token_ids"] = [1, 2, 3]
        with self.assertRaises(ValueError):
            consume(events, [1, 2, 3])
        with self.assertRaises(RuntimeError):
            consume([{"error": "upstream failure"}], [1, 2, 3])


class LeaseHandshake(unittest.TestCase):
    def test_producer_can_commit_after_worker_starts(self):
        lease = {"id": "RESUM32KCOMBINED2", "main_pid_at_launch": "42"}
        with patch("resum32k_combined_probe_v2.Path.read_text", side_effect=[
                '{"active_lab_jobs": []}',
                '{"active_lab_jobs": [{"id": "RESUM32KCOMBINED2", "main_pid_at_launch": "42"}]}']), \
                patch("resum32k_combined_probe_v2.Path.is_file", return_value=True), \
                patch("resum32k_combined_probe_v2.time.monotonic", side_effect=[0, 1]), \
                patch("resum32k_combined_probe_v2.time.sleep") as sleep:
            self.assertEqual(wait_for_lease(), lease)
            sleep.assert_called_once_with(.1)

    def test_missing_commit_times_out(self):
        with patch("resum32k_combined_probe_v2.Path.read_text", return_value='{"active_lab_jobs": []}'), \
                patch("resum32k_combined_probe_v2.time.monotonic", side_effect=[0, 11]):
            with self.assertRaises(TimeoutError):
                wait_for_lease()

    def test_duplicate_lease_fails(self):
        state = '{"active_lab_jobs": [{"id": "RESUM32KCOMBINED2"}, {"id": "RESUM32KCOMBINED2"}]}'
        with patch("resum32k_combined_probe_v2.Path.read_text", return_value=state):
            with self.assertRaises(ValueError):
                wait_for_lease()


class ReusedServiceIdentity(unittest.TestCase):
    def test_real_witness_accepts_preserved_previous_request_receipts(self):
        import tempfile
        import qatservicev6_attest as first
        import qatservicev6_reuse_attest_v1 as repeated
        import grpo_workstation_lab.tests.test_qatservicev6_witness_binding_v1 as fixtures
        with tempfile.TemporaryDirectory() as directory, patch.object(fixtures, "ARCHIVE", first.OUT):
            out = Path(directory)
            snapshot, state, environment = fixtures.archived_snapshot(out)
            self.assertEqual(len(list((out / "resident").glob("request-*.json"))), 3)
            self.assertEqual(len(list((out / "resident").glob("post-request-*.json"))), 3)
            pins = {"installed": first.check_small_source_pins(first.VLLM_ROOT), "manifest_sha256": "a" * 64}
            with patch.object(first, "OUT", out), patch.object(first, "STATE", state), patch.object(first, "process_env", side_effect=environment):
                with self.assertRaisesRegex(ValueError, "request already admitted"):
                    first.attest_snapshot(snapshot, pins)
            with patch.object(repeated, "OUT", out), patch.object(repeated, "STATE", state), patch.object(repeated, "process_env", side_effect=environment):
                result = repeated.attest_snapshot(snapshot, pins)
            self.assertEqual(len(result["workers"]), 3)
            self.assertEqual(len(list((out / "resident").glob("request-*.json"))), 3)
            self.assertEqual(result["invocation_id"], snapshot[0]["InvocationID"])


if __name__ == "__main__":
    unittest.main()
