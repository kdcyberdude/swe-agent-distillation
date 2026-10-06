"""CPU trace checks for token ceilings, summary chronology, and masks."""

import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "adapters"))
import compaction_probe as probe


def write_rows(path, values):
    path.write_text("".join(json.dumps(value) + "\n" for value in values))


class CompactionProbeTest(unittest.TestCase):
    def test_episode_weights_are_equal_across_unequal_segment_counts(self):
        self.assertEqual(sum(probe.episode_weights([2, 8])), 1 / 6)
        self.assertEqual(sum(probe.episode_weights([1])), 1 / 6)

    def test_summary_handoff_and_prompt_mask(self):
        with tempfile.TemporaryDirectory() as name, patch.object(probe, "INPUT_CAP", 8), \
                patch.object(probe, "OUTPUT_CAP", 8), patch.object(probe, "TOTAL_CAP", 16):
            run = Path(name)
            result = {"status": "complete", "history_mode": "summary", "model_calls": 2,
                      "rollout_id": "r", "model_revision": "base-sha",
                      "summary_model_alias": "base", "policy_version": "base",
                      "policy_checkpoint": "base-sha", "context_management": {"summary_count": 1}}
            (run / "result.json").write_text(json.dumps(result))
            requests = [
                {"request_kind": "agent", "segment_index": 0, "rollout_id": "r",
                 "input_tokens": 2, "input_token_ids": [1, 2], "max_tokens": 8},
                {"request_kind": "summary", "source_end": 3, "rollout_id": "r",
                 "policy_version": "frozen_base", "checkpoint_id": "base-sha",
                 "served_model": "base", "input_tokens": 5, "max_tokens": 3},
                {"request_kind": "agent", "segment_index": 1, "rollout_id": "r",
                 "input_tokens": 3, "input_token_ids": [1, 2, 10], "max_tokens": 8},
            ]
            calls = [
                {"segment_index": 0, "rollout_id": "r", "prompt_token_ids": [1, 2],
                 "completion_token_ids": [3] * 7, "selected_logprobs": [-1.0] * 7,
                 "response": {"prompt_token_ids": [1, 2], "choices": [{"token_ids": [3] * 7,
                     "logprobs": {"content": [{"token": "token_id:3", "logprob": -1.0}] * 7}}]},
                 "policy_version": "base", "checkpoint_id": "base-sha"},
                {"segment_index": 1, "rollout_id": "r", "prompt_token_ids": [1, 2, 10],
                 "completion_token_ids": [4], "selected_logprobs": [-0.5],
                 "response": {"prompt_token_ids": [1, 2, 10], "choices": [{"token_ids": [4],
                     "logprobs": {"content": [{"token": "token_id:4", "logprob": -0.5}]}}]},
                 "policy_version": "base", "checkpoint_id": "base-sha"},
            ]
            write_rows(run / "context_requests.jsonl", requests)
            write_rows(run / "training_calls.jsonl", calls)
            write_rows(run / "context_events.jsonl", [{"event": "compaction", "source_end": 3,
                                                         "summary": "work done", "finish_reason": "stop"}])
            segments = [
                {"input_ids": [1, 2] + [3] * 7,
                 "action_mask": [False] * 2 + [True] * 7,
                 "old_logprobs": [None] * 2 + [-1.0] * 7,
                 "resum_segment_index": 0},
                {"input_ids": [1, 2, 10, 4],
                 "action_mask": [False] * 3 + [True],
                 "old_logprobs": [None] * 3 + [-0.5],
                 "resum_segment_index": 1},
            ]
            outcome = probe.audit(run, prepared_segments=segments,
                                  require_handoff=True, near_limit_margin=1)
            self.assertEqual(outcome["accepted_summaries"], 1)
            self.assertFalse(outcome["full_compaction_qualification"])
            segments[1]["action_mask"][2] = True
            with self.assertRaisesRegex(ValueError, "trains prompt"):
                probe.audit(run, prepared_segments=segments, near_limit_margin=1)
            requests.pop(1)
            write_rows(run / "context_requests.jsonl", requests)
            with self.assertRaisesRegex(ValueError, "summary events"):
                probe.audit(run, near_limit_margin=1)


if __name__ == "__main__":
    unittest.main()
