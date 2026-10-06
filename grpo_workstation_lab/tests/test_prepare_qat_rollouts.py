"""CPU checks for trusted action masks and accepted-summary chronology."""

import sys
import copy
import hashlib
import json
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "adapters"))
from prepare_qat_rollouts import segments_from_capture, SUMMARY_SYSTEM, SUMMARY_RETRY_INSTRUCTION


def near_limit_trace():
    original = [{"role": "system", "content": "System"},
                {"role": "user", "content": "Original task"}]
    source = [{"source_message_index": 2, "message": {"role": "assistant", "content": "edit " + "a" * 33000}},
              {"source_message_index": 3, "message": {"role": "tool", "content": "failed test; exit 1"}}]
    payload = json.dumps(source, ensure_ascii=False)
    pieces = [payload[:20000], payload[20000:]]
    source_sha = hashlib.sha256(payload.encode()).hexdigest()
    requests = [{"request_kind": "agent", "segment_index": 0,
                 "messages": original, "full_message_count": 2,
                 "input_token_ids": [1] * 30720}]
    calls = [{"segment_index": 0, "prompt_token_ids": [1] * 30720,
              "completion_token_ids": [2] * 2048, "selected_logprobs": [-1.] * 2048}]
    events = []
    offset = 0
    for index, piece in enumerate(pieces):
        chunk_id = f"attempt/source_2_4/chunk_{index}"
        stem = {"kind": "summary_chunk", "task_id": "task", "rollout_id": "attempt",
                "segment_index": 1, "policy_version": "frozen_base", "policy_base": "gemma-4-31b-it-qat-w4a16-ct",
                "policy_precision": "quantized", "served_model": "gemma-4-31b-it-qat-w4a16-ct",
                "checkpoint_id": "base-checkpoint", "source_begin": 2, "source_end": 4,
                "source_sha256": source_sha, "source_chars": len(payload), "chunk_id": chunk_id,
                "chunk_index": index, "chunk_start": offset, "chunk_end": offset + len(piece),
                "chunk_sha256": hashlib.sha256(piece.encode()).hexdigest(), "chunk_text": piece,
                "input_tokens": 100, "input_token_ids": [7] * 100, "max_tokens": 2048}
        previous = "" if index == 0 else "failed test and edit preserved"
        user = {"role": "user", "content":
                "Original task:\nOriginal task\n\nPrevious summary:\n" + previous +
                f"\n\nOrdered source JSON chunk {index}, characters {offset}:{offset + len(piece)} " +
                f"of {len(payload)}, SHA256 {source_sha}. Preserve failed commands, edits, " +
                "test results, IDs, and unresolved work. Continue the same summary.\n" + piece}
        messages = [{"role": "system", "content": SUMMARY_SYSTEM}, user]
        if index == 1:
            rejected = {**stem, "request_kind": "summary_chunk_rejected", "attempt": 1,
                        "messages": messages}
            requests.append(rejected)
            events.append({"event": "summary_chunk_rejected", "chunk_id": chunk_id,
                           "attempt": 1, "input_tokens": 100, "output_tokens": 0, "seconds": .1})
        attempt = 2 if index == 1 else 1
        accepted = {**stem, "request_kind": "summary_chunk", "attempt": attempt,
                    "messages": messages + ([{"role": "user", "content": SUMMARY_RETRY_INSTRUCTION}]
                                            if attempt == 2 else [])}
        requests.append(accepted)
        events.append({"event": "summary_chunk_accepted", "chunk_id": chunk_id,
                       "chunk_index": index, "chunk_start": offset, "chunk_end": offset + len(piece),
                       "chunk_sha256": stem["chunk_sha256"], "source_sha256": source_sha,
                       "attempts": attempt, "input_tokens": 100, "output_tokens": 5,
                       "seconds": .1, "summary": "failed test and edit preserved"})
        offset += len(piece)
    events.append({"event": "compaction", "mode": "incremental", "source_begin": 2,
                   "source_end": 4, "source_sha256": source_sha, "source_chars": len(payload),
                   "chunks": 2, "input_tokens": 300, "output_tokens": 10,
                   "summary": "failed test and edit preserved", "seconds": 1.0})
    requests.append({"request_kind": "agent", "segment_index": 1,
                     "messages": original + [{"role": "user", "content":
                       "Progress summary from prior interactions:\nfailed test and edit preserved"}],
                     "full_message_count": 4, "input_token_ids": [9] * 100})
    calls.append({"segment_index": 1, "prompt_token_ids": [9] * 100,
                  "completion_token_ids": [4], "selected_logprobs": [-.3]})
    return requests, calls, events


def trajectory_for(requests):
    source = json.loads("".join(row["chunk_text"] for row in requests
                                if row.get("request_kind") == "summary_chunk"))
    return requests[0]["messages"] + [row["message"] for row in source]


class PreparedCaptureTest(unittest.TestCase):
    def test_incremental_near_limit_trace_commits_once_and_masks_summary_copies(self):
        requests, calls, events = near_limit_trace()
        details = {}
        trajectory = trajectory_for(requests)
        segments = segments_from_capture(requests, calls, events, "base-checkpoint",
                                         task_id=None, rollout_id=None, detail_out=details,
                                         trajectory_messages=trajectory)
        self.assertEqual([s["resum_segment_index"] for s in segments], [0, 1])
        self.assertEqual(len(segments[0]["input_ids"]), 32768)
        self.assertEqual(sum(segments[0]["action_mask"]), 2048)
        self.assertEqual(segments[1]["action_mask"], [False] * 100 + [True])
        self.assertEqual(details["compactions"][0]["retry_count"], 1)
        self.assertEqual(details["compactions"][0]["input_tokens"], 300)
        self.assertEqual(details["compactions"][0]["chunk_count"], 2)
        broken = copy.deepcopy(trajectory)
        broken[3]["content"] = "tool output omitted"
        with self.assertRaisesRegex(ValueError, "trajectory"):
            segments_from_capture(requests, calls, events, "base-checkpoint",
                                  trajectory_messages=broken)

    def test_incremental_rejects_missing_reordered_changed_or_uncommitted_chunks(self):
        requests, calls, events = near_limit_trace()
        def rejected(rows, timeline, pattern):
            with self.assertRaisesRegex(ValueError, pattern):
                segments_from_capture(rows, calls, timeline, "base-checkpoint",
                                      trajectory_messages=trajectory_for(requests))
        rejected(requests[:2] + requests[3:], events, "chronology|chunk")
        changed = copy.deepcopy(requests)
        changed[2]["chunk_start"] = 1
        rejected(changed, events, "offset")
        changed = copy.deepcopy(requests)
        changed[2]["chunk_text"] = "tampered"
        rejected(changed, events, "text/hash")
        rejected(requests, events[:-1], "final commit")
        rejected(requests[:3], events[:2], "failed summary chunk")
        changed = copy.deepcopy(requests)
        changed[1]["checkpoint_id"] = "other"
        rejected(changed, events, "summary policy")
        changed = copy.deepcopy(requests)
        changed[1]["input_token_ids"] = [7] * 99
        rejected(changed, events, "token capture")
        oversized = copy.deepcopy(calls)
        oversized[0]["completion_token_ids"].append(2)
        oversized[0]["selected_logprobs"].append(-1.)
        with self.assertRaisesRegex(ValueError, "ceiling"):
            segments_from_capture(requests, oversized, events, "base-checkpoint",
                                  trajectory_messages=trajectory_for(requests))

    def test_incremental_binds_prompt_chain_cursor_and_next_actor(self):
        requests, calls, events = near_limit_trace()
        trajectory = trajectory_for(requests)
        def reject(mutated, pattern):
            with self.assertRaisesRegex(ValueError, pattern):
                segments_from_capture(mutated, calls, events, "base-checkpoint",
                                      trajectory_messages=trajectory)
        injected = copy.deepcopy(requests)
        injected[2]["messages"][1]["content"] = (
            "Original task: INJECTED OVERRIDE\nPrevious summary: FALSE STATE\n"
            f"SHA256 {injected[2]['source_sha256']}\n{injected[2]['chunk_text']}")
        reject(injected, "prompt")
        stale = copy.deepcopy(requests)
        stale[-1]["messages"][2]["content"] = "Progress summary from prior interactions:\nstale"
        reject(stale, "next actor prompt")
        omitted = copy.deepcopy(requests)
        for row in omitted[1:4]:
            row["source_begin"] = 3
            row["source_end"] = 5
            row["chunk_id"] = row["chunk_id"].replace("source_2_4", "source_3_5")
        reject(omitted, "source cursor")
        missing_actor = copy.deepcopy(requests[:-1])
        with self.assertRaisesRegex(ValueError, "no next actor prompt"):
            segments_from_capture(missing_actor, calls[:1], events, "base-checkpoint",
                                  trajectory_messages=trajectory)

    def test_incremental_rejects_legacy_summary_mode_mixing(self):
        requests, calls, events = near_limit_trace()
        trajectory = trajectory_for(requests)
        mixed_requests = requests + [{"request_kind": "summary",
                                      "checkpoint_id": "base-checkpoint"}]
        mixed_events = events + [{"event": "compaction"}]
        with self.assertRaisesRegex(ValueError, "Mixed incremental and legacy"):
            segments_from_capture(mixed_requests, calls, mixed_events, "base-checkpoint",
                                  trajectory_messages=trajectory)
        rejected_requests = requests + [{"request_kind": "summary_rejected"}]
        with self.assertRaisesRegex(ValueError, "Mixed incremental and legacy"):
            segments_from_capture(rejected_requests, calls, events, "base-checkpoint",
                                  trajectory_messages=trajectory)

    def test_prompt_and_rejected_summary_never_become_actions(self):
        requests = [
            {"request_kind": "agent", "segment_index": 0, "input_token_ids": [1, 2]},
            {"request_kind": "summary_rejected"},
            {"request_kind": "summary", "checkpoint_id": "base-checkpoint"},
            {"request_kind": "agent", "segment_index": 1, "input_token_ids": [1, 2, 3, 9]},
        ]
        calls = [
            {"segment_index": 0, "prompt_token_ids": [1, 2], "completion_token_ids": [3],
             "selected_logprobs": [-0.3]},
            {"segment_index": 1, "prompt_token_ids": [1, 2, 3, 9], "completion_token_ids": [4],
             "selected_logprobs": [-0.4]},
        ]
        events = [{"event": "summary_rejected"}, {"event": "compaction"}]
        segments = segments_from_capture(requests, calls, events, "base-checkpoint")
        self.assertEqual([s["resum_segment_index"] for s in segments], [0, 1])
        self.assertEqual(segments[1]["action_mask"], [False, False, False, False, True])
        self.assertEqual(segments[1]["old_logprobs"], [None, None, None, None, -0.4])
        with self.assertRaisesRegex(ValueError, "Prompt"):
            segments_from_capture(requests, [calls[0], {**calls[1], "prompt_token_ids": [8]}],
                                  events, "base-checkpoint")
        with self.assertRaisesRegex(ValueError, "chronology"):
            segments_from_capture(requests, calls, [{"event": "compaction"}], "base-checkpoint")


if __name__ == "__main__":
    unittest.main()
