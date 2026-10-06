"""Validate saved summary-mode episodes and report unobservable compaction gates."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


INPUT_CAP = 32768
OUTPUT_CAP = 32768
TOTAL_CAP = 32768
GROUP_SIZE = 6


def rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def episode_weights(action_counts: list[int], group_size: int = GROUP_SIZE) -> list[float]:
    if not action_counts or any(not isinstance(count, int) or count < 1 for count in action_counts):
        raise ValueError("each segment needs positive action count")
    if group_size < 1:
        raise ValueError("group size must be positive")
    total = sum(action_counts)
    return [count / (group_size * total) for count in action_counts]


def audit(run_dir: Path, *, prepared_segments: list[dict] | None = None,
          require_handoff: bool = False, near_limit_margin: int = 512) -> dict:
    result = json.loads((run_dir / "result.json").read_text())
    if result.get("status") != "complete" or result.get("history_mode") != "summary":
        raise ValueError("complete summary-mode runner result required")
    if near_limit_margin < 0 or near_limit_margin >= OUTPUT_CAP:
        raise ValueError("invalid near-limit margin")
    requests = rows(run_dir / "context_requests.jsonl")
    calls = rows(run_dir / "training_calls.jsonl")
    events = rows(run_dir / "context_events.jsonl")
    if not requests or not calls or len(calls) != result.get("model_calls"):
        raise ValueError("agent capture is incomplete")
    call_index = accepted = rejected = 0
    source_end = 2
    summaries = []
    handoffs = []
    counts = []
    for request in requests:
        kind = request.get("request_kind")
        if kind in ("summary", "summary_rejected"):
            count, limit = request.get("input_tokens"), request.get("max_tokens")
            if (not isinstance(count, int) or count < 1 or count > INPUT_CAP or
                    not isinstance(limit, int) or limit < 1 or limit > OUTPUT_CAP or
                    count + limit > TOTAL_CAP):
                raise ValueError("summary call exceeds token ceilings")
            if (request.get("policy_version") != "frozen_base" or
                    request.get("checkpoint_id") != result.get("model_revision") or
                    request.get("served_model") != result.get("summary_model_alias") or
                    request.get("rollout_id") != result.get("rollout_id")):
                raise ValueError("summary is not bound to frozen base")
            if kind == "summary":
                end = request.get("source_end")
                if not isinstance(end, int) or end <= source_end:
                    raise ValueError("accepted summary did not advance source cursor")
                source_end = end
                accepted += 1
                summaries.append({"source_end": end, "input_tokens": count,
                                  "max_output_tokens": limit})
            else:
                rejected += 1
            continue
        if kind != "agent" or call_index >= len(calls):
            raise ValueError("unknown context request or extra agent call")
        call = calls[call_index]
        prompt, completion, probs = (call.get(key) for key in
                                     ("prompt_token_ids", "completion_token_ids", "selected_logprobs"))
        if (request.get("segment_index") != call_index or
                call.get("segment_index") != call_index or
                request.get("rollout_id") != result.get("rollout_id") or
                call.get("rollout_id") != result.get("rollout_id") or
                not isinstance(prompt, list) or not prompt or
                not isinstance(completion, list) or not completion or
                not isinstance(probs, list) or len(probs) != len(completion) or
                any(not isinstance(p, int) or p < 0 for p in prompt + completion) or
                any(not isinstance(p, (int, float)) or not math.isfinite(p) for p in probs)):
            raise ValueError("missing original agent token/logprob capture")
        if prompt != request.get("input_token_ids") or request.get("input_tokens") != len(prompt):
            raise ValueError("agent prompt is not the captured pre-action context")
        max_tokens = request.get("max_tokens")
        if (len(prompt) > INPUT_CAP or len(completion) > OUTPUT_CAP or
                len(prompt) + len(completion) > TOTAL_CAP or
                not isinstance(max_tokens, int) or max_tokens < len(completion) or
                max_tokens > min(OUTPUT_CAP, TOTAL_CAP - len(prompt))):
            raise ValueError("agent call exceeds token ceilings")
        choice = (call.get("response", {}).get("choices") or [{}])[0]
        token_logs = (choice.get("logprobs") or {}).get("content")
        response_ids = choice.get("token_ids")
        if response_ids is None:
            response_ids = (choice.get("provider_specific_fields") or {}).get("token_ids")
        if (call.get("response", {}).get("prompt_token_ids") != prompt or
                response_ids != completion or not isinstance(token_logs, list) or
                len(token_logs) != len(completion) or
                any(item.get("token") != f"token_id:{token}" or item.get("logprob") != prob
                    for item, token, prob in zip(token_logs, completion, probs)) or
                call.get("policy_version") != result.get("policy_version") or
                call.get("checkpoint_id") != result.get("policy_checkpoint")):
            raise ValueError("agent response or policy differs from original request")
        if prepared_segments is not None:
            if call_index >= len(prepared_segments):
                raise ValueError("prepared segments are incomplete")
            segment = prepared_segments[call_index]
            if (segment.get("input_ids") != prompt + completion or
                    segment.get("action_mask") != [False] * len(prompt) + [True] * len(completion) or
                    segment.get("old_logprobs") != [None] * len(prompt) + probs or
                    segment.get("resum_segment_index") != accepted):
                raise ValueError("prepared segment trains prompt, tool output, or copied summary")
        if len(completion) >= OUTPUT_CAP - near_limit_margin:
            handoffs.append({"agent_index": call_index, "accepted_summaries_before": accepted})
        counts.append(len(completion))
        call_index += 1
    if call_index != len(calls) or (prepared_segments is not None and len(prepared_segments) != len(calls)):
        raise ValueError("agent calls or prepared segments are incomplete")
    if (accepted != sum(event.get("event") == "compaction" for event in events) or
            rejected != sum(event.get("event") == "summary_rejected" for event in events)):
        raise ValueError("summary events and requests disagree")
    compacted = [event for event in events if event.get("event") == "compaction"]
    if [event.get("source_end") for event in compacted] != [item["source_end"] for item in summaries]:
        raise ValueError("accepted summary source boundaries differ")
    for event in compacted:
        if (not isinstance(event.get("summary"), str) or not event["summary"].strip() or
                event.get("finish_reason") == "length"):
            raise ValueError("accepted summary content is missing or truncated")
    if accepted != (result.get("context_management") or {}).get("summary_count", 0):
        raise ValueError("summary count differs from runner result")
    # A near-limit completion must be followed by an accepted compaction before
    # the next action to qualify the handoff test. A final call has no handoff.
    if require_handoff:
        if not handoffs or all(item["agent_index"] == len(calls) - 1 for item in handoffs):
            raise ValueError("no near-limit completion followed by another action")
        chronology = [(row.get("request_kind"), row.get("segment_index")) for row in requests]
        for item in handoffs:
            if item["agent_index"] == len(calls) - 1:
                continue
            left = chronology.index(("agent", item["agent_index"]))
            right = chronology.index(("agent", item["agent_index"] + 1))
            if not any(kind == "summary" for kind, _ in chronology[left + 1:right]):
                raise ValueError("near-limit output lacked an accepted summary before next action")
    return {"status": "trace_valid", "agent_calls": len(calls),
            "accepted_summaries": accepted, "rejected_summaries": rejected,
            "summaries": summaries, "near_limit_completions": handoffs,
            "prepared_masks_checked": prepared_segments is not None,
            "episode_segment_weights": episode_weights(counts),
            "unobservable": ["summary_exact_output_token_ids",
                             "summary_faithfulness_to_workspace_state",
                             "actual_optimizer_loss_reduction"],
            "full_compaction_qualification": False}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--prepared-segments", type=Path,
                        help="JSON list of this episode's trainer segments")
    parser.add_argument("--require-handoff", action="store_true")
    args = parser.parse_args()
    segments = json.loads(args.prepared_segments.read_text()) if args.prepared_segments else None
    print(json.dumps(audit(args.run_dir, prepared_segments=segments,
                           require_handoff=args.require_handoff), indent=2))


if __name__ == "__main__":
    main()
