"""Replay saved Qwen agent histories to measure long-session MTP acceptance."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

from bench_qwen_serving import fetch, spec_counters


ROOT = Path(__file__).resolve().parents[1]
TRAJECTORY = (ROOT / "benchmarks/results/qwen3.8-27b/mini-swe-agent"
              / "fastapi_14583/trajectory.json")
ALLOWED = {"role", "content", "tool_calls", "tool_call_id", "reasoning_content"}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    messages = json.loads(TRAJECTORY.read_text())["messages"]
    rows = []
    for index, message in enumerate(messages):
        if message["role"] != "assistant":
            continue
        history = [{key: value for key, value in prior.items()
                    if key in ALLOWED and value is not None}
                   for prior in messages[:index]]
        before = spec_counters(args.base_url)
        start = time.monotonic()
        try:
            reply = fetch(args.base_url + "/v1/chat/completions", {
                "model": "qwen3.8-27b", "messages": history,
                "temperature": 0, "max_tokens": 128,
            })
            usage = reply.get("usage") or {}
            error = None
        except Exception as exc:
            usage = {}
            error = str(exc)
        after = spec_counters(args.base_url)
        drafted = after.get("num_draft_tokens_total", 0) - before.get("num_draft_tokens_total", 0)
        accepted = after.get("num_accepted_tokens_total", 0) - before.get("num_accepted_tokens_total", 0)
        row = {"message_index": index, "prompt_tokens": usage.get("prompt_tokens"),
               "completion_tokens": usage.get("completion_tokens"),
               "seconds": round(time.monotonic() - start, 3),
               "draft_acceptance_rate": round(accepted / drafted, 4) if drafted else None,
               "error": error}
        rows.append(row)
        print(json.dumps(row), flush=True)
        if error:
            break
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    main()
