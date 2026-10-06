"""Measure MTP acceptance during sustained task-like generation."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import time

from transformers import AutoTokenizer

from bench_qwen_serving import ROOT, fetch, prompts, spec_counters


def generate(base: str, prompt: str) -> dict:
    start = time.monotonic()
    reply = fetch(base + "/v1/chat/completions", {
        "model": "qwen3.8-27b", "messages": [{"role": "user", "content": prompt}],
        "temperature": 0, "max_tokens": 8192,
    })
    return {"seconds": round(time.monotonic() - start, 3),
            "completion_tokens": (reply.get("usage") or {}).get("completion_tokens"),
            "finish_reason": reply["choices"][0]["finish_reason"]}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(ROOT / "models/qwen3.8-27b",
                                               local_files_only=True)
    corpus = prompts(tokenizer, 10000, 8)
    windows = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(generate, args.base_url, prompt) for prompt in corpus]
        previous = spec_counters(args.base_url)
        start = time.monotonic()
        while not all(future.done() for future in futures):
            time.sleep(15)
            current = spec_counters(args.base_url)
            drafted = (current.get("num_draft_tokens_total", 0)
                       - previous.get("num_draft_tokens_total", 0))
            accepted = (current.get("num_accepted_tokens_total", 0)
                        - previous.get("num_accepted_tokens_total", 0))
            row = {"elapsed_seconds": round(time.monotonic() - start, 1),
                   "active_requests": sum(not future.done() for future in futures),
                   "draft_acceptance_rate": round(accepted / drafted, 4) if drafted else None,
                   "draft_tokens": drafted}
            windows.append(row)
            print(json.dumps(row), flush=True)
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps({"windows": windows}, indent=2) + "\n")
            previous = current
        replies = [future.result() for future in futures]
    args.output.write_text(json.dumps({"windows": windows, "replies": replies}, indent=2) + "\n")


if __name__ == "__main__":
    main()
