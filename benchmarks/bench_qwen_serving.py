"""Measure Qwen serving speed on fixed, task-shaped text prompts."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import statistics
import time
import urllib.request

from transformers import AutoTokenizer


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = "qwen3.8-27b"
SCENARIOS = (("single", 1024, 1, 256),
             ("typical", 10000, 8, 512),
             ("long", 33000, 4, 512),
             ("high_concurrency", 4000, 12, 256),
             ("cross_32k_boundary", 32500, 1, 512),
             ("after_32k_boundary", 1024, 1, 256))


def fetch(url: str, body: dict | None = None) -> dict | str:
    data = json.dumps(body).encode() if body is not None else None
    request = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=900) as response:
        raw = response.read().decode()
    return json.loads(raw) if body is not None else raw


def spec_counters(base: str) -> dict[str, float]:
    metrics = fetch(base + "/metrics")
    assert isinstance(metrics, str)
    counters = {}
    for name in ("num_draft_tokens_total", "num_accepted_tokens_total"):
        match = re.search(rf'^vllm:spec_decode_{name}{{[^\n]*}} ([0-9.eE+-]+)$',
                          metrics, re.MULTILINE)
        if match:
            counters[name] = float(match.group(1))
    return counters


def prompts(tokenizer: AutoTokenizer, target: int, count: int) -> list[str]:
    tasks = [json.loads(line) for line in (ROOT / "data/tasks.jsonl").open()]
    output = []
    for index in range(count):
        focus = tasks[index * 7 % len(tasks)]
        header = (f"Issue {focus['instance_id']}. Analyze this software issue carefully, "
                  "then provide a detailed implementation plan and code-level reasoning.\n"
                  f"{focus['problem_statement']}\n\nRelated issue context:\n")
        pieces = [header]
        cursor = index + 1
        while len(tokenizer.encode("".join(pieces), add_special_tokens=False)) < target:
            task = tasks[cursor % len(tasks)]
            pieces.append(f"\nIssue {task['instance_id']}: {task['problem_statement']}\n")
            cursor += 1
        ids = tokenizer.encode("".join(pieces), add_special_tokens=False)
        output.append(tokenizer.decode(ids[:target]))
    return output


def run_request(base: str, model: str, prompt: str, output_len: int) -> dict:
    started = time.monotonic()
    response = fetch(base + "/v1/chat/completions", {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "max_tokens": output_len,
    })
    assert isinstance(response, dict)
    usage = response.get("usage") or {}
    return {"seconds": round(time.monotonic() - started, 3),
            "prompt_tokens": usage.get("prompt_tokens", 0),
            "completion_tokens": usage.get("completion_tokens", 0),
            "finish_reason": response["choices"][0]["finish_reason"],
            "text": response["choices"][0]["message"].get("content") or "",
            "reasoning": (response["choices"][0]["message"].get("reasoning_content")
                          or response["choices"][0]["message"].get("reasoning") or "")}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--label", required=True)
    parser.add_argument("--scenarios", nargs="+", choices=[row[0] for row in SCENARIOS],
                        help="Scenario names (default: all)")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(ROOT / "models" / args.model,
                                               local_files_only=True)
    scenarios = [row for row in SCENARIOS if not args.scenarios or row[0] in args.scenarios]
    corpus = {name: prompts(tokenizer, length, count)
              for name, length, count, _ in scenarios}
    run_request(args.base_url, args.model, prompts(tokenizer, 512, 1)[0], 64)
    results = []
    for name, length, count, output_len in scenarios:
        before = spec_counters(args.base_url)
        start = time.monotonic()
        with ThreadPoolExecutor(max_workers=count) as pool:
            replies = list(pool.map(lambda prompt: run_request(args.base_url, args.model,
                                                               prompt, output_len), corpus[name]))
        elapsed = time.monotonic() - start
        after = spec_counters(args.base_url)
        drafted = after.get("num_draft_tokens_total", 0) - before.get("num_draft_tokens_total", 0)
        accepted = after.get("num_accepted_tokens_total", 0) - before.get("num_accepted_tokens_total", 0)
        row = {"scenario": name, "target_prompt_tokens": length,
               "concurrency": count, "max_output_tokens": output_len,
               "wall_seconds": round(elapsed, 3),
               "output_tokens_per_second": round(sum(r["completion_tokens"] for r in replies) / elapsed, 2),
               "median_request_seconds": round(statistics.median(r["seconds"] for r in replies), 3),
               "draft_acceptance_rate": round(accepted / drafted, 4) if drafted else None,
               "replies": replies}
        results.append(row)
        print(json.dumps({key: value for key, value in row.items() if key != "replies"}), flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"label": args.label, "model": args.model,
                                       "scenarios": results}, indent=2) + "\n")


if __name__ == "__main__":
    main()
