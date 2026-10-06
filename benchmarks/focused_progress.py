"""Show the fixed-task experiment, winning harness, and planning ETA."""

from __future__ import annotations

import math
from statistics import median
import time
from datetime import datetime, timedelta
from pathlib import Path

from focused_runs import (HARNESSES, MODEL_ORDER, QAT, RESULTS, TERMINAL,
                          TIMEOUT_SECONDS, read_json, result, tasks, winner)


WINDOW = 2 * 3600
BASELINE_RATES = {"5090": 12.3, "4090": 2.2}  # Observed full-matrix completions/hour, Sep 25.


def counts(model: str, harnesses: tuple[str, ...], instances: list[str]) -> dict[str, int]:
    values = {"complete": 0, "resolved": 0, "timeout": 0, "running": 0,
              "stale": 0, "other": 0}
    for harness in harnesses:
        for instance in instances:
            record = result(model, harness, instance)
            status = record.get("status")
            if status == "complete":
                values["complete"] += 1
                if ((record.get("verification") or {}).get("resolved") is True
                        and (record.get("elapsed_seconds") or TIMEOUT_SECONDS + 1) <= TIMEOUT_SECONDS):
                    values["resolved"] += 1
            elif status == "timeout":
                values["timeout"] += 1
            elif status == "running":
                pid = record.get("runner_pid")
                try:
                    command = Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ")
                except (OSError, TypeError):
                    command = b""
                if (b"benchmarks/run_one.py" in command and model.encode() in command
                        and harness.encode() in command and instance.encode() in command):
                    values["running"] += 1
                else:
                    values["stale"] += 1
            else:
                values["other"] += 1
    values["done"] = values["complete"] + values["timeout"]
    return values


def recent_rate(group: str) -> float:
    cutoff = time.time() - WINDOW
    recent = 0
    instances = set(tasks())
    selected = winner()
    ports = (":8000/", ":8002/", ":8006/") if group == "5090" else (":8001/", ":8005/")
    for model in (QAT, *MODEL_ORDER):
        if model != QAT and not selected:
            continue
        directory = RESULTS / model
        if not directory.exists():
            continue
        for path in directory.glob("*/*/result.json"):
            if path.parent.name not in instances or (model != QAT and path.parent.parent.name != selected):
                continue
            record = read_json(path)
            if (path.stat().st_mtime >= cutoff and record.get("status") in TERMINAL
                    and any(port in record.get("server_url", "") for port in ports)):
                recent += 1
    return recent / (WINDOW / 3600)


def token_summary(model: str, harnesses: tuple[str, ...], instances: list[str]) -> str:
    prompt = []
    completion = []
    for harness in harnesses:
        for instance in instances:
            record = result(model, harness, instance)
            if record.get("status") not in TERMINAL:
                continue
            usage = record.get("usage") or {}
            if isinstance(usage.get("prompt_tokens"), int):
                prompt.append(usage["prompt_tokens"])
            if isinstance(usage.get("completion_tokens"), int):
                completion.append(usage["completion_tokens"])

    def display(value: float) -> str:
        if value >= 1_000_000:
            return f"{value / 1_000_000:.1f}M"
        if value >= 1_000:
            return f"{value / 1_000:.0f}k"
        return str(round(value))

    labels = []
    if prompt:
        labels.append(f"in {display(median(prompt))}")
    if completion:
        labels.append(f"out {display(median(completion))}")
    if not labels:
        return "token usage unavailable"
    sample_sizes = f"{len(prompt)}" if len(prompt) == len(completion) else (
        f"in n={len(prompt)}, out n={len(completion)}")
    return f"median tokens {' / '.join(labels)} ({sample_sizes} runs)"


def main() -> None:
    instances = tasks()
    task_count = len(instances)
    stage_one_target = task_count * len(HARNESSES)
    print(f"Focused comparison at {datetime.now().astimezone():%Y-%m-%d %H:%M %Z}")
    print(f"Tasks: {task_count} fixed, strictly calibrated; one {TIMEOUT_SECONDS // 60}-minute episode limit")
    stage_one = counts(QAT, HARNESSES, instances)
    print(f"Stage 1 — Gemma QAT × 5 harnesses: {stage_one['done']}/{stage_one_target} done, "
          f"{stage_one['resolved']} resolved within limit, {stage_one['running']} running, "
          f"{stage_one['timeout']} timed out, {stage_one['stale']} interrupted")
    for harness in HARNESSES:
        values = counts(QAT, (harness,), instances)
        tokens = token_summary(QAT, (harness,), instances)
        print(f"  {harness:16} {values['done']:2}/{task_count} done, "
              f"{values['resolved']:2} resolved; {tokens}")
    selected = winner()
    print(f"Winner: {selected or 'pending stage 1'}")
    if selected:
        target = counts(QAT, (selected,), instances)
        tokens = token_summary(QAT, (selected,), instances)
        print(f"Stage 2 — {QAT:28} {target['done']:2}/{task_count} done, "
              f"{target['resolved']:2} resolved (from stage 1); {tokens}")
        stage_two = []
        for model in MODEL_ORDER:
            values = counts(model, (selected,), instances)
            stage_two.append((model, values))
            tokens = token_summary(model, (selected,), instances)
            print(f"Stage 2 — {model:28} {values['done']:2}/{task_count} done, "
                  f"{values['resolved']:2} resolved, {values['running']} running; {tokens}")
        print("Stage 2 success rates (verified resolutions / finished episodes):")
        print(f"  {'Model':28} {'Finished':>8} {'Resolved':>9} {'Rate':>7} {'Left':>5}")
        for model, values in [(QAT, target), *stage_two]:
            rate = (f"{100 * values['resolved'] / values['done']:.1f}%"
                    if values["done"] else "n/a")
            print(f"  {model:28} {values['done']:>4}/{task_count:<3} "
                  f"{values['resolved']:>5}/{values['done']:<3} {rate:>7} "
                  f"{task_count - values['done']:>5}")
        if target["done"] == task_count and all(values["done"] == task_count for _, values in stage_two):
            models = [QAT, *(model for model, _ in stage_two)]
            ranked = []
            for model in models:
                records = [result(model, selected, instance) for instance in instances]
                resolved = sum(record.get("status") == "complete"
                               and (record.get("verification") or {}).get("resolved") is True
                               and (record.get("elapsed_seconds") or TIMEOUT_SECONDS + 1) <= TIMEOUT_SECONDS
                               for record in records)
                elapsed = sum(min(record.get("elapsed_seconds") or TIMEOUT_SECONDS,
                                  TIMEOUT_SECONDS) for record in records)
                ranked.append((model, resolved, elapsed))
            ranked.sort(key=lambda row: (-row[1], row[0]))
            print(f"Final model order on these {task_count} tasks (verified fixes; ties share a rank):")
            for model, resolved, elapsed in ranked:
                position = 1 + sum(other[1] > resolved for other in ranked)
                print(f"  {position}. {model}: {resolved}/{task_count}, {elapsed / 3600:.1f} episode-hours")
    else:
        stage_two = []
        print(f"Stage 2 — five other models × winning harness × same {task_count} tasks: "
              f"{task_count * len(MODEL_ORDER)} planned")
    for group in ("5090", "4090"):
        controller = read_json(RESULTS / f"focused_controller_{group}.json")
        measured = recent_rate(group)
        print(f"{group} GPUs: {controller.get('stage', 'not started')} "
              f"{controller.get('model', '')} {controller.get('gpus', '')}; recent {measured:.1f}/h, "
              f"planning rate {BASELINE_RATES[group]:.1f}/h")
    rate5090 = recent_rate("5090") or BASELINE_RATES["5090"]
    rate4090 = recent_rate("4090") or BASELINE_RATES["4090"]
    first_remaining = stage_one_target - stage_one["done"]
    second_remaining = (sum(task_count - values["done"] for _, values in stage_two)
                        if selected else task_count * len(MODEL_ORDER))
    historical_hours = (first_remaining + second_remaining) / (rate5090 + rate4090) + 2
    gemma_bf16 = next((values for model, values in stage_two if model == "gemma-4-31b-it"), None)
    qwen = next((values for model, values in stage_two if model == "qwen3.8-27b"), None)
    bf16_remaining = task_count - gemma_bf16["done"] if gemma_bf16 else task_count
    qwen_remaining = task_count - qwen["done"] if qwen else task_count
    other_remaining = second_remaining - bf16_remaining - qwen_remaining
    capped_hours = (math.ceil(first_remaining / 16) + math.ceil(bf16_remaining / 8)
                    + math.ceil(qwen_remaining / 8)
                    + math.ceil(other_remaining / 16)) * TIMEOUT_SECONDS / 3600 + 3
    low, high = sorted((capped_hours, historical_hours))
    start = datetime.now().astimezone()
    print(f"Planning window: ~{low:.0f}–{high:.0f} hours, "
          f"{start + timedelta(hours=low):%Y-%m-%d %H:%M} to "
          f"{start + timedelta(hours=high):%Y-%m-%d %H:%M %Z}. "
          f"Episode-cap approximation {capped_hours:.1f}h (includes six-GPU Qwen and Gemma BF16 runs); "
          f"observed-rate extrapolation "
          f"{historical_hours:.1f}h. Model loading and retries may extend the window.")


if __name__ == "__main__":
    main()
