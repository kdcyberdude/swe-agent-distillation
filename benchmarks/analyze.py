"""Summarize cached local-agent runs without changing them."""

from __future__ import annotations

import csv
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path

from run_one import GRADER_VERSION, ROOT, grader_image_id


MODELS = [
    "gemma-4-31b-it-qat-w4a16-ct", "gemma-4-31b-it", "qwen3.8-27b",
    "muse-glimmer-30b", "agentic-27b",
]
HARNESSES = ["mini-swe-agent", "live-swe-agent", "codex", "claude-code", "pi"]
RESULTS = ROOT / "benchmarks/results"


def why(record: dict, directory: Path) -> str:
    if not record:
        if (directory / "uncapped_attempt/metadata.json").exists():
            return "uncapped_attempt_interrupted"
        if (directory / "web_tool_attempt/metadata.json").exists():
            return "web_tool_loop_interrupted"
        if (directory / "resource_attempt/metadata.json").exists():
            return "kv_cache_preemption_interrupted"
        return "not_started"
    if not record.get("status") or record.get("status") == "running":
        return "run_started_not_finished"
    if record.get("status") == "interrupted":
        return "runner_interrupted"
    if record.get("status") != "complete":
        return f"runner_error: {record.get('error_type', 'unknown')}"
    verification = record.get("verification", {})
    if verification.get("resolved"):
        return "resolved"
    intervention = directory / "intervention.json"
    if intervention.exists():
        return json.loads(intervention.read_text()).get("kind", "agent_intervention")
    exit_status = (record.get("exit") or {}).get("exit_status")
    if exit_status and exit_status != "Submitted":
        return f"agent_exit_{exit_status}"
    if record.get("exit_code", 0):
        return f"agent_exit_{record['exit_code']}"
    if not record.get("patch_bytes"):
        return "empty_patch"
    stage = verification.get("failure_stage")
    if stage != "pytest":
        return stage or "verification_error"
    log = directory / "verification_pytest.log"
    if log.exists():
        for line in log.read_text(errors="replace").splitlines():
            if line.startswith("E   "):
                return "pytest: " + line[4:][:180]
        for line in log.read_text(errors="replace").splitlines():
            if line.startswith(("FAILED ", "ERROR ")):
                return "pytest: " + line[:180]
    return "pytest_failed"


def main() -> None:
    tasks = [json.loads(line) for line in (ROOT / "data/tasks.jsonl").open()]
    image_id = grader_image_id()
    rows = []
    calibrated_tasks = set()
    strict_calibrated_tasks = set()
    for model in MODELS:
        for harness in HARNESSES:
            for task in tasks:
                instance = task["instance_id"]
                directory = RESULTS / model / harness / instance
                path = directory / "result.json"
                record = json.loads(path.read_text()) if path.exists() else {}
                uncapped_attempt = directory / "uncapped_attempt/metadata.json"
                uncapped_metadata = json.loads(uncapped_attempt.read_text()) if uncapped_attempt.exists() else {}
                web_attempt = directory / "web_tool_attempt/metadata.json"
                web_metadata = json.loads(web_attempt.read_text()) if web_attempt.exists() else {}
                resource_attempt = directory / "resource_attempt/metadata.json"
                resource_metadata = json.loads(resource_attempt.read_text()) if resource_attempt.exists() else {}
                option_error = directory / "harness_option_error/result.json"
                intervention = directory / "intervention.json"
                calibration_path = RESULTS / "calibration" / instance / "result.json"
                calibration = json.loads(calibration_path.read_text()) if calibration_path.exists() else {}
                valid_grader = (
                    calibration.get("reference_patch", {}).get("resolved") is True
                    and calibration.get("grader_version") == GRADER_VERSION
                    and calibration.get("grader_image_id") == image_id
                )
                if valid_grader:
                    calibrated_tasks.add(instance)
                exclusions = calibration.get("reference_patch", {}).get("excluded_tests", [])
                strict_grader = valid_grader and not exclusions
                if strict_grader:
                    strict_calibrated_tasks.add(instance)
                usage = record.get("usage") or {}
                calls = usage.get("per_call_usage") or []
                cached_values = [call["cached_input"] for call in calls
                                 if isinstance(call.get("cached_input"), int)]
                cached_input = sum(cached_values) if calls and len(cached_values) == len(calls) else None
                verification = record.get("verification") or {}
                rows.append({
                    "model": model, "harness": harness, "instance_id": instance,
                    "repo": task["repo"], "status": record.get("status", "interrupted" if record or uncapped_metadata or web_metadata or resource_metadata else "missing"),
                    "reference_patch_passes": valid_grader,
                    "reference_patch_passes_strict": strict_grader,
                    "environment_exclusions": ";".join(exclusions),
                    "resolved": verification.get("resolved"),
                    "failure_reason": why(record, directory),
                    "prompt_tokens": usage.get("prompt_tokens"),
                    "cached_input_tokens": cached_input,
                    "uncached_input_tokens": (
                        usage["prompt_tokens"] - cached_input
                        if cached_input is not None and isinstance(usage.get("prompt_tokens"), int) else None
                    ),
                    "completion_tokens": usage.get("completion_tokens"),
                    "reasoning_tokens": usage.get("reasoning_tokens"),
                    "peak_prompt_tokens": usage.get("peak_prompt_tokens"),
                    "peak_context_fraction": (
                        usage["peak_prompt_tokens"] / record["context_window"]
                        if isinstance(usage.get("peak_prompt_tokens"), int)
                        and isinstance(record.get("context_window"), int)
                        and record["context_window"] > 0 else None
                    ),
                    "usage_scope": usage.get("usage_scope", "llm_call" if usage else None),
                    "usage_source": usage.get("usage_source"),
                    "reported_calls": usage.get("reported_calls", usage.get("llm_calls_with_usage")),
                    "length_limited_calls": usage.get("length_limited_calls"),
                    "stop_reason_counts": json.dumps(usage.get("stop_reason_counts")) if usage.get("stop_reason_counts") else "",
                    "failed_requests": usage.get("failed_requests"),
                    "model_calls": record.get("model_calls"),
                    "exit_code": record.get("exit_code"),
                    "agent_exit_status": (record.get("exit") or {}).get("exit_status"),
                    "error_type": record.get("error_type"),
                    "started_at": record.get("started_at"),
                    "finished_at": record.get("finished_at"),
                    "elapsed_seconds": record.get("elapsed_seconds"),
                    "uncapped_attempt_elapsed_seconds": uncapped_metadata.get("elapsed_seconds"),
                    "uncapped_attempt_path": str(uncapped_attempt) if uncapped_metadata else "",
                    "web_tool_attempt_elapsed_seconds": web_metadata.get("elapsed_seconds"),
                    "web_tool_attempt_path": str(web_attempt) if web_metadata else "",
                    "resource_attempt_path": str(resource_attempt) if resource_metadata else "",
                    "resource_attempt_trace_preserved": resource_metadata.get("trace_preserved", True) if resource_metadata else None,
                    "prior_attempt_count": len(list((directory / "prior_attempts").iterdir())) if (directory / "prior_attempts").exists() else 0,
                    "prior_attempt_path": record.get("prior_attempt_path") or "",
                    "harness_option_error_path": str(option_error) if option_error.exists() else "",
                    "intervention_path": str(intervention) if intervention.exists() else "",
                    "context_window": record.get("context_window"),
                    "max_output_tokens_per_call": record.get("max_output_tokens_per_call"),
                    "requested_reasoning_effort": record.get("requested_reasoning_effort"),
                    "patch_bytes": record.get("patch_bytes"),
                    "lines_added": record.get("lines_added"),
                    "lines_deleted": record.get("lines_deleted"),
                    "harness_version": record.get("harness_version"),
                    "runner_revision": record.get("runner_revision"),
                    "runner_pid": record.get("runner_pid"),
                    "server_url": record.get("server_url"),
                    "anthropic_proxy_url": record.get("anthropic_proxy_url"),
                    "client_model_alias": record.get("client_model_alias"),
                    "disabled_harness_tools": ";".join(record.get("disabled_harness_tools", [])),
                    "model_revision": record.get("model_revision"),
                    "grader_version": record.get("grader_version"),
                    "grader_image_id": record.get("grader_image_id"),
                    "result_path": str(path) if path.exists() else "",
                })
    output = RESULTS / "analysis.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    def median(values: list[int | float]) -> str:
        return f"{statistics.median(values):,.0f}" if values else "—"

    def p90(values: list[int | float]) -> str:
        return f"{sorted(values)[math.ceil(0.9 * len(values)) - 1]:,.0f}" if values else "—"

    lines = [
        "# Local agent exploration", "",
        f"Recorded attempts: {sum(row['status'] != 'missing' for row in rows):,} / {len(rows):,}.",
        f"Reference patches passing with no exclusions: {len(strict_calibrated_tasks)} / {len(tasks)}.",
        f"Reference patches passing with documented environment exclusions: {len(calibrated_tasks)} / {len(tasks)}.",
        "", "Results on tasks with excluded environment tests are exploratory and reported separately.",
        "", "## Model and harness results", "",
        "| Model | Harness | Finished | Resolved strict | Resolved with exclusions | Median input tokens | Median output tokens | Median peak context | Median minutes |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in rows:
        groups[row["model"], row["harness"]].append(row)
    for model in MODELS:
        for harness in HARNESSES:
            group = groups[model, harness]
            finished = [row for row in group if row["status"] == "complete"]
            calibrated = [row for row in finished if row["reference_patch_passes"]]
            resolved = sum(row["resolved"] is True for row in calibrated)
            strict = [row for row in finished if row["reference_patch_passes_strict"]]
            strict_resolved = sum(row["resolved"] is True for row in strict)
            lines.append(
                f"| {model} | {harness} | {len(finished)}/129 | {strict_resolved}/{len(strict)} | "
                f"{resolved}/{len(calibrated)} | "
                f"{median([r['prompt_tokens'] for r in finished if isinstance(r['prompt_tokens'], int)])} | "
                f"{median([r['completion_tokens'] for r in finished if isinstance(r['completion_tokens'], int)])} | "
                f"{median([r['peak_prompt_tokens'] for r in finished if isinstance(r['peak_prompt_tokens'], int)])} | "
                f"{median([r['elapsed_seconds'] / 60 for r in finished if isinstance(r['elapsed_seconds'], (float, int))])} |"
            )
    lines += [
        "", "## Token and context distributions", "",
        "Statistics use completed runs only. Input counts include repeated context; a prompt's peak is one call, not the sum across calls.",
        "", "| Model | Harness | Input p90 | Output p90 | Reasoning median | Cached input share | Peak context p90 | Calls median | Replies at limit | Minutes p90 |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for model in MODELS:
        for harness in HARNESSES:
            finished = [row for row in groups[model, harness] if row["status"] == "complete"]
            cache_rows = [row for row in finished if isinstance(row["cached_input_tokens"], int)
                          and isinstance(row["prompt_tokens"], int)]
            cached_share = (
                f"{100 * sum(row['cached_input_tokens'] for row in cache_rows) / sum(row['prompt_tokens'] for row in cache_rows):.1f}%"
                if cache_rows and sum(row["prompt_tokens"] for row in cache_rows) else "—"
            )
            context_p90 = [100 * row["peak_context_fraction"] for row in finished
                           if isinstance(row["peak_context_fraction"], (int, float))]
            cap_rows = [row["length_limited_calls"] for row in finished
                        if isinstance(row["length_limited_calls"], int)]
            lines.append(
                f"| {model} | {harness} | "
                f"{p90([r['prompt_tokens'] for r in finished if isinstance(r['prompt_tokens'], int)])} | "
                f"{p90([r['completion_tokens'] for r in finished if isinstance(r['completion_tokens'], int)])} | "
                f"{median([r['reasoning_tokens'] for r in finished
                           if isinstance(r['reasoning_tokens'], int) and (r['reported_calls'] or 0) > 0])} | "
                f"{cached_share} | {p90(context_p90) + '%' if context_p90 else '—'} | "
                f"{median([r['reported_calls'] for r in finished if isinstance(r['reported_calls'], int)])} | "
                f"{sum(cap_rows) if cap_rows else '—'} | "
                f"{p90([r['elapsed_seconds'] / 60 for r in finished if isinstance(r['elapsed_seconds'], (int, float))])} |"
            )
    lines += ["", "## Failure reasons", "", "| Reason | Runs |", "| --- | ---: |"]
    for reason, count in Counter(row["failure_reason"] for row in rows if row["status"] != "missing").most_common():
        lines.append(f"| {reason.replace('|', '\\|')} | {count} |")
    lines += [
        "", "## Task outcomes", "",
        "| Task | Repository | Finished | Resolved | Input tokens | Output tokens | Highest prompt context | Main failure |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for task in tasks:
        task_rows = [row for row in rows if row["instance_id"] == task["instance_id"]
                     and row["status"] == "complete"]
        if not task_rows:
            continue
        failures = Counter(row["failure_reason"] for row in task_rows if row["resolved"] is not True)
        main_failure = failures.most_common(1)[0][0] if failures else "—"
        input_tokens = sum(row["prompt_tokens"] or 0 for row in task_rows)
        output_tokens = sum(row["completion_tokens"] or 0 for row in task_rows)
        peaks = [row["peak_prompt_tokens"] for row in task_rows
                 if isinstance(row["peak_prompt_tokens"], int)]
        lines.append(
            f"| {task['instance_id']} | {task['repo']} | {len(task_rows)}/25 | "
            f"{sum(row['resolved'] is True for row in task_rows)} | {input_tokens:,} | "
            f"{output_tokens:,} | {max(peaks):,} | {main_failure.replace('|', '\\|')} |"
        )
    lines += [
        "", "## Reading the detailed data", "",
        "`analysis.csv` has one row per model, harness, and task, including missing runs. Each result path holds",
        "the raw event stream or trajectory, patch, test log, model usage, and version metadata.",
        "Codex and Claude Code record per-request usage through local telemetry proxies and retain CLI",
        "whole-turn totals separately. Other harnesses report per-call usage when their API response or event stream",
        "includes it. Input tokens include repeated context; cached and uncached input are separated when",
        "the API reports cache usage. Missing cache fields are shown as unknown, not zero; the local",
        "Claude Messages proxy currently does not report separate reasoning or cache-read tokens.", "",
    ]
    (RESULTS / "analysis.md").write_text("\n".join(lines))
    print(output)
    print(RESULTS / "analysis.md")


if __name__ == "__main__":
    main()
