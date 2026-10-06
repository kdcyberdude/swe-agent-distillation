"""Fresh, bounded native-32k graded episodes; requires --run to launch GPUs."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import re
import signal
import subprocess

import native32k_summary_retest as prior


exp = prior.exp
atomic_json = prior.atomic_json
now = prior.now
read_json = prior.read_json
EXPERIMENT_ID = "resum-native32k-graded-quality-v1"
TASKS = ("rich_4070", "httpx_3672")
ARCHIVE_IDS = ("resum-native32k-fidelity-ledger-v1",
               "resum-native32k-summary-replay-v2")


def command_results(messages: list[dict], start: int, end: int) -> list[dict]:
    commands = {}
    results = []
    for index, message in enumerate(messages[start:end], start):
        if message.get("role") == "assistant":
            for call in message.get("tool_calls") or []:
                function = call.get("function") or {}
                if function.get("name") != "bash":
                    continue
                try:
                    args = json.loads(function["arguments"])
                    if isinstance(args.get("command"), str):
                        commands[call["id"]] = args["command"]
                except (KeyError, TypeError, AttributeError, json.JSONDecodeError):
                    continue
        elif message.get("role") == "tool":
            content = str(message.get("content") or "")
            match = re.match(r"\s*<returncode>(-?\d+)</returncode>", content)
            command = commands.get(message.get("tool_call_id"))
            if not match or not command:
                continue
            code = int(match.group(1))
            diagnostic = bool(code == 0 and re.search(
                r"(?im)^(?:bash: .*?(?:warning|command not found)|Traceback \(most recent call last\):|"
                r"[\w.]+(?:Error|Exception): )", content))
            if code != 124 and not diagnostic:
                continue
            results.append({"message_index": index, "exit_code": code,
                            "command_head": command.splitlines()[0][:160],
                            "command_sha256": hashlib.sha256(command.encode()).hexdigest(),
                            "diagnostic_tail": content[-350:]})
    return results


def assess(plan: dict, job: dict) -> dict:
    row = prior.assess(plan, job)
    directory = exp.run_dir(plan, job)
    messages = read_json(directory / "trajectory.json").get("messages", [])
    events = prior.records(directory / "context_events.jsonl")
    compactions = [event for event in events if event.get("event") == "compaction"]
    summary_attempts = [event for event in events if event.get("event") in
                        ("compaction", "summary_rejected")]
    row["problems"] = [problem for problem in row["problems"]
                       if problem != "summary token totals disagree"]
    if (sum(event.get("input_tokens") or 0 for event in summary_attempts) !=
            row["summary_input_tokens"] or
            sum(event.get("output_tokens") or 0 for event in summary_attempts) !=
            row["summary_output_tokens"]):
        row["problems"].append("summary token totals disagree across accepted and rejected attempts")
    previous_end = 2
    audits = []
    for event in compactions:
        end = event.get("source_end")
        if not isinstance(end, int) or not previous_end <= end <= len(messages):
            row["problems"].append("compaction source_end outside trajectory")
            continue
        findings = command_results(messages, previous_end, end)
        summary = event.get("summary") or ""
        timeout_present = any(item["exit_code"] == 124 for item in findings)
        timeout_retained = bool(re.search(
            r"\b(?:timed?\s*out|timeouts?|exit(?:\s+code|\s+status)?\s*124|returncode\s*124|rc\s*124)\b",
            summary, re.IGNORECASE)) if timeout_present else None
        if timeout_present and not timeout_retained:
            row["problems"].append(f"source_end {end} summary omitted exit 124")
        audits.append({"source_start": previous_end, "source_end": end,
                       "summary_sha256": hashlib.sha256(summary.encode()).hexdigest(),
                       "timeout_retained": timeout_retained,
                       "findings": findings,
                       "zero_exit_diagnostic_requires_semantic_review": any(
                           item["exit_code"] == 0 for item in findings)})
        previous_end = end
    row["summary_fidelity_audit"] = audits
    row["summary_rejections"] = [{key: event.get(key) for key in
                                  ("source_end", "attempt", "finish_reason", "error")}
                                 for event in events if event.get("event") == "summary_rejected"]
    row["agent_call_count"] = row["model_calls"]
    row["max_steps"] = plan["max_steps"]
    if not isinstance(row["model_calls"], int) or row["model_calls"] > plan["max_steps"]:
        row["problems"].append("agent calls absent or exceed 60-step limit")
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="Launch two sequential GPU episodes")
    parser.add_argument("--expected-context-sha256", required=True)
    parser.add_argument("--expected-runner-sha256", required=True)
    args = parser.parse_args()
    base = exp.load_plan()
    plan = {**base, "experiment_id": EXPERIMENT_ID, "tasks": list(TASKS),
            "server_context": 32768, "groups": {"5090": base["groups"]["5090"]},
            "max_infrastructure_attempts": 1}
    jobs = [{"id": f"summary32k/{task}", "arm": "summary32k", "task": task,
             "group": "5090", "seed": 42} for task in TASKS]
    frozen = read_json(exp.RESULTS / ARCHIVE_IDS[0] / "manifest.json")["plan"]
    if {key: value for key, value in plan.items() if key != "experiment_id"} != {
            key: value for key, value in frozen.items() if key != "experiment_id"}:
        raise RuntimeError("Frozen native-32k QAT plan changed")
    code_hashes = {name: exp.digest(exp.ROOT / name) for name in exp.CODE_FILES}
    if code_hashes["benchmarks/resum_context.py"] != args.expected_context_sha256:
        raise RuntimeError("Reviewed context SHA256 differs")
    if code_hashes["benchmarks/run_one.py"] != args.expected_runner_sha256:
        raise RuntimeError("Reviewed runner SHA256 differs")
    archives = {archive: {name: exp.digest(exp.RESULTS / archive / name) for name in names}
                for archive, names in ((ARCHIVE_IDS[0], ("manifest.json", "report.json")),
                                       (ARCHIVE_IDS[1], ("semantic_assessment.json", "source_end90/report.json")))}
    manifest = {"experiment_id": EXPERIMENT_ID, "plan": plan, "jobs": jobs,
                "source_sha256": {"benchmarks/resum_plan.json": exp.digest(exp.PLAN),
                                  "benchmarks/task_ids.json": exp.digest(exp.ROOT / "benchmarks/task_ids.json"),
                                  "data/tasks.jsonl": exp.digest(exp.ROOT / "data/tasks.jsonl"),
                                  **code_hashes},
                "controller_sha256": exp.digest(Path(__file__)), "archive_sha256": archives,
                "quality_gate": "fresh held-out grade plus episode integrity; summary semantics reviewed separately"}
    directory = exp.experiment_dir(plan)
    if directory.exists():
        raise RuntimeError(f"Fresh experiment directory already exists: {directory}")
    print(json.dumps({"directory": str(directory), "tasks": TASKS,
                      "server_context": plan["server_context"], "gpus": [0, 1, 5],
                      "code_sha256": code_hashes, "launch": args.run}, indent=2))
    if not args.run:
        return
    for unit in ("gemma-swe-resum.service", "gemma-swe-resum-training-preflight-v2.service"):
        if subprocess.run(["systemctl", "--user", "is-active", "--quiet", unit]).returncode == 0:
            raise RuntimeError(f"GPU service still active: {unit}")
    signal.signal(signal.SIGTERM, exp.handle_signal)
    signal.signal(signal.SIGINT, exp.handle_signal)
    with (exp.RESULTS / ".scheduler.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if busy := exp.gpu_processes(list(range(6))):
            raise RuntimeError(f"GPU probe or other compute process still active: {busy}")
        exp.preflight(plan)
        if directory.exists():
            raise RuntimeError("Experiment directory appeared during preflight")
        directory.mkdir()
        atomic_json(directory / "manifest.json", {**manifest, "created_at": now()})
        try:
            _, server_config = exp.start_server(plan, "5090")
            for job in jobs:
                exp.episode(plan, job, server_config)
        finally:
            exp.stop_children()
            exp.cleanup_containers(directory)
        rows = [assess(plan, job) for job in jobs]
        report = {"experiment_id": EXPERIMENT_ID, "checked_at": now(),
                  "integrity_valid": all(not row["problems"] for row in rows),
                  "resolved": {row["task"]: row["resolved"] for row in rows},
                  "episodes": rows,
                  "note": "Fresh graded episodes; no inherited report or gate. Audit flags require semantic review."}
        atomic_json(directory / "report.json", report)
        print(json.dumps({"report": str(directory / "report.json"),
                          "integrity_valid": report["integrity_valid"],
                          "resolved": report["resolved"]}))
        if not report["integrity_valid"]:
            raise RuntimeError("Native-32k graded rerun failed episode integrity checks")


if __name__ == "__main__":
    main()
