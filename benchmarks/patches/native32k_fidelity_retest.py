"""Isolated native-32k fidelity retest; never launches without --run.

Apply the reviewed fidelity prompt, failure ledger, and unique-call patches first.
Run only after current diagnostics and the six-GPU probe release the GPUs.
"""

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
EXPERIMENT_ID = "resum-native32k-fidelity-ledger-v1"
TASKS = prior.TASKS
PATCHES = ("resum_summary_fidelity_prompt.patch",
           "resum_summary_failed_command_ledger.patch",
           "resum_unique_call_index.patch")


def failed_cat_evidence(directory: Path, events: list[dict]) -> dict:
    messages = read_json(directory / "trajectory.json").get("messages", [])
    commands = {}
    failure = None
    for index, message in enumerate(messages):
        if message.get("role") == "assistant":
            for call in message.get("tool_calls") or []:
                try:
                    arguments = json.loads(call["function"]["arguments"])
                    command = arguments.get("command") if isinstance(arguments, dict) else None
                    if isinstance(command, str):
                        commands[call["id"]] = command
                except (KeyError, TypeError, json.JSONDecodeError):
                    continue
        elif message.get("role") == "tool":
            match = re.match(r"\s*<returncode>(-?\d+)</returncode>",
                             str(message.get("content") or ""))
            command = commands.get(message.get("tool_call_id"), "")
            if (match and int(match.group(1)) != 0 and
                    command.startswith("cat <<EOF > rich/logging.py")):
                failure = {"message_index": index, "command_head": command.splitlines()[0],
                           "command_sha256": hashlib.sha256(command.encode()).hexdigest(),
                           "exit_code": int(match.group(1)),
                           "error_tail": str(message.get("content"))[-350:]}
                break
    affected = next((event for event in events
                     if failure and event.get("source_end", 0) > failure["message_index"]), None)
    text = (affected or {}).get("summary", "")
    failure_term = r"fail(?:ed|ure)?|error|exit(?:ed)?|returncode|nonzero|did not|could not"
    path = r"rich/logging\.py"
    mentions_failure = bool(re.search(
        rf"(?:{path}[^.!?\n]{{0,160}}\b(?:{failure_term})\b|"
        rf"\b(?:{failure_term})\b[^.!?\n]{{0,160}}{path})", text, re.IGNORECASE))
    return {"failed_cat": failure,
            "accepted_summary_source_end": (affected or {}).get("source_end"),
            "accepted_summary_sha256": hashlib.sha256(text.encode()).hexdigest() if text else None,
            "accepted_summary_mentions_failed_cat": mentions_failure,
            "accepted_summary_marks_edit_unverified": bool(re.search(
                r"unverified|needs verification|not verified|verification (?:is )?pending",
                text, re.IGNORECASE)),
            "accepted_summary": text or None}


def assess(plan: dict, job: dict) -> dict:
    row = prior.assess(plan, job)
    row["agent_call_count"] = row["model_calls"]
    row["max_steps"] = plan["max_steps"]
    if not isinstance(row["model_calls"], int) or row["model_calls"] > plan["max_steps"]:
        row["problems"].append("agent call count absent or exceeds step limit")
    directory = exp.run_dir(plan, job)
    events = [event for event in prior.records(directory / "context_events.jsonl")
              if event.get("event") == "compaction"]
    rejected = [event for event in prior.records(directory / "context_events.jsonl")
                if event.get("event") == "summary_rejected"]
    row["summary_rejections"] = [{key: event.get(key) for key in
                                   ("source_end", "attempt", "finish_reason", "error")}
                                  for event in rejected]
    if job["task"] == "rich_4070":
        fidelity = failed_cat_evidence(directory, events)
        row["failed_cat_fidelity"] = fidelity
        if not fidelity["failed_cat"]:
            row["problems"].append("failed-cat scenario not observed; fidelity gate unexercised")
        elif not fidelity["accepted_summary_mentions_failed_cat"]:
            row["problems"].append("accepted summary omitted failed-cat evidence")
        elif not fidelity["accepted_summary_marks_edit_unverified"]:
            row["problems"].append("accepted summary did not mark logging edit unverified")
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="Launch two GPU episodes")
    parser.add_argument("--expected-context-sha256", required=True)
    parser.add_argument("--expected-runner-sha256", required=True)
    args = parser.parse_args()
    plan = exp.load_plan()
    plan = {**plan, "experiment_id": EXPERIMENT_ID, "tasks": list(TASKS),
            "server_context": 32768, "groups": {"5090": plan["groups"]["5090"]},
            "max_infrastructure_attempts": 1}
    jobs = [{"id": f"summary32k/{task}", "arm": "summary32k", "task": task,
             "group": "5090", "seed": 42} for task in TASKS]
    code_hashes = {name: exp.digest(exp.ROOT / name) for name in exp.CODE_FILES}
    if code_hashes["benchmarks/resum_context.py"] != args.expected_context_sha256:
        raise RuntimeError("Reviewed context SHA256 differs; do not run")
    if code_hashes["benchmarks/run_one.py"] != args.expected_runner_sha256:
        raise RuntimeError("Reviewed runner SHA256 differs; do not run")
    patch_hashes = {name: exp.digest(Path(__file__).parent / name) for name in PATCHES}
    diagnostic_manifest_path = exp.RESULTS / "resum-native32k-summary-diagnostic-v1/manifest.json"
    reference_max_steps = read_json(diagnostic_manifest_path).get("plan", {}).get("max_steps")
    if plan["max_steps"] != reference_max_steps:
        raise RuntimeError("Step limit differs from separate native-32k diagnostic")
    diagnostic_report_path = exp.RESULTS / "resum-native32k-summary-diagnostic-v1/report.json"
    diagnostic_report = read_json(diagnostic_report_path)
    reference_agent_calls = {row["task"]: row["model_calls"]
                             for row in diagnostic_report.get("episodes", [])
                             if row.get("task") in TASKS}
    if set(reference_agent_calls) != set(TASKS):
        raise RuntimeError("Separate native-32k diagnostic report lacks agent call counts")
    if any(not isinstance(count, int) or count > reference_max_steps
           for count in reference_agent_calls.values()):
        raise RuntimeError("Separate native-32k agent call count is invalid")
    manifest = {"experiment_id": EXPERIMENT_ID, "plan": plan, "jobs": jobs,
                "code_sha256": code_hashes, "reviewed_patch_sha256": patch_hashes,
                "native32k_diagnostic_manifest_sha256": exp.digest(diagnostic_manifest_path),
                "native32k_diagnostic_report_sha256": exp.digest(diagnostic_report_path),
                "reference_agent_calls": reference_agent_calls,
                "reference_max_steps": reference_max_steps,
                "archived_anchor_replay_sha256": exp.digest(
                    exp.RESULTS / "resum-native32k-summary-source25-anchor-v1/evidence.json")}
    directory = exp.experiment_dir(plan)
    print(json.dumps({"directory": str(directory), "tasks": TASKS,
                      "server_context": 32768, "gpus": [0, 1, 5],
                      "context_sha256": args.expected_context_sha256,
                      "runner_sha256": args.expected_runner_sha256,
                      "launch": args.run}, indent=2))
    if not args.run:
        return
    for unit in ("gemma-swe-resum.service", "gemma-swe-resum-training-preflight-v2.service"):
        if subprocess.run(["systemctl", "--user", "is-active", "--quiet", unit]).returncode == 0:
            raise RuntimeError(f"GPU service still active: {unit}")
    signal.signal(signal.SIGTERM, exp.handle_signal)
    signal.signal(signal.SIGINT, exp.handle_signal)
    with (exp.RESULTS / ".scheduler.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        prior_manifest = read_json(directory / "manifest.json")
        if prior_manifest and any(prior_manifest.get(key) != value
                                  for key, value in manifest.items()):
            raise RuntimeError("Retest manifest changed; use a new experiment ID")
        if not prior_manifest:
            directory.mkdir(parents=True, exist_ok=True)
            atomic_json(directory / "manifest.json", {**manifest, "created_at": now()})
        pending = [job for job in jobs if read_json(exp.run_dir(plan, job) / "result.json").get(
            "status") != "complete"]
        if pending:
            exp.preflight(plan)
            try:
                _, server_config = exp.start_server(plan, "5090")
                for job in pending:
                    exp.episode(plan, job, server_config)
            finally:
                exp.stop_children()
                exp.cleanup_containers(directory)
        rows = [assess(plan, job) for job in jobs]
        for row in rows:
            row["reference_agent_calls"] = reference_agent_calls[row["task"]]
        report = {"experiment_id": EXPERIMENT_ID, "checked_at": now(),
                  "valid": all(not row["problems"] for row in rows), "episodes": rows,
                  "note": "Isolated fidelity diagnostic; not added to paired smoke results."}
        atomic_json(directory / "report.json", report)
        print(json.dumps({"report": str(directory / "report.json"),
                          "valid": report["valid"]}))
        if not report["valid"]:
            raise RuntimeError("Native-32k fidelity retest failed or was inconclusive")


if __name__ == "__main__":
    main()
