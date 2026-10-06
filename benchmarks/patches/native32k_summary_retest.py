"""Proposed isolated, native-32k summary diagnostic; never runs without --run.

Run only after the summary telemetry fix is installed and the campaign/probe
services have stopped. This diagnostic is not part of the paired smoke report.
"""

from __future__ import annotations

import argparse
import fcntl
import json
from pathlib import Path
import signal
import subprocess
import sys

BENCHMARKS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BENCHMARKS))

import resum_experiments as exp  # noqa: E402
from resum_progress import atomic_json, episode_summary, now, read_json  # noqa: E402


EXPERIMENT_ID = "resum-native32k-summary-diagnostic-v1"
TASKS = ("rich_4070", "httpx_3672")


def records(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def assess(plan: dict, job: dict) -> dict:
    directory = exp.run_dir(plan, job)
    result = read_json(directory / "result.json")
    summary = episode_summary(result, directory, 32768)
    events = [row for row in records(directory / "context_events.jsonl")
              if row.get("event") == "compaction"]
    problems = []
    if result.get("status") != "complete":
        problems.append("episode did not complete")
    if not events or summary["summary_count"] != len(events):
        problems.append("compaction absent or count mismatch")
    if any(row.get("finish_reason") != "stop" for row in events):
        problems.append("summary finish_reason absent or non-stop")
    if any(not isinstance(row.get("input_tokens"), int) or
           not isinstance(row.get("output_tokens"), int) or row["output_tokens"] <= 0
           for row in events):
        problems.append("summary token accounting absent")
    if sum(row.get("input_tokens") or 0 for row in events) != summary["summary_input_tokens"] or sum(
        row.get("output_tokens") or 0 for row in events) != summary["summary_output_tokens"]:
        problems.append("summary token totals disagree")
    if summary["context_violation"] or summary["context_errors"] or not summary["checked_context_requests"]:
        problems.append("context accounting failed")
    if result.get("exit", {}).get("exit_status") is None:
        problems.append("agent exit absent")
    if not isinstance(result.get("verification", {}).get("resolved"), bool):
        problems.append("grade absent")
    return {**job, **summary,
            "agent_exit": result.get("exit", {}).get("exit_status"),
            "agent_finish_reason_counts": result.get("usage", {}).get("stop_reason_counts", {}),
            "compactions": [{key: row.get(key) for key in
                             ("source_end", "input_tokens", "output_tokens", "finish_reason")}
                            for row in events],
            "problems": problems}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="Launch the two GPU episodes")
    parser.add_argument("--expected-context-sha256", required=True,
                        help="SHA256 of the reviewed, post-fix resum_context.py")
    args = parser.parse_args()

    plan = exp.load_plan()
    plan = {**plan, "experiment_id": EXPERIMENT_ID, "tasks": list(TASKS),
            "server_context": 32768, "groups": {"5090": plan["groups"]["5090"]},
            "max_infrastructure_attempts": 1}
    jobs = [{"id": f"summary32k/{task}", "arm": "summary32k", "task": task,
             "group": "5090", "seed": 42} for task in TASKS]
    code_hashes = {name: exp.digest(exp.ROOT / name) for name in exp.CODE_FILES}
    actual_context_hash = code_hashes["benchmarks/resum_context.py"]
    if actual_context_hash != args.expected_context_sha256:
        raise RuntimeError("Reviewed context code SHA256 differs; do not run")
    manifest = {"experiment_id": EXPERIMENT_ID, "plan": plan, "jobs": jobs,
                "code_sha256": code_hashes,
                "smoke_manifest_sha256": exp.digest(exp.RESULTS / "resum-smoke-v3/manifest.json"),
                "native32k_report_sha256": exp.digest(exp.RESULTS / "resum-32k-compat-v1/report.json")}
    directory = exp.experiment_dir(plan)
    print(json.dumps({"directory": str(directory), "tasks": TASKS,
                      "server_context": 32768, "gpus": [0, 1, 5],
                      "post_fix_context_sha256": actual_context_hash,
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
        prior = read_json(directory / "manifest.json")
        if prior and any(prior.get(key) != value for key, value in manifest.items()):
            raise RuntimeError("Diagnostic manifest changed; use a new experiment ID")
        if not prior:
            directory.mkdir(parents=True, exist_ok=True)
            atomic_json(directory / "manifest.json", {**manifest, "created_at": now()})
        pending = [job for job in jobs if read_json(exp.run_dir(plan, job) / "result.json").get("status") != "complete"]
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
        report = {"experiment_id": EXPERIMENT_ID, "checked_at": now(),
                  "valid": all(not row["problems"] for row in rows), "episodes": rows,
                  "note": "Diagnostic only; not added to smoke pairs or quality gate."}
        atomic_json(directory / "report.json", report)
        print(json.dumps({"report": str(directory / "report.json"), "valid": report["valid"]}))
        if not report["valid"]:
            raise RuntimeError("Native-32k summary diagnostic failed its evidence checks")


if __name__ == "__main__":
    main()
