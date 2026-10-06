"""Fresh graded httpx compaction rerun at 16k trigger; requires --run for GPUs."""

from __future__ import annotations

import argparse
import fcntl
import json
from pathlib import Path
import signal
import subprocess

import native32k_graded_quality_rerun as prior


exp = prior.exp
atomic_json = prior.atomic_json
now = prior.now
read_json = prior.read_json
EXPERIMENT_ID = "resum-native32k-graded-quality-v2-httpx"
PARENT_ID = prior.EXPERIMENT_ID
TASK = "httpx_3672"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="Launch one GPU episode")
    parser.add_argument("--expected-context-sha256", required=True)
    parser.add_argument("--expected-runner-sha256", required=True)
    args = parser.parse_args()
    parent = exp.RESULTS / PARENT_ID
    parent_manifest = parent / "manifest.json"
    parent_report = parent / "report.json"
    frozen = read_json(parent_manifest)
    if (frozen.get("experiment_id") != PARENT_ID or
        read_json(parent_report).get("experiment_id") != PARENT_ID):
        raise RuntimeError("Frozen v1 graded parent artifacts are missing")
    base = exp.load_plan()
    plan = {**base, "experiment_id": EXPERIMENT_ID, "tasks": [TASK],
            "server_context": 32768, "groups": {"5090": base["groups"]["5090"]},
            "max_infrastructure_attempts": 1, "compaction_threshold": 16000}
    expected_plan = {**frozen["plan"], "experiment_id": EXPERIMENT_ID,
                     "tasks": [TASK], "compaction_threshold": 16000}
    if plan != expected_plan:
        raise RuntimeError("V2 differs from frozen v1 beyond task and compaction threshold")
    job = {"id": f"summary32k/{TASK}", "arm": "summary32k", "task": TASK,
           "group": "5090", "seed": 42}
    code_hashes = {name: exp.digest(exp.ROOT / name) for name in exp.CODE_FILES}
    if code_hashes["benchmarks/resum_context.py"] != args.expected_context_sha256:
        raise RuntimeError("Reviewed context SHA256 differs")
    if code_hashes["benchmarks/run_one.py"] != args.expected_runner_sha256:
        raise RuntimeError("Reviewed runner SHA256 differs")
    source_hashes = {"benchmarks/resum_plan.json": exp.digest(exp.PLAN),
                     "benchmarks/task_ids.json": exp.digest(exp.ROOT / "benchmarks/task_ids.json"),
                     "data/tasks.jsonl": exp.digest(exp.ROOT / "data/tasks.jsonl"),
                     **code_hashes}
    if source_hashes != frozen.get("source_sha256"):
        raise RuntimeError("V2 source hashes differ from graded v1")
    manifest = {"experiment_id": EXPERIMENT_ID, "plan": plan, "jobs": [job],
                "source_sha256": source_hashes,
                "controller_sha256": exp.digest(Path(__file__)),
                "auditor_sha256": exp.digest(Path(prior.__file__)),
                "parent_sha256": {"manifest.json": exp.digest(parent_manifest),
                                  "report.json": exp.digest(parent_report)}}
    directory = exp.experiment_dir(plan)
    if directory.exists():
        raise RuntimeError(f"Fresh experiment directory already exists: {directory}")
    print(json.dumps({"directory": str(directory), "task": TASK,
                      "seed": 42, "max_steps": 60, "server_context": 32768,
                      "compaction_threshold": 16000, "gpus": [0, 1, 5],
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
        if busy := exp.gpu_processes([0, 1, 5]):
            raise RuntimeError(f"QAT GPU group still active: {busy}")
        exp.preflight(plan)
        if directory.exists():
            raise RuntimeError("Experiment directory appeared during preflight")
        directory.mkdir()
        atomic_json(directory / "manifest.json", {**manifest, "created_at": now()})
        try:
            _, server_config = exp.start_server(plan, "5090")
            exp.episode(plan, job, server_config)
        finally:
            exp.stop_children()
            exp.cleanup_containers(directory)
        row = prior.assess(plan, job)
        report = {"experiment_id": EXPERIMENT_ID, "checked_at": now(),
                  "integrity_valid": not row["problems"], "resolved": row["resolved"],
                  "episodes": [row],
                  "note": "One fresh graded httpx episode; v1 resolved no-compaction control is preserved."}
        atomic_json(directory / "report.json", report)
        print(json.dumps({"report": str(directory / "report.json"),
                          "integrity_valid": report["integrity_valid"],
                          "resolved": report["resolved"]}))
        if not report["integrity_valid"]:
            raise RuntimeError("V2 native-32k compaction episode failed integrity checks")


if __name__ == "__main__":
    main()
