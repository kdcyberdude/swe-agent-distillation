"""Run one gated ReSum extension GPU group without occupying the other group.

Use --group 4090 beside BF16 base collection, then --group 5090 after BF16
releases GPUs 0,1,5. Both group processes share one frozen 48-task manifest.
The original full run-extension action remains available for sequential use.
"""

from __future__ import annotations

import argparse
import fcntl
import json
from pathlib import Path
import signal
import subprocess

import resum_collect as collect
import resum_experiments as experiment
from resum_progress import atomic_json, now, read_json


ROOT = Path(__file__).resolve().parents[1]
RESULTS = experiment.RESULTS
BASE_STATUS = collect.RESULTS / "base/controller_status.json"
GROUPS = ("4090", "5090")
ORIGINAL_UPDATE = experiment.update_job


def directory(plan: dict) -> Path:
    return experiment.experiment_dir(plan)


def group_jobs(plan: dict, group: str) -> list[dict]:
    return [job for job in experiment.ordered_jobs(plan) if job["group"] == group]


def with_progress_lock(plan: dict, job: dict, stage: str, **fields: object) -> None:
    path = directory(plan) / ".progress.lock"
    with path.open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        ORIGINAL_UPDATE(plan, job, stage, **fields)


def preflight(plan: dict, group: str) -> None:
    if services := experiment.active_legacy_services():
        raise RuntimeError(f"Legacy GPU services active: {services}")
    if subprocess.run(["systemctl", "--user", "is-active", "--quiet",
                       "gemma-swe-resum.service"], capture_output=True, timeout=10).returncode == 0:
        raise RuntimeError("Old smoke campaign service is active")
    if group == "5090":
        if read_json(BASE_STATUS).get("stage") != "complete":
            raise RuntimeError("BF16 base collection must complete before 5090 extension")
        if subprocess.run(["systemctl", "--user", "is-active", "--quiet",
                           "gemma-swe-resum-base-rollouts.service"],
                          capture_output=True, timeout=10).returncode == 0:
            raise RuntimeError("BF16 base collection service still owns 5090 GPUs")
    selected = plan["groups"][group]
    if busy := experiment.gpu_processes(selected["gpus"]):
        raise RuntimeError(f"GPU group {group} has compute processes: {busy}")
    if experiment.port_occupied(selected["port"]):
        raise RuntimeError(f"GPU group {group} port is occupied: {selected['port']}")
    if subprocess.run(["docker", "info"], capture_output=True, timeout=20).returncode:
        raise RuntimeError("Docker is unavailable")
    if not (ROOT / "models" / experiment.MODEL / "model.safetensors").is_file():
        raise RuntimeError("QAT checkpoint is missing")
    if not experiment.AGENT_PYTHON.is_file() or not experiment.SERVER_PYTHON.is_file():
        raise RuntimeError("Benchmark Python environments are missing")


def freeze_group_manifest(plan: dict) -> None:
    root = directory(plan)
    with (root / ".manifest.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        experiment.ensure_manifest(plan, write=True)
        expected = {"schema_version": 1,
                    "extension_manifest_sha256": experiment.digest(root / "manifest.json"),
                    "controller_sha256": experiment.digest(Path(__file__)),
                    "container_cleanup_sha256": experiment.digest(ROOT / "benchmarks/resum_collect.py"),
                    "groups": {name: [job["id"] for job in group_jobs(plan, name)]
                               for name in GROUPS}}
        path = root / "group_controller_manifest.json"
        prior = read_json(path)
        if prior and any(prior.get(key) != value for key, value in expected.items()):
            raise RuntimeError("Group controller/manifest changed; use a new experiment ID")
        if not prior:
            atomic_json(path, {**expected, "created_at": now()})


def group_status(plan: dict, group: str, stage: str, **fields: object) -> None:
    path = directory(plan) / f"group_{group}_status.json"
    state = read_json(path)
    state.update(fields)
    state["group"] = group
    state["stage"] = stage
    state["updated_at"] = now()
    state.setdefault("events", []).append({"at": now(), "stage": stage})
    atomic_json(path, state)


def finalize_if_complete(plan: dict) -> bool:
    root = directory(plan)
    with (root / ".manifest.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if any(read_json(experiment.run_dir(plan, job) / "result.json").get("status")
               not in {"complete", "timeout"} for job in experiment.ordered_jobs(plan)):
            return False
        report_path = root / "report.json"
        if not report_path.exists():
            atomic_json(report_path, experiment.report(plan))
        return True


def run_group(plan: dict, group: str) -> None:
    root = directory(plan)
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".extension_mode.lock").open("a+") as mode_lock, \
            (root / f".group_{group}.lock").open("a+") as group_lock:
        fcntl.flock(mode_lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
        fcntl.flock(group_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        freeze_group_manifest(plan)
        jobs = group_jobs(plan, group)
        pending = [job for job in jobs if read_json(experiment.run_dir(plan, job) / "result.json").get("status")
                   not in {"complete", "timeout"}]
        if not pending:
            group_status(plan, group, "complete", completed_jobs=len(jobs))
            finalize_if_complete(plan)
            return
        try:
            preflight(plan, group)
            group_status(plan, group, "server_starting", pending_jobs=len(pending))
            experiment.update_job = with_progress_lock
            try:
                _, server_config = experiment.start_server(plan, group)
                group_status(plan, group, "server_ready", server_config=str(server_config),
                             server_config_sha256=experiment.digest(server_config))
                experiment.run_group(plan, group, server_config)
                remaining = [job["id"] for job in jobs if read_json(
                    experiment.run_dir(plan, job) / "result.json").get("status") not in {"complete", "timeout"}]
                if remaining:
                    raise RuntimeError(f"Group {group} has incomplete episodes: {remaining}")
            finally:
                try:
                    experiment.stop_children()
                finally:
                    try:
                        collect.cleanup_owned_containers([experiment.run_dir(plan, job) for job in jobs])
                    finally:
                        experiment.wait_gpu_release(plan["groups"][group]["gpus"])
            group_status(plan, group, "complete", completed_jobs=len(jobs))
            finalize_if_complete(plan)
        except BaseException as exc:
            group_status(plan, group, "error", error=repr(exc))
            raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("dry-run", "status", "run"))
    parser.add_argument("--group", choices=GROUPS, required=True)
    args = parser.parse_args()
    plan = experiment.assessed_extension_plan(experiment.load_plan())
    root = directory(plan)
    if args.action == "dry-run":
        print(json.dumps({"experiment_id": plan["experiment_id"], "group": args.group,
                          "jobs": group_jobs(plan, args.group),
                          "result_dir": str(root)}, indent=2))
    elif args.action == "status":
        print(json.dumps({"group": read_json(root / f"group_{args.group}_status.json"),
                          "manifest": read_json(root / "group_controller_manifest.json"),
                          "report_exists": (root / "report.json").exists()}, indent=2))
    else:
        signal.signal(signal.SIGTERM, experiment.handle_signal)
        signal.signal(signal.SIGINT, experiment.handle_signal)
        run_group(plan, args.group)


if __name__ == "__main__":
    main()
