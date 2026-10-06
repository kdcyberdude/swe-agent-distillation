"""Run and resume the isolated, paired ReSum inference experiment.

The smoke stage never schedules a larger evaluation or training. Those stages
require a separate assessment record written after inspection of the results.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import hashlib
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

from resum_progress import atomic_json, episode_summary, now, read_json


ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "benchmarks/resum_plan.json"
RESULTS = ROOT / "benchmarks/results/resum"
AGENT_PYTHON = ROOT / "benchmarks/agent-env/bin/python"
SERVER_PYTHON = ROOT / "benchmarks/.venv/bin/python"
MODEL = "gemma-4-31b-it-qat-w4a16-ct"
CODE_FILES = (
    "benchmarks/run_one.py", "benchmarks/resum_experiments.py",
    "benchmarks/resum_progress.py", "benchmarks/resum_context.py",
    "benchmarks/serve_model.py",
    "benchmarks/vendor/mini-swe-agent/src/minisweagent/agents/default.py",
)
ARM_NAMES = ("append262k", "recent32k", "summary32k")
GROUP_NAMES = ("5090", "4090")
INFRA_ERROR_TYPES = {"ConnectionError", "ConnectError", "APIConnectionError",
                     "APITimeoutError", "TimeoutError", "ServiceUnavailableError"}
STOP = threading.Event()
CHILDREN: set[subprocess.Popen] = set()
CHILDREN_LOCK = threading.Lock()
PROGRESS_LOCK = threading.Lock()


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_plan() -> dict:
    plan = json.loads(PLAN.read_text())
    if plan["model"] != MODEL or plan["harness"] != "mini-swe-agent":
        raise ValueError("ReSum smoke requires the QAT model and mini-swe-agent")
    if tuple(plan["arms"]) != ARM_NAMES or tuple(plan["groups"]) != GROUP_NAMES:
        raise ValueError("Unexpected experiment arm or GPU group")
    if set(sum((group["gpus"] for group in plan["groups"].values()), [])) != set(range(6)):
        raise ValueError("GPU plan must use exactly devices 0–5")
    if len(plan["tasks"]) != 8 or len(set(plan["tasks"])) != 8:
        raise ValueError("Smoke plan must contain eight distinct tasks")
    canonical = json.loads((ROOT / "benchmarks/task_ids.json").read_text())
    if isinstance(canonical, dict):
        canonical = canonical.get("task_ids", canonical.get("tasks", []))
    if not all(task in canonical for task in plan["tasks"]):
        raise ValueError("Smoke plan contains an unknown canonical task")
    if plan["server_context"] != 262144 or any(
        plan["arms"][name]["context"] != (262144 if name == "append262k" else 32768)
        for name in ARM_NAMES
    ):
        raise ValueError("Context configuration differs from the approved smoke test")
    return plan


def ordered_jobs(plan: dict) -> list[dict]:
    # A fixed permutation spreads the longer historical trajectories across waves.
    task_order = ((0, 3, 6, 1, 4, 7, 2, 5) if len(plan["tasks"]) == 8
                  else tuple(range(len(plan["tasks"]))))
    jobs = []
    for seed in plan.get("seeds", [plan["seed"]]):
        for wave, index in enumerate(task_order):
            task = plan["tasks"][index]
            for offset in range(3):
                arm = ARM_NAMES[(index + offset + (seed - plan["seed"])) % 3]
                group = GROUP_NAMES[(index + ARM_NAMES.index(arm) +
                                     (seed - plan["seed"])) % 2]
                suffix = f"/seed_{seed}" if "seeds" in plan else ""
                jobs.append({"id": f"{arm}/{task}{suffix}", "task": task, "arm": arm,
                             "group": group, "wave": wave, "order": len(jobs),
                             "seed": seed})
    return jobs


def desired_manifest(plan: dict) -> dict:
    model_dir = ROOT / "models" / MODEL
    model_config = model_dir / "config.json"
    weights = model_dir / "model.safetensors"
    return {
        "schema_version": 1,
        "experiment_id": plan["experiment_id"],
        "created_at": now(),
        "plan": plan,
        "plan_sha256": digest(PLAN),
        "code_sha256": {name: digest(ROOT / name) for name in CODE_FILES},
        "task_ids_sha256": digest(ROOT / "benchmarks/task_ids.json"),
        "focused_tasks_sha256": digest(ROOT / "benchmarks/focused_tasks.json"),
        "task_data_sha256": digest(ROOT / "data/tasks.jsonl"),
        "model_config_sha256": digest(model_config) if model_config.exists() else None,
        "model_weights": {"path": str(weights), "size": weights.stat().st_size,
                          "mtime_ns": weights.stat().st_mtime_ns} if weights.exists() else None,
        "assessment_gate_sha256": plan.get("assessment_gate_sha256"),
        "jobs": ordered_jobs(plan),
        "serving_note": "Both replicas serve 262144; run_one enforces each arm's client context.",
    }


def experiment_dir(plan: dict) -> Path:
    return RESULTS / plan["experiment_id"]


def ensure_manifest(plan: dict, *, write: bool) -> dict:
    directory = experiment_dir(plan)
    path = directory / "manifest.json"
    desired = desired_manifest(plan)
    existing = read_json(path)
    if existing:
        compared = ("plan", "plan_sha256", "code_sha256", "task_ids_sha256",
                    "focused_tasks_sha256", "task_data_sha256", "model_config_sha256",
                    "model_weights", "assessment_gate_sha256", "jobs")
        changed = [key for key in compared if existing.get(key) != desired.get(key)]
        if changed:
            raise RuntimeError(f"Experiment manifest changed ({', '.join(changed)}); use a new experiment ID")
        return existing
    if write:
        atomic_json(path, desired)
    return desired


def run_dir(plan: dict, job: dict) -> Path:
    directory = experiment_dir(plan) / job["arm"] / job["task"]
    return directory / f"seed_{job['seed']}" if "seeds" in plan else directory


def progress_path(plan: dict) -> Path:
    return experiment_dir(plan) / "progress.json"


def update_job(plan: dict, job: dict, stage: str, **fields: object) -> None:
    with PROGRESS_LOCK:
        path = progress_path(plan)
        state = read_json(path) or {"experiment_id": plan["experiment_id"], "jobs": {}}
        item = state["jobs"].setdefault(job["id"], {"group": job["group"], "events": []})
        item.update(fields)
        item["stage"] = stage
        item["updated_at"] = now()
        item["events"].append({"at": now(), "stage": stage})
        state["updated_at"] = now()
        atomic_json(path, state)


def register(process: subprocess.Popen) -> None:
    with CHILDREN_LOCK:
        CHILDREN.add(process)


def unregister(process: subprocess.Popen) -> None:
    with CHILDREN_LOCK:
        CHILDREN.discard(process)


def stop_process(process: subprocess.Popen) -> None:
    if process.poll() is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        process.wait(timeout=20)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait()


def stop_children(*, request_stop: bool = False) -> None:
    if request_stop:
        STOP.set()
    with CHILDREN_LOCK:
        processes = list(CHILDREN)
    for process in processes:
        stop_process(process)


def wait_gpu_release(indices: list[int], timeout_seconds: int = 120) -> None:
    """Wait for owned model workers to leave GPUs after their API leader exits."""
    deadline = time.monotonic() + timeout_seconds
    while busy := gpu_processes(indices):
        if time.monotonic() >= deadline:
            raise RuntimeError(f"GPU workers did not release within {timeout_seconds}s: {busy}")
        time.sleep(2)


def handle_signal(signum: int, _frame: object) -> None:
    print(json.dumps({"at": now(), "stage": "stopping", "signal": signum}), flush=True)
    stop_children(request_stop=True)


def active_legacy_services() -> list[str]:
    active = []
    for service in ("gemma-swe-5090.service", "gemma-swe-4090.service"):
        for scope in ((), ("--user",)):
            result = subprocess.run(["systemctl", *scope, "is-active", "--quiet", service],
                                    capture_output=True, timeout=10)
            if result.returncode == 0:
                active.append(("user:" if scope else "system:") + service)
    return active


def gpu_processes(indices: list[int]) -> list[dict]:
    inventory = subprocess.run(["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"],
                               capture_output=True, text=True, check=True, timeout=20)
    uuids = {int(parts[0].strip()): parts[1].strip() for line in inventory.stdout.splitlines()
             if len(parts := line.split(",")) == 2}
    if not all(index in uuids for index in indices):
        raise RuntimeError(f"Missing GPUs in inventory: {indices}")
    apps = subprocess.run(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid",
                           "--format=csv,noheader"], capture_output=True, text=True,
                          check=True, timeout=20)
    selected = {uuids[index]: index for index in indices}
    return [{"gpu": selected[parts[0].strip()], "pid": int(parts[1].strip())}
            for line in apps.stdout.splitlines() if len(parts := line.split(",")) == 2
            and parts[0].strip() in selected and parts[1].strip().isdigit()]


def port_occupied(port: int) -> bool:
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=2):
            return True
    except OSError:
        return False


def port_ready(port: int) -> bool:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=3) as response:
            return response.status == 200
    except (OSError, urllib.error.URLError):
        return False


def preflight(plan: dict) -> None:
    if services := active_legacy_services():
        raise RuntimeError(f"Old GPU services are still active: {services}")
    if not (ROOT / "models" / MODEL / "model.safetensors").exists():
        raise RuntimeError("QAT checkpoint is missing")
    if not AGENT_PYTHON.exists() or not SERVER_PYTHON.exists():
        raise RuntimeError("Benchmark Python environments are missing")
    if subprocess.run(["docker", "info"], capture_output=True, timeout=20).returncode:
        raise RuntimeError("Docker is not ready")
    for group in plan["groups"].values():
        if busy := gpu_processes(group["gpus"]):
            raise RuntimeError(f"Foreign GPU compute processes detected: {busy}")
        if port_occupied(group["port"]):
            raise RuntimeError(f"Server port {group['port']} is already occupied")


def start_server(plan: dict, group_name: str) -> tuple[subprocess.Popen, Path]:
    group = plan["groups"][group_name]
    if busy := gpu_processes(group["gpus"]):
        raise RuntimeError(f"GPU group {group_name} became busy before launch: {busy}")
    directory = experiment_dir(plan)
    args = [str(SERVER_PYTHON), str(ROOT / "benchmarks/serve_model.py"), MODEL,
            "--port", str(group["port"]), "--gpus", ",".join(map(str, group["gpus"])),
            "--parallel", str(group["parallel"]), "--max-model-len", str(plan["server_context"]),
            "--max-num-seqs", str(plan["max_num_seqs"]), "--gpu-memory-utilization",
            str(group["gpu_memory_utilization"]), "--language-model-only"]
    log_path = directory / f"server_{group_name}.log"
    env = os.environ.copy()
    for key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "OPENAI_API_KEY",
                "ANTHROPIC_API_KEY", "VLLM_API_KEY"):
        env.pop(key, None)
    launched_at = time.time()
    with log_path.open("a") as output:
        process = subprocess.Popen(args, cwd=ROOT, env=env, stdout=output,
                                   stderr=subprocess.STDOUT, start_new_session=True)
    register(process)
    deadline = time.monotonic() + 1800
    while time.monotonic() < deadline and not STOP.is_set():
        if process.poll() is not None:
            raise RuntimeError(f"QAT server {group_name} exited {process.returncode}; see {log_path}")
        if port_ready(group["port"]):
            label = "_".join(map(str, group["gpus"]))
            source = ROOT / "benchmarks/results" / MODEL / f"server_config_gpus_{label}.json"
            config = read_json(source)
            argv = config.get("argv", [])
            expected = (("--port", str(group["port"])),
                        ("--max-model-len", str(plan["server_context"])),
                        ("--pipeline-parallel-size", str(group["parallel"])))
            if (source.stat().st_mtime < launched_at - 2 or
                config.get("gpus") != ",".join(map(str, group["gpus"])) or any(
                flag not in argv or argv[argv.index(flag) + 1] != value for flag, value in expected
            )):
                raise RuntimeError(f"QAT server configuration mismatch for {group_name}")
            snapshot = directory / f"server_config_{group_name}.json"
            atomic_json(snapshot, config)
            return process, snapshot
        time.sleep(5)
    raise RuntimeError(f"QAT server {group_name} did not become ready")


def cleanup_containers(directory: Path) -> None:
    listing = subprocess.run(["docker", "ps", "-q", "--filter",
                              "ancestor=gemma-swe-sandbox:public"], capture_output=True,
                             text=True, timeout=20)
    if not listing.stdout.strip():
        return
    details = subprocess.run(["docker", "inspect", *listing.stdout.split()],
                             capture_output=True, text=True, timeout=20, check=True)
    for container in json.loads(details.stdout):
        if any(mount.get("Type") == "bind" and mount.get("Destination") == "/workspace"
               and Path(mount["Source"]).is_relative_to(directory)
               for mount in container.get("Mounts", [])):
            subprocess.run(["docker", "rm", "-f", container["Id"]],
                           capture_output=True, timeout=30, check=True)


def is_infrastructure_failure(result: dict, returncode: int | None) -> bool:
    if not result or result.get("status") in (None, "running"):
        return True
    if result.get("status") != "error":
        return False
    if result.get("error_type") in INFRA_ERROR_TYPES:
        return True
    message = str(result.get("error", "")).lower()
    return any(token in message for token in ("connection refused", "server disconnected",
                                               "connection reset", "service unavailable"))


def episode(plan: dict, job: dict, server_config: Path) -> dict:
    directory = run_dir(plan, job)
    output = directory / "result.json"
    prior = read_json(output)
    def summary(result: dict) -> dict:
        return episode_summary(result, directory, plan["arms"][job["arm"]]["context"])
    if prior.get("status") in {"complete", "timeout"} or (
        prior.get("status") == "error" and not is_infrastructure_failure(prior, None)
    ):
        update_job(plan, job, "recovered", result=summary(prior))
        return prior
    progress = read_json(progress_path(plan)).get("jobs", {}).get(job["id"], {})
    attempts = int(progress.get("attempts", 0))
    if attempts >= plan["max_infrastructure_attempts"]:
        update_job(plan, job, "infrastructure_exhausted", attempts=attempts)
        return {}
    while attempts < plan["max_infrastructure_attempts"] and not STOP.is_set():
        attempts += 1
        cleanup_containers(directory)
        directory.mkdir(parents=True, exist_ok=True)
        arm = plan["arms"][job["arm"]]
        group = plan["groups"][job["group"]]
        argv = [str(AGENT_PYTHON), str(ROOT / "benchmarks/run_one.py"),
                "--model", MODEL, "--harness", plan["harness"], "--instance", job["task"],
                "--base-url", f"http://127.0.0.1:{group['port']}/v1",
                "--context", str(arm["context"]), "--server-config", str(server_config),
                "--output-dir", str(directory), "--history-mode", arm["history_mode"],
                "--max-output-tokens", str(plan["max_output_tokens"]),
                "--temperature", str(plan["temperature"]), "--top-p", str(plan["top_p"]),
                "--seed", str(job["seed"]), "--max-steps", str(plan["max_steps"]),
                "--tool-timeout-seconds", str(plan["tool_timeout_seconds"]),
                "--compaction-threshold", str(plan["compaction_threshold"]),
                "--summary-max-tokens", str(plan["summary_max_tokens"])]
        if prior or any(directory.iterdir()):
            argv.append("--force-resume")
        if plan["capture_training_data"]:
            argv.append("--capture-training-data")
        update_job(plan, job, "running", attempts=attempts, started_at=now(),
                   server_config_sha256=digest(server_config), command=argv)
        with (directory / "scheduler.log").open("a") as log:
            process = subprocess.Popen(argv, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                       start_new_session=True)
        register(process)
        try:
            try:
                returncode = process.wait(timeout=plan["timeout_seconds"])
            except subprocess.TimeoutExpired:
                stop_process(process)
                cleanup_containers(directory)
                result = read_json(output)
                result.update(status="timeout", elapsed_seconds=plan["timeout_seconds"],
                              episode_timeout_seconds=plan["timeout_seconds"],
                              finished_at=now(), error="Episode wall time limit reached")
                atomic_json(output, result)
                update_job(plan, job, "timeout", result=summary(result),
                           finished_at=now())
                return result
        finally:
            unregister(process)
        result = read_json(output)
        if result.get("status") in {"complete", "timeout"}:
            update_job(plan, job, result["status"], result=summary(result),
                       exit_code=returncode, finished_at=now())
            return result
        if not is_infrastructure_failure(result, returncode):
            update_job(plan, job, "error", result=summary(result),
                       exit_code=returncode, finished_at=now())
            return result
        update_job(plan, job, "infrastructure_failure", result=summary(result),
                   exit_code=returncode, finished_at=now())
        prior = result
    update_job(plan, job, "infrastructure_exhausted", attempts=attempts)
    return {}


def run_group(plan: dict, group: str, server_config: Path) -> None:
    jobs = [job for job in ordered_jobs(plan) if job["group"] == group]
    for batch, workers in ((jobs[:2], plan["warmup_workers_per_group"]),
                           (jobs[2:], plan["max_workers_per_group"])):
        if STOP.is_set():
            return
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(episode, plan, job, server_config) for job in batch]
            for future in as_completed(futures):
                future.result()
        if batch and batch[0] == jobs[0]:
            unhealthy = []
            for job in batch:
                result = read_json(run_dir(plan, job) / "result.json")
                metrics = episode_summary(result, run_dir(plan, job),
                                          plan["arms"][job["arm"]]["context"])
                if (result.get("status") not in {"complete", "timeout"} or
                    metrics["context_errors"] or metrics["context_violation"] or
                    not metrics["checked_context_requests"] or
                    not (metrics["model_calls"] or
                         (result.get("usage") or {}).get("reported_calls"))):
                    unhealthy.append(job["id"])
            if unhealthy:
                raise RuntimeError(f"Warmup unhealthy on {group}: {unhealthy}; concurrency held")


def report(plan: dict) -> dict:
    rows = {}
    for job in ordered_jobs(plan):
        result = read_json(run_dir(plan, job) / "result.json")
        rows[job["id"]] = {**job, **episode_summary(
            result, run_dir(plan, job), plan["arms"][job["arm"]]["context"])}
    pairs = []
    for seed in plan.get("seeds", [plan["seed"]]):
      for task in plan["tasks"]:
        suffix = f"/seed_{seed}" if "seeds" in plan else ""
        records = {arm: rows[f"{arm}/{task}{suffix}"] for arm in ARM_NAMES}
        pairs.append({"task": task, "seed": seed, "arms": {arm: {key: value for key, value in record.items()
                                                    if key in ("group", "status", "resolved", "elapsed_seconds",
                                                               "peak_prompt_tokens", "completion_tokens",
                                                               "summary_count", "summary_seconds",
                                                               "summary_input_tokens", "summary_output_tokens",
                                                               "checked_context_requests",
                                                               "max_reserved_context_tokens",
                                                               "context_errors", "context_violation")}
                                             for arm, record in records.items()}})
    totals = {arm: {"complete": sum(row["status"] == "complete" for row in rows.values()
                                    if row["arm"] == arm),
                    "resolved": sum(row["resolved"] is True for row in rows.values()
                                    if row["arm"] == arm),
                    "context_violations_observed": [row["id"] for row in rows.values()
                                                    if row["arm"] == arm and row["context_violation"]]}
              for arm in ARM_NAMES}
    return {"experiment_id": plan["experiment_id"], "updated_at": now(),
            "episode_count": len(rows), "total_complete": sum(row["status"] == "complete"
                                                     for row in rows.values()),
            "totals": totals, "pairs": pairs,
            "interpretation": "Smoke results are engineering checks, not an accuracy claim. GPU types differ; elapsed times are descriptive, not an arm latency comparison."}


def assessed_extension_plan(smoke: dict) -> dict:
    """Require a recorded human research assessment tied to frozen smoke artifacts."""
    directory = experiment_dir(smoke)
    manifest = directory / "manifest.json"
    result_report = directory / "report.json"
    gate_path = directory / "extension_gate.json"
    gate = read_json(gate_path)
    if not manifest.exists() or not result_report.exists():
        raise RuntimeError("Smoke manifest and report must exist before extension")
    if (gate.get("decision") != "approve_48_task_extension" or
        gate.get("smoke_manifest_sha256") != digest(manifest) or
        gate.get("smoke_report_sha256") != digest(result_report) or
        not str(gate.get("assessment", "")).strip()):
        raise RuntimeError(f"Recorded assessment gate is missing or stale: {gate_path}")
    for label, experiment_id in (("v1", "resum-native32k-graded-quality-v1"),
                                 ("v2", "resum-native32k-graded-quality-v2-httpx")):
        native = RESULTS / experiment_id
        native_manifest = read_json(native / "manifest.json")
        native_report = read_json(native / "report.json")
        if (native_manifest.get("experiment_id") != experiment_id or
            native_report.get("experiment_id") != experiment_id or
            (label == "v2" and native_report.get("integrity_valid") is not True)):
            raise RuntimeError(f"Reviewed native-32k {label} result is missing or invalid: {native}")
        for artifact, suffix in (("manifest.json", "manifest"),
                                 ("report.json", "report"),
                                 ("independent_assessment.md", "assessment")):
            path = native / artifact
            if (not path.is_file() or not path.read_bytes().strip() or
                gate.get(f"native32k_{label}_{suffix}_sha256") != digest(path)):
                raise RuntimeError(f"Reviewed native-32k {label} artifact is missing or stale: {path}")
    if any(read_json(run_dir(smoke, job) / "result.json").get("status")
           not in {"complete", "timeout"} for job in ordered_jobs(smoke)):
        raise RuntimeError("All 24 smoke episodes must reach a scored terminal state")
    selected = json.loads((ROOT / "benchmarks/focused_tasks.json").read_text())["tasks"]
    tasks = [entry["instance_id"] for entry in selected]
    if len(tasks) != 48 or len(set(tasks)) != 48:
        raise RuntimeError("Frozen 48-task selection is invalid")
    return {**smoke, "experiment_id": "resum-48-v1", "tasks": tasks,
            "seeds": [42, 43], "assessment_gate_sha256": digest(gate_path)}


def run_training_hook(smoke: dict, command_path: Path) -> None:
    """Launch only an explicitly supplied command after a bound assessment gate."""
    directory = experiment_dir(smoke)
    gate_path = directory / "training_gate.json"
    gate = read_json(gate_path)
    hook = read_json(command_path)
    manifest = directory / "manifest.json"
    result_report = directory / "report.json"
    if (gate.get("decision") != "approve_training_smoke" or
        not manifest.exists() or not result_report.exists() or
        gate.get("smoke_manifest_sha256") != digest(manifest) or
        gate.get("smoke_report_sha256") != digest(result_report) or
        not str(gate.get("assessment", "")).strip()):
        raise RuntimeError(f"Training gate is missing or stale: {gate_path}")
    if not read_json(RESULTS / "resum-32k-compat-v1/report.json").get("valid"):
        raise RuntimeError("An actual 32768-token serving compatibility check must pass before training")
    argv = hook.get("argv")
    timeout = hook.get("timeout_seconds")
    env_extra = hook.get("env", {})
    unset_env = hook.get("unset_env", [])
    cwd = Path(hook.get("cwd", str(ROOT)))
    if (not isinstance(argv, list) or not argv or not all(isinstance(s, str) for s in argv)
        or not isinstance(timeout, int) or timeout < 1 or timeout > 86400
        or not isinstance(env_extra, dict)
        or not all(isinstance(k, str) and isinstance(v, str) for k, v in env_extra.items())
        or not isinstance(unset_env, list) or not all(isinstance(k, str) for k in unset_env)
        or not cwd.is_dir()):
        raise ValueError("Training hook requires bounded argv, cwd, env, and unset_env")
    training_dir = directory / "training_hook"
    training_dir.mkdir(parents=True, exist_ok=True)
    status_path = training_dir / "status.json"
    previous = read_json(status_path)
    if previous.get("status") == "complete":
        if previous.get("command_sha256") != digest(command_path):
            raise RuntimeError("A different training hook was already completed")
        return
    with (RESULTS / ".scheduler.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        preflight(smoke)
        atomic_json(status_path, {"status": "running", "started_at": now(),
                                  "gate_sha256": digest(gate_path),
                                  "command_sha256": digest(command_path), "argv": argv})
        env = os.environ.copy()
        for name in unset_env:
            env.pop(name, None)
        env.update(env_extra)
        with (training_dir / "output.log").open("a") as output:
            process = subprocess.Popen(argv, cwd=cwd, env=env, stdout=output, stderr=subprocess.STDOUT,
                                       start_new_session=True)
        register(process)
        try:
            try:
                exit_code = process.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                stop_process(process)
                exit_code = None
        finally:
            unregister(process)
        status = "complete" if exit_code == 0 else "timeout" if exit_code is None else "error"
        atomic_json(status_path, {"status": status, "finished_at": now(),
                                  "exit_code": exit_code, "gate_sha256": digest(gate_path),
                                  "command_sha256": digest(command_path), "argv": argv})
        if status != "complete":
            raise RuntimeError(f"Training hook ended with {status}; see {training_dir / 'output.log'}")


def run(plan: dict) -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    with (RESULTS / ".scheduler.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        ensure_manifest(plan, write=True)
        pending = [job for job in ordered_jobs(plan)
                   if read_json(run_dir(plan, job) / "result.json").get("status")
                   not in {"complete", "timeout"}]
        if not pending:
            report_path = experiment_dir(plan) / "report.json"
            if not report_path.exists():
                atomic_json(report_path, report(plan))
            print(json.dumps({"stage": "queue_drained", "jobs": len(ordered_jobs(plan))}), flush=True)
            return
        preflight(plan)
        servers = {}
        try:
            for group in GROUP_NAMES:
                servers[group] = start_server(plan, group)
                print(json.dumps({"stage": "server_ready", "group": group,
                                  "port": plan["groups"][group]["port"]}), flush=True)
            with ThreadPoolExecutor(max_workers=2) as pool:
                futures = [pool.submit(run_group, plan, group, servers[group][1])
                           for group in GROUP_NAMES]
                try:
                    for future in as_completed(futures):
                        future.result()
                except Exception:
                    stop_children(request_stop=True)
                    for future in futures:
                        future.cancel()
                    raise
        finally:
            stop_children()
            try:
                cleanup_containers(experiment_dir(plan))
            except Exception as exc:
                print(json.dumps({"stage": "container_cleanup_failed", "error": repr(exc)}), flush=True)
            wait_gpu_release([index for group in plan["groups"].values()
                              for index in group["gpus"]])
        summary = report(plan)
        atomic_json(experiment_dir(plan) / "report.json", summary)
        print(json.dumps({"stage": "smoke_finished", "total_complete": summary["total_complete"],
                          "report": str(experiment_dir(plan) / "report.json")}), flush=True)


def compatibility_check(smoke: dict) -> None:
    """Exercise both short-context modes against an actual 32768-token server."""
    smoke_manifest = experiment_dir(smoke) / "manifest.json"
    if not smoke_manifest.exists() or any(
        read_json(run_dir(smoke, job) / "result.json").get("status") not in {"complete", "timeout"}
        for job in ordered_jobs(smoke)
    ):
        raise RuntimeError("The 24 smoke episodes must finish before the 32k server check")
    plan = {**smoke, "experiment_id": "resum-32k-compat-v1", "server_context": 32768,
            "groups": {"5090": smoke["groups"]["5090"]}}
    jobs = [{"id": f"{arm}/{task}", "arm": arm, "task": task,
             "group": "5090", "seed": plan["seed"]}
            for task in ("rich_3043", "rich_3676")
            for arm in ("recent32k", "summary32k")]
    directory = experiment_dir(plan)
    manifest = {"experiment_id": plan["experiment_id"], "created_at": now(),
                "plan": plan, "jobs": jobs, "smoke_manifest_sha256": digest(smoke_manifest),
                "code_sha256": {name: digest(ROOT / name) for name in CODE_FILES}}
    manifest_path = directory / "manifest.json"
    existing = read_json(manifest_path)
    if existing:
        if any(existing.get(key) != manifest.get(key) for key in
               ("plan", "jobs", "smoke_manifest_sha256", "code_sha256")):
            raise RuntimeError("32k compatibility configuration changed; use a new experiment ID")
    else:
        atomic_json(manifest_path, manifest)
    pending = [job for job in jobs if read_json(run_dir(plan, job) / "result.json").get("status") != "complete"]
    report_path = directory / "report.json"
    if not pending and read_json(report_path).get("valid"):
        print(json.dumps({"stage": "compatibility_already_complete", "report": str(report_path)}), flush=True)
        return
    if pending:
        with (RESULTS / ".scheduler.lock").open("a+") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            preflight(plan)
            try:
                _, server_config = start_server(plan, "5090")
                for job in jobs:
                    if STOP.is_set():
                        break
                    episode(plan, job, server_config)
            finally:
                stop_children()
                cleanup_containers(directory)
                wait_gpu_release(plan["groups"]["5090"]["gpus"])
    rows = []
    for job in jobs:
        result = read_json(run_dir(plan, job) / "result.json")
        rows.append({**job, **episode_summary(result, run_dir(plan, job), 32768)})
    valid = all(row["status"] == "complete" and not row["context_errors"] and
                not row["context_violation"] and row["checked_context_requests"] > 0
                for row in rows)
    compatibility_report = {"experiment_id": plan["experiment_id"], "checked_at": now(),
                            "actual_server_context": 32768, "valid": valid, "episodes": rows,
                            "note": "Serving compatibility only; these extra runs do not enter the paired smoke comparison."}
    atomic_json(report_path, compatibility_report)
    print(json.dumps({"stage": "compatibility_finished", "valid": valid,
                      "report": str(directory / "report.json")}), flush=True)
    if not valid:
        raise RuntimeError("32k serving compatibility check needs attention")


def mechanical_smoke_check(smoke: dict) -> dict:
    rows = []
    for job in ordered_jobs(smoke):
        result = read_json(run_dir(smoke, job) / "result.json")
        rows.append({**job, **episode_summary(
            result, run_dir(smoke, job), smoke["arms"][job["arm"]]["context"])})
    problems = [row["id"] for row in rows if row["status"] not in {"complete", "timeout"}
                or row["context_errors"] or row["context_violation"]
                or row["checked_context_requests"] < 1
                or not (row["model_calls"] or row["prompt_tokens"])]
    summary_compactions = [row["summary_count"] or 0 for row in rows
                           if row["arm"] == "summary32k"]
    gate = {"checked_at": now(), "valid": not problems, "problem_episodes": problems,
            "terminal_episodes": sum(row["status"] in {"complete", "timeout"} for row in rows),
            "max_compactions_in_one_episode": max(summary_compactions, default=0),
            "smoke_manifest_sha256": digest(experiment_dir(smoke) / "manifest.json"),
            "smoke_report_sha256": digest(experiment_dir(smoke) / "report.json")}
    path = experiment_dir(smoke) / "mechanical_gate.json"
    existing = read_json(path)
    if all(existing.get(key) == gate.get(key) for key in
           ("valid", "problem_episodes", "terminal_episodes",
            "max_compactions_in_one_episode", "smoke_manifest_sha256", "smoke_report_sha256")):
        return existing
    atomic_json(path, gate)
    return gate


def infrastructure_probe(smoke: dict, config_path: Path, *, rerun: bool = False) -> None:
    config_path = config_path.resolve()
    config = read_json(config_path)
    if not config_path.is_file() or not config.get("purpose", "").startswith("Infrastructure-only"):
        raise RuntimeError(f"Explicit infrastructure probe config is missing: {config_path}")
    if config.get("required_free_gpus") != list(range(6)):
        raise ValueError("Probe must reserve exactly GPUs 0–5")
    argv = config.get("argv")
    timeout = config.get("timeout_seconds")
    env_extra = config.get("env")
    unset_env = config.get("unset_env")
    cwd = Path(config.get("cwd", ""))
    if (not isinstance(argv, list) or not argv or not all(isinstance(s, str) for s in argv)
        or not isinstance(timeout, int) or timeout < 1 or timeout > 14400
        or not isinstance(env_extra, dict)
        or not all(isinstance(k, str) and isinstance(v, str) for k, v in env_extra.items())
        or not isinstance(unset_env, list) or not all(isinstance(k, str) for k in unset_env)
        or not cwd.is_dir()):
        raise ValueError("Invalid bounded infrastructure probe command")
    gate = mechanical_smoke_check(smoke)
    if not gate["valid"] or not read_json(RESULTS / "resum-32k-compat-v1/report.json").get("valid"):
        raise RuntimeError("Smoke and actual 32k serving checks must pass before the probe")
    directory = RESULTS / "training_probe"
    directory.mkdir(parents=True, exist_ok=True)
    status_path = directory / "status.json"
    code_hash = digest(ROOT / "benchmarks/resum_training.py")
    config_hash = digest(config_path)
    previous = read_json(status_path)
    if previous.get("status") == "complete":
        same = (previous.get("training_code_sha256") == code_hash and
                previous.get("probe_config_sha256") == config_hash)
        adapter = directory / "adapter"
        complete_artifacts = ((adapter / "adapter_model.safetensors").is_file() and
                              (adapter / "adapter_config.json").is_file())
        if same and complete_artifacts and not rerun:
            print(json.dumps({"stage": "infrastructure_probe", "status": "reused"}), flush=True)
            return
        if not rerun:
            raise RuntimeError("Completed probe changed or lost artifacts; rerun explicitly")
    elif previous and not rerun:
        raise RuntimeError("Previous infrastructure probe did not complete; rerun explicitly")
    with (RESULTS / ".scheduler.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if services := active_legacy_services():
            raise RuntimeError(f"Old GPU services are active: {services}")
        if busy := gpu_processes(config["required_free_gpus"]):
            raise RuntimeError(f"Foreign GPU compute processes block the probe: {busy}")
        previous_artifacts = [directory / name for name in ("status.json", "output.log", "adapter")
                              if (directory / name).exists()]
        if previous_artifacts:
            archive = directory / "prior_attempts" / now().replace(":", "-")
            archive.mkdir(parents=True)
            for path in previous_artifacts:
                shutil.move(str(path), str(archive / path.name))
        env = os.environ.copy()
        for name in unset_env:
            env.pop(name, None)
        env.update(env_extra)
        snapshot = {"stage": "infrastructure_probe", "purpose": config["purpose"],
                    "status": "running", "started_at": now(), "argv": argv,
                    "cwd": str(cwd), "env_overrides": env_extra, "unset_env": unset_env,
                    "probe_config_sha256": config_hash, "training_code_sha256": code_hash,
                    "mechanical_gate_sha256": digest(experiment_dir(smoke) / "mechanical_gate.json"),
                    "compatibility_report_sha256": digest(RESULTS / "resum-32k-compat-v1/report.json")}
        atomic_json(status_path, snapshot)
        with (directory / "output.log").open("a") as output:
            process = subprocess.Popen(argv, cwd=cwd, env=env, stdout=output,
                                       stderr=subprocess.STDOUT, start_new_session=True)
        register(process)
        try:
            try:
                exit_code = process.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                stop_process(process)
                exit_code = None
        finally:
            unregister(process)
        status = "complete" if exit_code == 0 else "timeout" if exit_code is None else "error"
        atomic_json(status_path, {**snapshot, "status": status, "finished_at": now(),
                                  "exit_code": exit_code})
        print(json.dumps({"stage": "infrastructure_probe", "status": status,
                          "output": str(directory / "output.log")}), flush=True)
        if status != "complete":
            raise RuntimeError("Infrastructure probe failed; inspect its isolated output log")


def campaign(smoke: dict, probe_command_json: Path) -> None:
    run(smoke)
    gate = mechanical_smoke_check(smoke)
    if not gate["valid"]:
        raise RuntimeError(f"Smoke mechanical check failed: {gate['problem_episodes']}")
    compatibility_check(smoke)
    infrastructure_probe(smoke, probe_command_json)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("dry-run", "status", "run", "report",
                                           "dry-run-extension", "run-extension",
                                           "compat-check", "training-hook", "campaign", "probe"))
    parser.add_argument("--command-json", type=Path,
                        help="Explicit argv and timeout for a gated training hook")
    parser.add_argument("--probe-command-json", type=Path,
                        default=ROOT / "benchmarks/resum_training_probe.json")
    parser.add_argument("--rerun-probe", action="store_true",
                        help="Archive and rerun an earlier infrastructure probe")
    args = parser.parse_args()
    plan = load_plan()
    if args.action in {"dry-run-extension", "run-extension"}:
        plan = assessed_extension_plan(plan)
    if args.action == "dry-run":
        print(json.dumps(desired_manifest(plan), indent=2))
    elif args.action == "dry-run-extension":
        print(json.dumps(desired_manifest(plan), indent=2))
    elif args.action == "status":
        state = read_json(progress_path(plan))
        print(json.dumps({"experiment_id": plan["experiment_id"],
                          "manifest_exists": (experiment_dir(plan) / "manifest.json").exists(),
                          "progress": state,
                          "summary": report(plan)["totals"]}, indent=2))
    elif args.action == "report":
        print(json.dumps(report(plan), indent=2))
    elif args.action == "training-hook":
        if args.command_json is None:
            parser.error("training-hook requires --command-json")
        signal.signal(signal.SIGTERM, handle_signal)
        signal.signal(signal.SIGINT, handle_signal)
        run_training_hook(plan, args.command_json)
    elif args.action == "compat-check":
        signal.signal(signal.SIGTERM, handle_signal)
        signal.signal(signal.SIGINT, handle_signal)
        compatibility_check(plan)
    elif args.action == "campaign":
        signal.signal(signal.SIGTERM, handle_signal)
        signal.signal(signal.SIGINT, handle_signal)
        campaign(plan, args.probe_command_json)
    elif args.action == "probe":
        signal.signal(signal.SIGTERM, handle_signal)
        signal.signal(signal.SIGINT, handle_signal)
        infrastructure_probe(plan, args.probe_command_json, rerun=args.rerun_probe)
    else:
        signal.signal(signal.SIGTERM, handle_signal)
        signal.signal(signal.SIGINT, handle_signal)
        run(plan)


if __name__ == "__main__":
    main()
