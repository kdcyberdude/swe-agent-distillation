"""Resume the fixed-task harness screen, then compare models on its winning harness."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
import json
import os
import signal
import subprocess
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

from continue_runs import (AGENT_PYTHON, PROXY_PYTHON, RESULTS, ROOT, SERVER_PYTHON,
                           downloaded, start, wait_gpu_free, wait_ready)
from run_batch import cleanup_containers, run_one


QAT = "gemma-4-31b-it-qat-w4a16-ct"
GEMMA_BF16 = "gemma-4-31b-it"
X16_GPUS = "0,1,2,3,4,5"
QWEN_PP_LAYER_PARTITION = "15,15,9,9,8,8"
GEMMA_PP_LAYER_PARTITION = "12,12,9,9,9,9"
HARNESSES = ("mini-swe-agent", "live-swe-agent", "codex", "claude-code", "pi")
MANIFEST = ROOT / "benchmarks/focused_tasks.json"
CAMPAIGN = ROOT / "benchmarks/focused_campaign_48.json"
WINNER = RESULTS / "focused_winner_48.json"
TASK_COUNT = 48
TIMEOUT_SECONDS = 240 * 60
GROUP_MODELS = {
    "5090": [
        (QAT, 8000, 4000, 262144, 8, None, "0,1,5", 3, 0.90),
        (GEMMA_BF16, 8002, 4002, 262144, 4, None, "0,1,5", 3, 0.94),
        ("agentic-27b", 8004, 4004, 262144, 4, 8006, "0,1,5", 3, 0.94),
        ("qwen3.8-27b", 8000, 4000, 262144, 8, 8006, X16_GPUS, 6, 0.90),
    ],
    "4090": [
        ("orcasaq-2-27b", 8007, 4007, 262144, 8, 8008, "2,3,4,6", 4, 0.94),
        ("muse-glimmer-30b", 8003, 4003, 131072, 4, None, "2,3,4,6", 4, 0.94),
    ],
}
MODEL_ORDER = tuple(config[0] for group in ("5090", "4090") for config in GROUP_MODELS[group]
                    if config[0] != QAT)
MODEL_CONFIGS = {config[0]: config for group in GROUP_MODELS for config in GROUP_MODELS[group]}
GROUP_PRIORITY = {
    "5090": ("qwen3.8-27b", "agentic-27b", "muse-glimmer-30b", "orcasaq-2-27b"),
    "4090": ("qwen3.8-27b", "orcasaq-2-27b", "muse-glimmer-30b", "agentic-27b"),
}
SHARED_MODELS = {QAT} | (set(GROUP_PRIORITY["5090"]) & set(GROUP_PRIORITY["4090"]))
TERMINAL = {"complete", "timeout"}


def config_for(group: str, model: str) -> tuple:
    base = MODEL_CONFIGS[model]
    if group == "5090" and model == GEMMA_BF16:
        return (model, base[1], base[2], base[3], 8, None, X16_GPUS, 6, 0.90)
    if group == "5090" and model == "qwen3.8-27b":
        return (model, base[1], base[2], base[3], 8, base[5], X16_GPUS, 6, 0.90)
    gpu_ids = "0,1,5" if group == "5090" else "2,3,4,6"
    port, proxy_port, adapter_port = (8000, 4000, 8006) if group == "5090" else (8001, 4001, 8005)
    return (model, port, proxy_port, base[3], 8,
            adapter_port if base[5] else None, gpu_ids, 3 if group == "5090" else 4,
            0.97 if model == "muse-glimmer-30b" and group == "4090"
            else 0.90 if model == QAT else 0.94)


def note(group: str, stage: str, **extra: object) -> None:
    record = {"updated_at": datetime.now(timezone.utc).isoformat(), "stage": stage, **extra}
    path = RESULTS / f"focused_controller_{group}.json"
    path.write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record), flush=True)


def read_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return {}


def tasks() -> list[str]:
    manifest = read_json(MANIFEST)
    ids = [task["instance_id"] for task in manifest.get("tasks", [])]
    if len(ids) != TASK_COUNT or len(set(ids)) != TASK_COUNT:
        raise RuntimeError(f"Expected {TASK_COUNT} unique frozen tasks in {MANIFEST}")
    return ids


def result(model: str, harness: str, instance: str) -> dict:
    return read_json(RESULTS / model / harness / instance / "result.json")


def pending(model: str, harnesses: tuple[str, ...], instances: list[str]) -> list[tuple[str, str]]:
    return [(harness, instance) for instance in instances for harness in harnesses
            if result(model, harness, instance).get("status") not in TERMINAL]


def batch_assignments(model: str, harnesses: tuple[str, ...], instances: list[str],
                      workers: int) -> dict[str, list[tuple[str, str]]]:
    manifest_digest = hashlib.sha256(MANIFEST.read_bytes()).hexdigest()
    assignment_id = hashlib.sha256(
        f"{model}|{','.join(harnesses)}|{manifest_digest}".encode()
    ).hexdigest()[:16]
    directory = RESULTS / "focused_batches" / model
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{assignment_id}.json"
    lock_path = directory / f"{assignment_id}.lock"
    with lock_path.open("a+") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        payload = read_json(path)
        if payload and (payload.get("manifest_sha256") != manifest_digest
                        or payload.get("harnesses") != list(harnesses)):
            raise RuntimeError(f"Stale batch assignment for {model}: {path}")
        jobs_by_group = payload.get("jobs_by_group", {"5090": [], "4090": []})
        jobs_by_group = {
            group: [tuple(job) for job in jobs_by_group.get(group, [])]
            for group in ("5090", "4090")
        }
        unfinished = pending(model, harnesses, instances)
        active = []
        for harness, instance in unfinished:
            lock_path = RESULTS / "focused_locks" / model / harness / f"{instance}.lock"
            lock_path.parent.mkdir(parents=True, exist_ok=True)
            with lock_path.open("a+") as task_lock:
                try:
                    fcntl.flock(task_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    active.append((harness, instance))
                else:
                    fcntl.flock(task_lock, fcntl.LOCK_UN)

        if not active:
            jobs_by_group = {"5090": [], "4090": []}
            for job in unfinished:
                group = min(("5090", "4090"), key=lambda item: len(jobs_by_group[item]))
                jobs_by_group[group].append(job)
        else:
            assigned = set(jobs_by_group["5090"]) | set(jobs_by_group["4090"])
            pending_counts = {
                group: sum(job in unfinished for job in jobs_by_group[group])
                for group in ("5090", "4090")
            }
            for job in unfinished:
                if job not in assigned:
                    group = min(("5090", "4090"), key=lambda item: pending_counts[item])
                    jobs_by_group[group].append(job)
                    pending_counts[group] += 1
        if unfinished or not payload:
            payload = {
                "model": model,
                "manifest_sha256": manifest_digest,
                "harnesses": list(harnesses),
                "batch_capacity_per_group": workers,
                "created_at": payload.get("created_at", datetime.now(timezone.utc).isoformat()),
                "jobs_by_group": {
                    group: [list(job) for job in jobs_by_group[group]]
                    for group in ("5090", "4090")
                },
            }
            temporary = path.with_suffix(".json.tmp")
            temporary.write_text(json.dumps(payload, indent=2) + "\n")
            temporary.replace(path)
        return jobs_by_group


def jobs_for_group(group: str, model: str, harnesses: tuple[str, ...],
                   instances: list[str], workers: int) -> list[tuple[str, str]]:
    if model == "qwen3.8-27b":
        assignments = batch_assignments(model, harnesses, instances, workers)
        return assignments["5090"] + assignments["4090"] if group == "5090" else []
    if model in SHARED_MODELS:
        return batch_assignments(model, harnesses, instances, workers)[group]
    return [(harness, instance) for instance in instances for harness in harnesses]


def pending_for_group(group: str, model: str, harnesses: tuple[str, ...],
                      instances: list[str], workers: int) -> list[tuple[str, str]]:
    return [job for job in jobs_for_group(group, model, harnesses, instances, workers)
            if result(model, *job).get("status") not in TERMINAL]


def winner() -> str | None:
    record = read_json(WINNER)
    if not record:
        return None
    digest = hashlib.sha256(MANIFEST.read_bytes()).hexdigest()
    if record.get("manifest_sha256") != digest or record.get("harness") not in HARNESSES:
        raise RuntimeError("Frozen task selection changed after the harness winner was chosen")
    return record["harness"]


def pick_winner(instances: list[str]) -> str:
    current = winner()
    if current:
        return current
    if pending(QAT, HARNESSES, instances):
        raise RuntimeError("Cannot select a harness before all Gemma QAT episodes finish")
    scores = []
    for harness in HARNESSES:
        records = [result(QAT, harness, instance) for instance in instances]
        successes = sum(record.get("status") == "complete"
                        and (record.get("verification") or {}).get("resolved") is True
                        and (record.get("elapsed_seconds") or TIMEOUT_SECONDS + 1) <= TIMEOUT_SECONDS
                        for record in records)
        elapsed = sum(min(record.get("elapsed_seconds") or TIMEOUT_SECONDS, TIMEOUT_SECONDS)
                      for record in records)
        scores.append({"harness": harness, "resolved": successes, "tasks": len(instances),
                       "total_elapsed_seconds": round(elapsed)})
    selected = min(scores, key=lambda score: (-score["resolved"],
                                               HARNESSES.index(score["harness"])))
    payload = {"selected_at": datetime.now(timezone.utc).isoformat(),
               "manifest_sha256": hashlib.sha256(MANIFEST.read_bytes()).hexdigest(),
               "rule": f"Most verified resolutions on all {len(instances)} selected tasks within {TIMEOUT_SECONDS // 60} minutes; tie by fixed harness order. Wall time is reported but not used across different GPU types.",
               "harness": selected["harness"], "scores": scores}
    temporary = WINNER.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n")
    temporary.replace(WINNER)
    return selected["harness"]


def wait_prerequisites(group: str) -> None:
    while True:
        gpu = subprocess.run(["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"],
                             capture_output=True, text=True)
        docker = subprocess.run(["docker", "info"], capture_output=True)
        if gpu.returncode == 0 and len(gpu.stdout.splitlines()) == 7 and docker.returncode == 0:
            return
        note(group, "waiting_for_prerequisites", gpu_count=len(gpu.stdout.splitlines()),
             docker_ready=docker.returncode == 0)
        time.sleep(30)


def wait_download(group: str, model: str) -> None:
    if model == QAT:
        if not (ROOT / "models" / model / "model.safetensors").is_file():
            raise RuntimeError(f"Kaggle QAT checkpoint missing: {model}")
        return
    while not downloaded(model):
        note(group, "waiting_for_download", model=model)
        time.sleep(60)


def run_queue(group: str, config: tuple, harnesses: tuple[str, ...],
              instances: list[str], *, wait_for_all: bool,
              server_config: Path,
              jobs_override: list[tuple[str, str]] | None = None) -> None:
    model, port, proxy_port, context, workers, adapter_port, *_ = config
    jobs = (jobs_override if jobs_override is not None
            else jobs_for_group(group, model, harnesses, instances, workers))
    locks = RESULTS / "focused_locks" / model
    locks.mkdir(parents=True, exist_ok=True)
    output_path = RESULTS / model / f"focused_pull_{group}.jsonl"
    output_lock = threading.Lock()
    failures: dict[tuple[str, str], int] = {}

    def pending_jobs() -> list[tuple[str, str]]:
        return [job for job in jobs if result(model, *job).get("status") not in TERMINAL]

    note(group, "pulling_tasks", model=model, jobs=len(pending_jobs()),
         assigned_jobs=len(jobs), workers=workers, gpus=config[6],
         timeout_seconds=TIMEOUT_SECONDS)

    def worker(number: int) -> None:
        ordered = jobs[number::workers] + [job for index, job in enumerate(jobs)
                                            if index % workers != number]
        while True:
            if not pending_jobs():
                return
            claimed = False
            for harness, instance in ordered:
                job = (harness, instance)
                if failures.get(job, 0) >= 3 or result(model, harness, instance).get("status") in TERMINAL:
                    continue
                lock_path = locks / harness / f"{instance}.lock"
                lock_path.parent.mkdir(parents=True, exist_ok=True)
                with lock_path.open("a+") as handle:
                    try:
                        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError:
                        continue
                    if result(model, harness, instance).get("status") in TERMINAL:
                        continue
                    claimed = True
                    run_dir = RESULTS / model / harness / instance
                    cleanup_containers(run_dir)
                    record = run_one(model, harness, instance,
                                     f"http://127.0.0.1:{adapter_port or port}/v1",
                                     f"http://127.0.0.1:{proxy_port}", context, TIMEOUT_SECONDS,
                                     server_config)
                    with output_lock:
                        with output_path.open("a") as output:
                            output.write(json.dumps(record) + "\n")
                    if record["status"] not in TERMINAL:
                        failures[job] = failures.get(job, 0) + 1
                    break
            if claimed:
                continue
            if not wait_for_all:
                return
            if all(result(model, harness, instance).get("status") in TERMINAL
                   or failures.get((harness, instance), 0) >= 3 for harness, instance in jobs):
                return
            time.sleep(5)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(worker, number) for number in range(workers)]
        for future in futures:
            future.result()
    remaining = pending_jobs()
    if remaining and wait_for_all:
        raise RuntimeError(f"{model}: {len(remaining)} episodes remain after retries")
    note(group, "queue_drained" if remaining else "model_complete", model=model,
         remaining=len(remaining))


def serve_and_run(group: str, config: tuple, harnesses: tuple[str, ...],
                  instances: list[str], *, wait_for_all: bool = False,
                  jobs_override: list[tuple[str, str]] | None = None) -> None:
    model, port, proxy_port, context, workers, adapter_port, gpus, parallel, memory = config
    def has_pending_work() -> bool:
        if jobs_override is None:
            return bool(pending_for_group(group, model, harnesses, instances, workers))
        return any(result(model, *job).get("status") not in TERMINAL for job in jobs_override)

    if not has_pending_work():
        note(group, "model_complete", model=model, cached=True)
        return
    wait_download(group, model)
    if not has_pending_work():
        note(group, "model_complete", model=model, cached=True)
        return
    directory = RESULTS / model
    directory.mkdir(parents=True, exist_ok=True)
    services: list[subprocess.Popen] = []
    try:
        note(group, "starting_model", model=model, gpus=gpus, context=context)
        server_args = [str(SERVER_PYTHON), str(ROOT / "benchmarks/serve_model.py"), model,
                       "--port", str(port), "--gpus", gpus, "--parallel", str(parallel),
                       "--max-model-len", str(context),
                       "--gpu-memory-utilization", str(memory)]
        if model in ("qwen3.8-27b", GEMMA_BF16, "muse-glimmer-30b"):
            server_args.append("--language-model-only")
        if model == "qwen3.8-27b":
            server_args += ["--disable-mtp", "--pp-layer-partition", QWEN_PP_LAYER_PARTITION]
        if model == GEMMA_BF16:
            server_args += ["--pp-layer-partition", GEMMA_PP_LAYER_PARTITION]
        launched_at = datetime.now(timezone.utc)
        server = start(server_args, directory / f"server_{group}.log")
        services.append(server)
        wait_ready(server, port, model)
        gpu_label = gpus.replace(",", "_")
        applied_config = read_json(directory / f"server_config_gpus_{gpu_label}.json")
        argv = applied_config.get("argv", [])
        if (applied_config.get("gpus") != gpus
                or datetime.fromisoformat(applied_config["started_at"]) < launched_at
                or not all(flag in argv and argv[argv.index(flag) + 1] == value
                           for flag, value in (("--port", str(port)),
                                               ("--max-model-len", str(context)),
                                               ("--pipeline-parallel-size", str(parallel))))):
            raise RuntimeError(f"Server configuration does not match {model} on GPUs {gpus}")
        snapshot = directory / (f"focused_server_config_{group}_"
                                f"{launched_at.strftime('%Y%m%dT%H%M%S%fZ')}.json")
        snapshot.write_text(json.dumps(applied_config, indent=2) + "\n")
        upstream = port
        if adapter_port:
            adapter = start([str(AGENT_PYTHON), str(ROOT / "benchmarks/telemetry_proxy.py"),
                             "--upstream", f"http://127.0.0.1:{port}/v1", "--port", str(adapter_port),
                             "--output", str(directory / f"alias_requests_{group}.jsonl"),
                             "--map-high-to-xhigh", "--normalize-system-messages"],
                            directory / f"alias_{group}.log")
            services.append(adapter)
            wait_ready(adapter, adapter_port, f"{model} adapter")
            upstream = adapter_port
        proxy = start([str(PROXY_PYTHON), str(ROOT / "benchmarks/serve_proxy.py"), model,
                       "--vllm-url", f"http://127.0.0.1:{upstream}/v1", "--port", str(proxy_port)],
                      directory / f"proxy_{group}.log")
        services.append(proxy)
        wait_ready(proxy, proxy_port, f"{model} Anthropic proxy")
        run_queue(group, config, harnesses, instances, wait_for_all=wait_for_all,
                  server_config=snapshot,
                  jobs_override=jobs_override)
    finally:
        for process in reversed(services):
            if process.poll() is None:
                try:
                    os.killpg(process.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
        for process in services:
            try:
                process.wait(timeout=120)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
        wait_gpu_free(group)


def run(group: str) -> None:
    state = read_json(CAMPAIGN)
    if (not isinstance(state, dict)
            or state.get("status") not in {"active", "complete"}
            or state.get("manifest_sha256") != hashlib.sha256(MANIFEST.read_bytes()).hexdigest()
            or (state.get("status") == "complete" and state.get("harness") not in HARNESSES)):
        raise RuntimeError(f"Missing or invalid durable campaign state in {CAMPAIGN}; "
                           "refusing to start the legacy comparison")
    if state["status"] == "complete":
        print(f"Focused campaign already complete ({state['harness']}); nothing to run.",
              flush=True)
        return
    instances = tasks()
    wait_prerequisites(group)
    selected = winner()
    if not selected:
        serve_and_run(group, config_for(group, QAT), HARNESSES, instances, wait_for_all=True)
        if group == "5090":
            while pending(QAT, HARNESSES, instances):
                note(group, "waiting_for_shared_harness_screen",
                     remaining=len(pending(QAT, HARNESSES, instances)))
                time.sleep(5)
            selected = pick_winner(instances)
        else:
            selected = winner()
            while not selected:
                note(group, "waiting_for_harness_selection")
                time.sleep(5)
                selected = winner()
        note(group, "harness_selected", harness=selected)
    while True:
        if group == "4090" and pending("qwen3.8-27b", (selected,), instances):
            note(group, "waiting_for_shared_qwen", model="qwen3.8-27b")
            time.sleep(30)
            continue
        available = [model for model in GROUP_PRIORITY[group]
                     if pending_for_group(group, model, (selected,), instances,
                                          config_for(group, model)[4])]
        if not available:
            break
        other = "4090" if group == "5090" else "5090"
        other_state = read_json(RESULTS / f"focused_controller_{other}.json")
        other_model = other_state.get("model") if other_state.get("stage") in {
            "starting_model", "pulling_tasks", "queue_drained"} else None
        model = next((name for name in available if name != other_model), available[0])
        serve_and_run(group, config_for(group, model), (selected,), instances,
                      wait_for_all=len(available) == 1)
    note(group, "quantized_models_complete", harness=selected)
    if group == "5090":
        other = RESULTS / "focused_controller_4090.json"
        while read_json(other).get("stage") not in {"quantized_models_complete", "finished"}:
            note(group, "waiting_for_quantized_models", models=GROUP_PRIORITY["4090"])
            time.sleep(30)
        serve_and_run(group, config_for(group, GEMMA_BF16), (selected,), instances,
                      wait_for_all=True)
        timeout_retries = [
            (harness, instance)
            for harness in HARNESSES
            for instance in instances
            if (record := result(QAT, harness, instance)).get("status") == "unfinished"
            and record.get("reopen_scope") == "focused_stage1_timeout_retry"
        ]
        if timeout_retries:
            note(group, "retrying_stage1_timeouts", model=QAT, jobs=len(timeout_retries))
            serve_and_run(group, config_for(group, QAT), HARNESSES, instances,
                          wait_for_all=True, jobs_override=timeout_retries)
    if group == "5090":
        state.update(status="complete", harness=selected,
                     finished_at=datetime.now(timezone.utc).isoformat())
        temporary = CAMPAIGN.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(state, indent=2) + "\n")
        temporary.replace(CAMPAIGN)
    note(group, "finished", harness=selected)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--group", choices=GROUP_MODELS, required=True)
    args = parser.parse_args()
    try:
        run(args.group)
    except Exception as exc:
        note(args.group, "needs_attention", error=repr(exc))
        raise


if __name__ == "__main__":
    main()
