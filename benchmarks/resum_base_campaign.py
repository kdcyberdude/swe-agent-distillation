"""Bounded BF16 base-policy collection after the native-32k diagnostic.

The controller starts only with --run. It serves on GPUs 0,1,5, validates one
seed-42 rollout, then collects the remaining frozen base batch. It never trains.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import hashlib
from functools import lru_cache
import json
import re
import signal
import socket
import subprocess
import threading
import time
from pathlib import Path
from urllib.request import urlopen

import resum_collect as collect
from resum_training import base_checkpoint_sha256
import resum_experiments as resources
from resum_progress import atomic_json, now, read_json


ROOT = Path(__file__).resolve().parents[1]
BASE = collect.RESULTS / "base"
SERVER_CONFIG = BASE / "server_config.json"
STATUS = BASE / "controller_status.json"
MANIFEST = BASE / "controller_manifest.json"
GPU_IDS = [0, 1, 5]
PORT = 8020
URL = f"http://127.0.0.1:{PORT}/v1"
MAX_ATTEMPTS = 2
CODE_FILES = (*collect.CODE_FILES, "benchmarks/serve_model.py",
              "benchmarks/resum_experiments.py", "benchmarks/resum_base_campaign.py")
STATUS_LOCK = threading.Lock()
GRADED_QUALITY_ID = "resum-native32k-graded-quality-v1"
COMPACTION_V2_ID = "resum-native32k-graded-quality-v2-httpx"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_record() -> dict:
    model = ROOT / "models/gemma-4-31b-it"
    shards = sorted(model.glob("model-*.safetensors"))
    if len(shards) != 2:
        raise RuntimeError("Expected two local BF16 Gemma safetensors shards")
    fingerprints = tuple((path.name, path.stat().st_size, path.stat().st_mtime_ns)
                         for path in shards)
    return {"code_sha256": {name: sha(ROOT / name) for name in CODE_FILES},
            "model_checkpoint_sha256": cached_base_checkpoint_sha256(model, fingerprints),
            "split_sha256": sha(collect.SPLITS),
            "model_config_sha256": sha(model / "config.json"),
            "model_index_sha256": sha(model / "model.safetensors.index.json"),
            "model_shards": [{"name": name, "bytes": size, "mtime_ns": mtime}
                             for name, size, mtime in fingerprints]}


@lru_cache(maxsize=2)
def cached_base_checkpoint_sha256(model: Path, fingerprints: tuple) -> str:
    return base_checkpoint_sha256(model)


def update_status(stage: str, **fields: object) -> None:
    with STATUS_LOCK:
        state = read_json(STATUS)
        state.update(fields)
        state["stage"] = stage
        state["updated_at"] = now()
        state.setdefault("events", []).append({"at": now(), "stage": stage})
        atomic_json(STATUS, state)


def graded_quality_gate() -> None:
    v1 = resources.RESULTS / GRADED_QUALITY_ID
    v2 = resources.RESULTS / COMPACTION_V2_ID
    paths = {"v1_manifest_sha256": v1 / "manifest.json",
             "v1_report_sha256": v1 / "report.json",
             "v2_manifest_sha256": v2 / "manifest.json",
             "v2_report_sha256": v2 / "report.json"}
    gate_path = v2 / "bf16_base_rollout_gate.json"
    v1_manifest, v1_report = read_json(paths["v1_manifest_sha256"]), read_json(paths["v1_report_sha256"])
    v2_manifest, v2_report = read_json(paths["v2_manifest_sha256"]), read_json(paths["v2_report_sha256"])
    gate = read_json(gate_path)
    v1_rows = {row.get("task"): row for row in v1_report.get("episodes") or []}
    v2_rows = v2_report.get("episodes") or []
    rich = v1_rows.get("rich_4070") or {}
    control = v1_rows.get("httpx_3672") or {}
    compacted = v2_rows[0] if len(v2_rows) == 1 else {}
    if (v1_manifest.get("experiment_id") != GRADED_QUALITY_ID or
        v1_report.get("experiment_id") != GRADED_QUALITY_ID or
        len(v1_report.get("episodes") or []) != 2 or
        set(v1_rows) != {"rich_4070", "httpx_3672"} or
        rich.get("status") != "complete" or rich.get("problems") or
        not rich.get("summary_fidelity_audit") or
        control.get("status") != "complete" or
        not isinstance(control.get("resolved"), bool) or
        control.get("summary_count") != 0 or
        v2_manifest.get("experiment_id") != COMPACTION_V2_ID or
        v2_report.get("experiment_id") != COMPACTION_V2_ID or
        v2_report.get("integrity_valid") is not True or
        v2_manifest.get("parent_sha256") != {
            "manifest.json": sha(paths["v1_manifest_sha256"]),
            "report.json": sha(paths["v1_report_sha256"])} or
        (v2_manifest.get("plan") or {}).get("server_context") != 32768 or
        (v2_manifest.get("plan") or {}).get("compaction_threshold") != 16000 or
        (v2_manifest.get("plan") or {}).get("max_steps") != 60 or
        (v2_manifest.get("plan") or {}).get("tasks") != ["httpx_3672"] or
        compacted.get("task") != "httpx_3672" or
        compacted.get("status") != "complete" or compacted.get("problems") or
        not isinstance(compacted.get("resolved"), bool) or
        not compacted.get("summary_fidelity_audit") or
        any((manifest.get("source_sha256") or {}).get(name) != sha(ROOT / name)
            for manifest in (v1_manifest, v2_manifest)
            for name in ("benchmarks/resum_context.py", "benchmarks/run_one.py")) or
        gate.get("decision") != "approve_bf16_base_rollouts" or
        any(gate.get(key) != sha(path) for key, path in paths.items()) or
        not str(gate.get("v1_graded_quality_review", "")).strip() or
        not str(gate.get("v1_rich_fidelity_review", "")).strip() or
        not str(gate.get("v2_httpx_fidelity_review", "")).strip()):
        raise RuntimeError(f"Reviewed v1 grade and v2 compaction/fidelity gate is missing or stale: {gate_path}")


def preflight() -> None:
    diagnostic = read_json(resources.RESULTS /
                           "resum-native32k-summary-diagnostic-v1/report.json")
    if diagnostic.get("valid") is not True:
        raise RuntimeError("Native-32k summary diagnostic has not passed")
    graded_quality_gate()
    probe = read_json(resources.RESULTS / "training_probe/status.json")
    if probe.get("status") not in {"complete", "error", "timeout"}:
        raise RuntimeError("Six-GPU infrastructure probe has not released its GPUs")
    for unit in ("gemma-swe-resum.service", "gemma-swe-resum-training-preflight-v2.service",
                 "gemma-swe-5090.service", "gemma-swe-4090.service"):
        for scope in ((), ("--user",)):
            if subprocess.run(["systemctl", *scope, "is-active", "--quiet", unit],
                              capture_output=True, timeout=10).returncode == 0:
                raise RuntimeError(f"GPU service remains active: {scope} {unit}")
    if busy := resources.gpu_processes(GPU_IDS):
        raise RuntimeError(f"GPU compute processes block BF16 collection: {busy}")
    if subprocess.run(["docker", "info"], capture_output=True, timeout=20).returncode:
        raise RuntimeError("Docker is unavailable")
    with socket.socket() as sock:
        if sock.connect_ex(("127.0.0.1", PORT)) == 0:
            raise RuntimeError(f"BF16 server port {PORT} is occupied")
    if not collect.AGENT_PYTHON.is_file() or not (ROOT / "benchmarks/.venv/bin/python").is_file():
        raise RuntimeError("Benchmark Python environments are missing")
    source_record()


def server_command() -> list[str]:
    return [str(ROOT / "benchmarks/.venv/bin/python"),
            str(ROOT / "benchmarks/serve_model.py"), "gemma-4-31b-it",
            "--port", str(PORT), "--gpus", "0,1,5", "--parallel", "3",
            "--max-model-len", "32768", "--gpu-memory-utilization", "0.94",
            "--max-num-seqs", "2", "--language-model-only"]


def normalized_server_config(raw: dict) -> dict:
    return {key: value for key, value in raw.items() if key != "started_at"}


def check_server_config(raw: dict) -> None:
    argv = raw.get("argv", [])
    inventory = {int(parts[0]): int(parts[1].split(":")[1], 16)
                 for row in raw.get("gpu_inventory", [])
                 if len(parts := row.split(", ")) >= 2}
    required = {"--served-model-name": "gemma-4-31b-it", "--port": str(PORT),
                "--pipeline-parallel-size": "3", "--max-model-len": "32768",
                "--max-num-seqs": "2", "--gpu-memory-utilization": "0.94"}
    if (raw.get("model_path") != str(ROOT / "models/gemma-4-31b-it") or
        raw.get("gpus") != "0,1,5" or
        raw.get("resolved_pci_bus_ids") != [inventory.get(index) for index in GPU_IDS] or
        "--language-model-only" not in argv or any(
            flag not in argv or argv[argv.index(flag) + 1] != value
            for flag, value in required.items())):
        raise RuntimeError("BF16 server config differs from the approved 5090/32k profile")


def wait_gpus_free(timeout: int = 120) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not resources.gpu_processes(GPU_IDS):
            return
        time.sleep(2)
    raise RuntimeError(f"GPU workers remained after bounded server shutdown: "
                       f"{resources.gpu_processes(GPU_IDS)}")


def start_server(attempt: int) -> tuple[subprocess.Popen, dict]:
    if busy := resources.gpu_processes(GPU_IDS):
        raise RuntimeError(f"Foreign 5090 GPU process before BF16 launch: {busy}")
    log_path = BASE / f"server_attempt_{attempt:03d}.log"
    launch_time = time.time()
    with log_path.open("a") as log:
        process = subprocess.Popen(server_command(), cwd=ROOT, stdout=log,
                                   stderr=subprocess.STDOUT, start_new_session=True)
    config_path = ROOT / "benchmarks/results/gemma-4-31b-it/server_config_gpus_0_1_5.json"
    deadline = time.monotonic() + 1800
    try:
        while time.monotonic() < deadline:
            if process.poll() is not None:
                raise RuntimeError(f"BF16 vLLM exited {process.returncode}; see {log_path}")
            try:
                with urlopen(URL + "/models", timeout=3) as response:
                    models = json.load(response).get("data", [])
                if any(item.get("id") == "gemma-4-31b-it" for item in models):
                    if not config_path.is_file() or config_path.stat().st_mtime < launch_time - 2:
                        raise RuntimeError("BF16 server config is stale")
                    raw = read_json(config_path)
                    check_server_config(raw)
                    match = re.search(r"GPU KV cache size: ([\d,]+) tokens", log_path.read_text())
                    if not match or int(match.group(1).replace(",", "")) < 32768:
                        raise RuntimeError("BF16 server did not demonstrate a 32k KV cache")
                    return process, raw
            except (OSError, TimeoutError):
                pass
            time.sleep(5)
        raise RuntimeError("BF16 server readiness exceeded 1800 seconds")
    except BaseException:
        resources.stop_process(process)
        wait_gpus_free()
        raise


def freeze_manifests(raw: dict, sources: dict) -> None:
    stable = normalized_server_config(raw)
    existing = read_json(SERVER_CONFIG)
    if existing and existing != stable:
        raise RuntimeError("BF16 server configuration changed between collection attempts")
    if not existing:
        atomic_json(SERVER_CONFIG, stable)
    desired = {"schema_version": 1, "batch": "base", "sources": sources,
               "server_config_sha256": sha(SERVER_CONFIG),
               "jobs": [{**job, "run_dir": str(job["run_dir"])}
                        for job in collect.jobs("base", collect.RESULTS)]}
    prior = read_json(MANIFEST)
    if prior and any(prior.get(key) != value for key, value in desired.items()):
        raise RuntimeError("BF16 controller manifest changed; use a new collection root")
    if not prior:
        atomic_json(MANIFEST, {**desired, "created_at": now()})
    collect.save_manifest("base", collect.RESULTS, SERVER_CONFIG,
                          base_checkpoint_digest=sources["model_checkpoint_sha256"])


def exact_capture(job: dict) -> None:
    directory = job["run_dir"]
    result = collect.validate_episode(job, policy_version="base",
                                      server_sha256=sha(SERVER_CONFIG))
    requests = [json.loads(line) for line in (directory / "context_requests.jsonl").read_text().splitlines()
                if line.strip()]
    calls = [json.loads(line) for line in (directory / "training_calls.jsonl").read_text().splitlines()
             if line.strip()]
    agents = [request for request in requests if request.get("request_kind") == "agent"]
    if len(agents) != len(calls) or not calls:
        raise RuntimeError("Missing agent request/capture pairs")
    pairs = {(request["rollout_id"], request["segment_index"]): request for request in agents}
    for call in calls:
        request = pairs.pop((call["rollout_id"], call["segment_index"]), None)
        response = call.get("response") or {}
        choices = response.get("choices") or []
        choice = choices[0] if choices else {}
        prompt = call.get("prompt_token_ids")
        completion = call.get("completion_token_ids")
        selected = call.get("selected_logprobs")
        token_logs = (choice.get("logprobs") or {}).get("content")
        if (request is None or not isinstance(prompt, list) or not isinstance(completion, list)
            or not completion or prompt != request.get("input_token_ids")
            or prompt != response.get("prompt_token_ids") or not isinstance(token_logs, list)
            or not isinstance(selected, list) or len(completion) != len(selected) or
            len(completion) != len(token_logs)):
            raise RuntimeError("BF16 capture lacks exact prompt/completion tokens or logprobs")
        if any(log.get("token") != f"token_id:{token}" or log.get("logprob") != prob
               for token, log, prob in zip(completion, token_logs, selected)):
            raise RuntimeError("BF16 selected-token logprobs disagree with response")
    if pairs:
        raise RuntimeError("Unmatched BF16 agent context requests")
    if any(not isinstance(request.get("input_tokens"), int) or
           not isinstance(request.get("max_tokens"), int) or
           request["input_tokens"] + request["max_tokens"] > 32768 for request in requests):
        raise RuntimeError("BF16 request exceeds 32k or lacks token accounting")
    if not isinstance(result.get("verification", {}).get("resolved"), bool):
        raise RuntimeError("Warmup lacks a held-out grade")


def assert_sources_frozen() -> None:
    frozen = read_json(MANIFEST).get("sources")
    if frozen and source_record() != frozen:
        raise RuntimeError("BF16 collection source/model inputs changed mid-batch")


def run_job(job: dict) -> dict:
    key = f"{job['task_id']}/seed_{job['seed']}"
    if collect.STOP.is_set():
        raise RuntimeError("Collection stopped")
    assert_sources_frozen()
    if read_json(job["run_dir"] / "result.json").get("status") == "complete":
        exact_capture(job)
        with STATUS_LOCK:
            state = read_json(STATUS)
            state.setdefault("jobs", {}).setdefault(key, {}).update(
                stage="complete", result="reused", finished_at=now())
            atomic_json(STATUS, state)
        return {"run_dir": str(job["run_dir"]), "status": "reused"}
    with STATUS_LOCK:
        state = read_json(STATUS)
        previous = state.get("jobs", {}).get(key, {})
        attempts = int(previous.get("attempts", 0))
        if attempts >= MAX_ATTEMPTS and previous.get("stage") != "complete":
            raise RuntimeError(f"Infrastructure attempts exhausted for {key}")
        item = {"stage": "running", "attempts": attempts + 1, "started_at": now()}
        state.setdefault("jobs", {})[key] = item
        atomic_json(STATUS, state)
    try:
        value = collect.collect_one(job, base_url=URL, server_config=SERVER_CONFIG,
                                    timeout_seconds=7200, retry_partial=attempts > 0)
        exact_capture(job)
    except Exception as exc:
        result = read_json(job["run_dir"] / "result.json")
        stage = "invalid_complete" if result.get("status") == "complete" else "partial"
        with STATUS_LOCK:
            state = read_json(STATUS)
            state["jobs"][key].update(stage=stage, error=repr(exc), finished_at=now())
            atomic_json(STATUS, state)
        raise
    with STATUS_LOCK:
        state = read_json(STATUS)
        state["jobs"][key].update(stage="complete", result=value["status"], finished_at=now())
        atomic_json(STATUS, state)
    return value


def run_campaign() -> None:
    BASE.mkdir(parents=True, exist_ok=True)
    with (resources.RESULTS / ".scheduler.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        sources = source_record()
        prior = read_json(MANIFEST)
        if prior and prior.get("sources") != sources:
            raise RuntimeError("BF16 source/model hashes changed after collection began")
        if read_json(STATUS).get("stage") == "complete":
            if not prior or not SERVER_CONFIG.is_file() or sha(SERVER_CONFIG) != prior.get("server_config_sha256"):
                raise RuntimeError("Completed BF16 collection lost its frozen manifest")
            collect.save_manifest("base", collect.RESULTS, SERVER_CONFIG,
                                  base_checkpoint_digest=prior["sources"]["model_checkpoint_sha256"])
            if not (BASE / "prepared_rollouts.json").is_file():
                raise RuntimeError("Completed BF16 collection lost its prepared output")
            for job in collect.jobs("base", collect.RESULTS):
                exact_capture(job)
            return
        for key, item in read_json(STATUS).get("jobs", {}).items():
            if item.get("stage") == "invalid_complete" or (
                item.get("stage") != "complete" and int(item.get("attempts", 0)) >= MAX_ATTEMPTS
            ):
                raise RuntimeError(f"BF16 rollout needs review before relaunch: {key}")
        preflight()
        state = read_json(STATUS)
        attempt = int(state.get("server_attempt", 0)) + 1
        update_status("server_starting", server_attempt=attempt)
        process = None
        try:
            process, raw = start_server(attempt)
            if source_record() != sources:
                raise RuntimeError("BF16 source/model inputs changed during server startup")
            freeze_manifests(raw, sources)
            instance_path = BASE / f"server_instance_{attempt:03d}.json"
            atomic_json(instance_path, raw)
            state = read_json(STATUS)
            instances = state.get("server_instances", []) + [{"attempt": attempt,
                "config": str(instance_path), "config_sha256": sha(instance_path),
                "started_at": raw["started_at"]}]
            update_status("server_ready", server_instances=instances)
            collect.check_server(URL, SERVER_CONFIG, batch="base")
            jobs = collect.jobs("base", collect.RESULTS)
            collect.STOP.clear()
            warmup = jobs[0]
            run_job(warmup)
            update_status("warmup_validated", warmup=str(warmup["run_dir"]))
            for job in jobs[1:]:
                if read_json(job["run_dir"] / "result.json").get("status") == "complete":
                    exact_capture(job)
            pending = [job for job in jobs[1:] if read_json(job["run_dir"] / "result.json").get("status") != "complete"]
            with ThreadPoolExecutor(max_workers=2) as pool:
                futures = [pool.submit(run_job, job) for job in pending]
                try:
                    for future in as_completed(futures):
                        future.result()
                except BaseException:
                    collect.stop_active([job["run_dir"] for job in pending])
                    for future in futures:
                        future.cancel()
                    raise
            for job in jobs:
                exact_capture(job)
            assert_sources_frozen()
            update_status("batch_validated", complete_jobs=len(jobs))
            from argparse import Namespace
            collect.prepare(Namespace(batch="base", output_root=collect.RESULTS,
                                      server_config=SERVER_CONFIG, adapter_alias=None,
                                      checkpoint_id=None, output=BASE / "prepared_rollouts.json"))
            update_status("complete", prepared=str(BASE / "prepared_rollouts.json"))
        finally:
            collect.stop_active([job["run_dir"] for job in collect.jobs("base", collect.RESULTS)])
            if process is not None:
                resources.stop_process(process)
                wait_gpus_free()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("dry-run", "status", "run"))
    args = parser.parse_args()
    if args.action == "status":
        print(json.dumps(read_json(STATUS), indent=2))
    elif args.action == "dry-run":
        print(json.dumps({"output_root": str(collect.RESULTS),
                          "jobs": [{**job, "run_dir": str(job["run_dir"])}
                                   for job in collect.jobs("base", collect.RESULTS)],
                          "server_command": server_command(),
                          "sources": source_record()}, indent=2))
    else:
        signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt))
        signal.signal(signal.SIGINT, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt))
        try:
            run_campaign()
        except BaseException as exc:
            update_status("error", error=repr(exc))
            raise


if __name__ == "__main__":
    main()
