"""Continue the two GPU groups after their current local-model batches finish."""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "benchmarks/results"
HARNESSES = ("mini-swe-agent", "live-swe-agent", "codex", "claude-code", "pi")
INSTANCES = [json.loads(line)["instance_id"] for line in (ROOT / "data/tasks.jsonl").open()]
AGENT_PYTHON = ROOT / "benchmarks/agent-env/bin/python"
SERVER_PYTHON = ROOT / "benchmarks/.venv/bin/python"
PROXY_PYTHON = ROOT / "benchmarks/proxy-env/bin/python"

GROUPS = {
    "5090": {
        "current": ("gemma-4-31b-it-qat-w4a16-ct", 8000, 4000, 262144, 6, None),
        "future": [
            ("gemma-4-31b-it", 8002, 4002, 262144, 4, None, "0,1,5", 3, 0.94),
            ("agentic-27b", 8004, 4004, 262144, 4, 8006, "0,1,5", 3, 0.94),
        ],
        "gpu_indices": {0, 1, 5},
    },
    "4090": {
        "current": ("qwen3.8-27b", 8001, 4001, 262144, 4, 8005),
        "future": [
            ("muse-glimmer-30b", 8003, 4003, 131072, 4, None, "2,3,4,6", 4, 0.94),
        ],
        "gpu_indices": {2, 3, 4, 6},
    },
}

RESUME_MODELS = {
    "5090": [
        ("gemma-4-31b-it-qat-w4a16-ct", 8000, 4000, 262144, 6, None, "0,1,5", 3, 0.90),
        *GROUPS["5090"]["future"],
    ],
    "4090": [
        ("qwen3.8-27b", 8001, 4001, 262144, 4, 8005, "2,3,4,6", 4, 0.94),
        *GROUPS["4090"]["future"],
    ],
}


def note(group: str, stage: str, **extra: object) -> None:
    state = {"updated_at": datetime.now(timezone.utc).isoformat(), "stage": stage, **extra}
    (RESULTS / f"controller_{group}.json").write_text(json.dumps(state, indent=2) + "\n")
    print(json.dumps(state), flush=True)


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False


def active_runs(model: str) -> bool:
    result = subprocess.run(["pgrep", "-af", "run_one.py"], capture_output=True, text=True)
    return any(f"--model {model}" in line and "benchmarks/run_one.py" in line
               for line in result.stdout.splitlines())


def wait_for_batches(group: str, pids: list[int], model: str) -> None:
    while any(alive(pid) for pid in pids) or active_runs(model):
        note(group, "waiting_for_existing_batches", model=model,
             active_batch_pids=[pid for pid in pids if alive(pid)])
        time.sleep(60)


def remaining(model: str, instances: list[str] = INSTANCES) -> list[str]:
    missing = []
    for instance in instances:
        for harness in HARNESSES:
            path = RESULTS / model / harness / instance / "result.json"
            try:
                complete = json.loads(path.read_text()).get("status") == "complete"
            except (OSError, json.JSONDecodeError):
                complete = False
            if not complete:
                missing.append(instance)
                break
    return missing


def run_batch(group: str, model: str, base_port: int, proxy_port: int, context: int,
              workers: int, instances: list[str], label: str, adapter_port: int | None = None) -> None:
    if not instances:
        return
    directory = RESULTS / model
    directory.mkdir(parents=True, exist_ok=True)
    base = adapter_port or base_port
    argv = [str(AGENT_PYTHON), str(ROOT / "benchmarks/run_batch.py"),
            "--model", model, "--base-url", f"http://127.0.0.1:{base}/v1",
            "--anthropic-url", f"http://127.0.0.1:{proxy_port}", "--context", str(context),
            "--workers", str(workers), "--instances", *instances]
    note(group, "running_batch", model=model, label=label, instances=len(instances), workers=workers)
    with (directory / f"{label}.jsonl").open("w") as output, (directory / f"{label}.stderr.log").open("w") as error:
        result = subprocess.run(argv, cwd=ROOT, stdout=output, stderr=error)
    if result.returncode:
        raise RuntimeError(f"{model} {label} exited {result.returncode}")


def ensure_complete(group: str, model: str, base_port: int, proxy_port: int,
                    context: int, workers: int, adapter_port: int | None = None,
                    label_prefix: str = "resume") -> None:
    for attempt in range(1, 4):
        missing = remaining(model)
        if not missing:
            note(group, "model_complete", model=model)
            return
        run_batch(group, model, base_port, proxy_port, context, workers, missing,
                  f"{label_prefix}_pass_{attempt}", adapter_port)
    missing = remaining(model)
    if missing:
        raise RuntimeError(f"{model}: {len(missing)} instances still have incomplete harness runs")
    note(group, "model_complete", model=model)


def downloaded(model: str) -> bool:
    directory = ROOT / "models" / model
    indices = list(directory.glob("*.safetensors.index.json"))
    if not indices or not (directory / "config.json").exists():
        return False
    shards = set(json.loads(indices[0].read_text()).get("weight_map", {}).values())
    return bool(shards) and all((directory / shard).is_file() for shard in shards) and not any(
        (directory / ".cache/huggingface/download").glob("*.incomplete")
    )


def wait_download(group: str, model: str) -> None:
    while not downloaded(model):
        note(group, "waiting_for_download", model=model)
        time.sleep(60)


def ready(port: int) -> bool:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=3) as response:
            return response.status == 200
    except Exception:
        return False


def wait_ready(process: subprocess.Popen, port: int, label: str) -> None:
    deadline = time.monotonic() + 1800
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"{label} exited {process.returncode} before serving port {port}")
        if ready(port):
            return
        time.sleep(10)
    raise RuntimeError(f"{label} did not serve port {port} within 30 minutes")


def start(argv: list[str], log: Path) -> subprocess.Popen:
    env = os.environ.copy()
    for key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "OPENAI_API_KEY", "ANTHROPIC_API_KEY", "VLLM_API_KEY"):
        env.pop(key, None)
    with log.open("a") as output:
        return subprocess.Popen(argv, cwd=ROOT, env=env, stdout=output, stderr=subprocess.STDOUT,
                                start_new_session=True)


def stop_pid(pid: int, expected_model: str) -> None:
    path = Path(f"/proc/{pid}/cmdline")
    if not path.exists():
        return
    command = path.read_bytes().replace(b"\x00", b" ").decode(errors="replace")
    if expected_model not in command:
        raise RuntimeError(f"Refusing to stop PID {pid}; command does not contain {expected_model}")
    try:
        os.kill(pid, signal.SIGTERM)
    except ProcessLookupError:
        pass


def wait_gpu_free(group: str) -> None:
    deadline = time.monotonic() + 600
    while time.monotonic() < deadline:
        result = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used",
                                 "--format=csv,noheader,nounits"], capture_output=True, text=True)
        used = {int(row.split(",")[0]): int(row.split(",")[1])
                for row in result.stdout.splitlines() if "," in row}
        if all(used.get(index, 99999) < 6000 for index in GROUPS[group]["gpu_indices"]):
            return
        time.sleep(10)
    raise RuntimeError(f"GPU group {group} did not release memory")


def run_future(group: str, config: tuple, *, resume_label: str | None = None) -> None:
    model, port, proxy_port, context, workers, adapter_port, gpus, parallel, memory = config
    if model == "gemma-4-31b-it-qat-w4a16-ct":
        if not (ROOT / "models" / model / "model.safetensors").is_file():
            raise RuntimeError(f"Kaggle model file is missing: {model}")
    else:
        wait_download(group, model)
    directory = RESULTS / model
    directory.mkdir(parents=True, exist_ok=True)
    services: list[subprocess.Popen] = []
    try:
        note(group, "starting_model", model=model, gpus=gpus, context=context)
        server = start([str(SERVER_PYTHON), str(ROOT / "benchmarks/serve_model.py"), model,
                        "--port", str(port), "--gpus", gpus, "--parallel", str(parallel),
                        "--gpu-memory-utilization", str(memory)], directory / "server.log")
        services.append(server)
        wait_ready(server, port, model)
        upstream = port
        if adapter_port:
            adapter = start([str(AGENT_PYTHON), str(ROOT / "benchmarks/telemetry_proxy.py"),
                             "--upstream", f"http://127.0.0.1:{port}/v1", "--port", str(adapter_port),
                             "--output", str(directory / "alias_requests.jsonl"),
                             "--map-high-to-xhigh", "--normalize-system-messages"],
                            directory / "alias.log")
            services.append(adapter)
            wait_ready(adapter, adapter_port, f"{model} adapter")
            upstream = adapter_port
        proxy = start([str(PROXY_PYTHON), str(ROOT / "benchmarks/serve_proxy.py"), model,
                       "--vllm-url", f"http://127.0.0.1:{upstream}/v1", "--port", str(proxy_port)],
                      directory / "proxy.log")
        services.append(proxy)
        wait_ready(proxy, proxy_port, f"{model} Anthropic proxy")
        if remaining(model, ["fastapi_14492"]):
            run_batch(group, model, port, proxy_port, context, workers, ["fastapi_14492"],
                      f"{resume_label}_smoke" if resume_label else "smoke", adapter_port)
        if remaining(model, ["fastapi_14492"]):
            raise RuntimeError(f"{model}: smoke tasks did not complete; inspect saved errors")
        ensure_complete(group, model, port, proxy_port, context, workers, adapter_port,
                        label_prefix=resume_label or "resume")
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


def refresh_analysis(model: str) -> None:
    subprocess.run([str(AGENT_PYTHON), str(ROOT / "benchmarks/reconcile_usage.py"),
                    "--model", model], cwd=ROOT, check=True)
    subprocess.run([str(AGENT_PYTHON), str(ROOT / "benchmarks/analyze.py")], cwd=ROOT, check=True)


def pending_models(group: str) -> list[tuple]:
    return [config for config in RESUME_MODELS[group] if remaining(config[0])]


def wait_prerequisites(group: str) -> None:
    deadline = time.monotonic() + 1800
    while time.monotonic() < deadline:
        gpu = subprocess.run(["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"],
                             capture_output=True, text=True)
        docker = subprocess.run(["docker", "info"], capture_output=True)
        if gpu.returncode == 0 and len(gpu.stdout.splitlines()) == 7 and docker.returncode == 0:
            return
        note(group, "waiting_for_prerequisites", gpu_count=len(gpu.stdout.splitlines()),
             docker_ready=docker.returncode == 0)
        time.sleep(15)
    raise RuntimeError("Seven GPUs and Docker did not become ready within 30 minutes")


def clean_group_containers(group: str, model_names: list[str] | None = None) -> None:
    """Remove task containers left by a terminated controller before retrying their workspaces."""
    listing = subprocess.run(
        ["docker", "ps", "--quiet", "--filter", "ancestor=gemma-swe-sandbox:public"],
        capture_output=True, text=True, check=True,
    )
    ids = listing.stdout.split()
    if not ids:
        return
    details = subprocess.run(["docker", "inspect", *ids], capture_output=True, text=True, check=True)
    roots = [RESULTS / name for name in model_names] if model_names else [
        RESULTS / config[0] for config in RESUME_MODELS[group]]
    stale = [container["Id"] for container in json.loads(details.stdout)
             if any(mount.get("Type") == "bind" and mount.get("Destination") == "/workspace"
                    and any(Path(mount["Source"]).is_relative_to(root) for root in roots)
                    for mount in container.get("Mounts", []))]
    if stale:
        note(group, "cleaning_stale_containers", container_ids=stale)
        subprocess.run(["docker", "rm", "--force", *stale], check=True, capture_output=True, text=True)


def resume_group(group: str) -> None:
    pending = pending_models(group)
    note(group, "resuming", pending_models=[config[0] for config in pending])
    if pending:
        wait_prerequisites(group)
        clean_group_containers(group)
    label = "boot_" + datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    for config in pending:
        model = config[0]
        # Recheck after earlier models finish; the result cache is authoritative.
        if not remaining(model):
            continue
        run_future(group, config, resume_label=label)
        refresh_analysis(model)
    note(group, "finished")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--group", choices=GROUPS, required=True)
    parser.add_argument("--wait-pids", nargs="+", type=int)
    parser.add_argument("--old-service-pids", nargs="+", type=int)
    parser.add_argument("--resume", action="store_true", help="Resume every unfinished model in this GPU group")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    group = args.group
    config = GROUPS[group]
    if args.dry_run:
        if args.resume:
            print(json.dumps({"group": group, "pending_models": [item[0] for item in pending_models(group)]},
                             indent=2))
        else:
            print(json.dumps(config, default=list, indent=2))
        return
    try:
        if args.resume:
            resume_group(group)
            return
        if not args.wait_pids or not args.old_service_pids:
            parser.error("--wait-pids and --old-service-pids are required without --resume")
        current, port, proxy_port, context, workers, adapter_port = config["current"]
        wait_for_batches(group, args.wait_pids, current)
        ensure_complete(group, current, port, proxy_port, context, workers, adapter_port)
        refresh_analysis(current)
        for pid in args.old_service_pids:
            stop_pid(pid, current)
        wait_gpu_free(group)
        for future in config["future"]:
            run_future(group, future)
            refresh_analysis(future[0])
        note(group, "finished")
    except Exception as exc:
        note(group, "needs_attention", error=repr(exc))
        raise


if __name__ == "__main__":
    main()
