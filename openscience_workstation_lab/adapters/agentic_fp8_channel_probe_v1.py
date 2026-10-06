"""Bounded, source-pinned Agentic FP8 serving qualification. No GPU use in --dry-run."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "openscience_workstation_lab/experiments/AGENTICFP8CHANNEL0/manifest.json"
STATE = ROOT / "grpo_workstation_lab/orchestration/state.json"
UNIT = "grpo-lab-agenticfp8channel0.service"
PINNED = {
    "openscience_workstation_lab/cohorts_v1.json": "799fdb572502a548e08a87d7415342b51588f07a3fc646c26da345cf719315e9",
    "models/agentic-27b/config.json": "0e9804c6f1769cf862cbf29cf2f492dc1718c561ea84fa7905f1ec604d02e04a",
    "models/agentic-27b/model.safetensors.index.json": "a600c6626eb1eb653a3f078ab3dd1c7a8fab2e71185c7ef3aa923a39aaa637be",
    "models/agentic-27b/generation_config.json": "a4cef85934ea1fdcb207944dbc6eee70dbbf16806874428556ae33023336c0a4",
    "models/agentic-27b/tokenizer_config.json": "792fa3f0cb88b111e54ef3134c873531008c4df471d108da17903426e308aa7b",
    "models/agentic-27b/chat_template.jinja": "c3cf9e34abf4f9e36c2d72165aa9c132d3e2a725b6c2586aaa3a8af9d7a81041",
    "models/agentic-27b/.cache/huggingface/download/config.json.metadata": "2a47359513858e125077d6ff0073e3402c33bd056e2ad334a3d4ee751e20f7f4",
    "benchmarks/.venv/bin/vllm": "39a26dab319f89f1d16c2b14d6b9df15bbef690d85473278bbfb1eda82244d09",
    "benchmarks/.venv/lib/python3.12/site-packages/vllm/config/quantization.py": "acffc52f525b39a88efd656f1ed705ce3a1b758298bb0684fac7694776bc10b4",
    "benchmarks/.venv/lib/python3.12/site-packages/vllm/platforms/cuda.py": "f0464617920723fd7a088b05aee84aa6b97ff8bf3ff4301fc474de67afb0ca31",
    "benchmarks/.venv/lib/python3.12/site-packages/vllm/model_executor/models/qwen3_5.py": "3abeac36180df7bd1bd96b1a7c698a8f212d92c063026420cbdd16d1980e90e6",
    "benchmarks/.venv/lib/python3.12/site-packages/vllm/entrypoints/openai/api_server.py": "470ff555bdc19f8e17edf4ee7b6ec3f49ff5af0f773e2a7f91bab536e2239109",
    "grpo_workstation_lab/orchestration/lease_run.py": "fd8b12557914e365d48c48395a01f305fbb66cdef6fef8e7c93a746ff929fa25",
    "grpo_workstation_lab/orchestration/reconcile.py": "e70cb6d7c131005b8f65972d836cae0ed61bc62a2557f70a6d8691604fac1247",
}
GPU_UUIDS = [
    "GPU-ef79a5da-b848-4f9d-0757-fef2c475b445",
    "GPU-7e8e4db9-0d09-83aa-6c18-5107564e3dc7",
    "GPU-7cd4029c-4d25-a4fb-f511-553261bcb77c",
]
SERVER_ARGS = [
    str(ROOT / "benchmarks/.venv/bin/vllm"), "serve", str(ROOT / "models/agentic-27b"),
    "--served-model-name", "agentic-27b-fp8-channel", "--host", "127.0.0.1",
    "--port", "8030", "--pipeline-parallel-size", "3", "--quantization", "fp8_per_channel",
    "--max-model-len", "262144", "--max-num-seqs", "1", "--gpu-memory-utilization", "0.85",
    "--enable-auto-tool-choice", "--tool-call-parser", "qwen3_xml",
    "--reasoning-parser", "qwen3", "--default-chat-template-kwargs", '{"enable_thinking":true}',
]
REQUEST = {
    "model": "agentic-27b-fp8-channel", "messages": [{"role": "user", "content": "Reply with OK."}],
    "tools": [{"type": "function", "function": {"name": "noop", "description": "No operation",
                                             "parameters": {"type": "object", "properties": {}}}}],
    "tool_choice": "auto", "temperature": 0, "top_p": 1, "max_tokens": 16,
}


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate(manifest: dict) -> None:
    for relative, expected in PINNED.items():
        if digest(ROOT / relative) != expected:
            raise RuntimeError(f"Source drift: {relative}")
    revision = (ROOT / "models/agentic-27b/.cache/huggingface/download/config.json.metadata").read_text().splitlines()[0]
    if revision != "2173ae2effcf4237ac75bb802ad150fba2e447f2":
        raise RuntimeError("Model revision drift")
    config = json.loads((ROOT / "models/agentic-27b/config.json").read_text())
    if config["architectures"] != ["Qwen3_5ForConditionalGeneration"] or config["text_config"]["max_position_embeddings"] != 262144:
        raise RuntimeError("Model architecture/context drift")
    index = json.loads((ROOT / "models/agentic-27b/model.safetensors.index.json").read_text())
    shards = set(index["weight_map"].values())
    if len(shards) != 12 or any(not (ROOT / "models/agentic-27b" / name).is_file() for name in shards):
        raise RuntimeError("Model shards missing")
    for name in shards:
        metadata = ROOT / "models/agentic-27b/.cache/huggingface/download" / f"{name}.metadata"
        if not metadata.is_file() or metadata.read_text().splitlines()[0] != revision:
            raise RuntimeError(f"Shard revision drift: {name}")
    req = manifest["resource_request"]
    if (manifest["id"] != "AGENTICFP8CHANNEL0" or
            manifest["command"] != [sys.executable, str(Path(__file__).resolve()), "--execute"] or
            req["physical_gpu_indices"] != [2, 3, 4] or req["gpu_uuids"] != GPU_UUIDS or
            req["ports"] != [8030] or req["per_gpu_reserve_gib"] < 2 or
            req["timeout_seconds"] > 900 or req["docker_slots"] != 0 or
            req["artifact_root"] != str(MANIFEST.parent)):
        raise RuntimeError("Manifest contract drift")
    if REQUEST != manifest["request"] or SERVER_ARGS != manifest["server_argv"]:
        raise RuntimeError("Probe request/server drift")


def gpu_rows() -> list[dict]:
    output = subprocess.check_output([
        "nvidia-smi", "-i", "2,3,4", "--query-gpu=index,uuid,memory.total,memory.used,memory.free",
        "--format=csv,noheader,nounits"], text=True)
    rows = []
    for line in output.splitlines():
        fields = [x.strip() for x in line.split(",")]
        rows.append(dict(zip(("index", "uuid", "total_mib", "used_mib", "free_mib"), fields)))
    if len(rows) != 3 or [row["uuid"] for row in rows] != GPU_UUIDS:
        raise RuntimeError("GPU identity drift")
    return rows


def worker_processes() -> list[str]:
    output = subprocess.check_output([
        "nvidia-smi", "--query-compute-apps=gpu_uuid,pid,used_gpu_memory",
        "--format=csv,noheader,nounits"], text=True)
    return [line.strip() for line in output.splitlines()
            if line.split(",", 1)[0].strip() in GPU_UUIDS]


def owned_lease() -> None:
    state = json.loads(STATE.read_text())
    matches = [x for x in state["active_lab_jobs"] if x["id"] == "AGENTICFP8CHANNEL0"]
    if len(matches) != 1 or matches[0]["unit"] != UNIT or matches[0]["gpu_uuids"] != GPU_UUIDS:
        raise RuntimeError("Exact shared GRPO lease not active")
    for lease in state["active_lab_jobs"]:
        if lease["id"] != "AGENTICFP8CHANNEL0" and (set(lease["gpu_uuids"]) & set(GPU_UUIDS) or 8030 in lease["ports"]):
            raise RuntimeError("Shared lease conflict")


def http_json(url: str, payload: dict | None = None) -> dict:
    body = json.dumps(payload).encode() if payload is not None else None
    request = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=10) as response:
        return json.load(response)


def execute(manifest: dict) -> None:
    if manifest["admission"] != "approved_after_measured_fp8_peak":
        raise RuntimeError("4090 launch blocked: no measured FP8 peak proves 2 GiB reserve")
    evidence = manifest.get("measured_admission", {})
    peaks = evidence.get("per_gpu_peak_mib")
    source = Path(evidence.get("source_artifact", ""))
    if (not isinstance(peaks, list) or len(peaks) != 3 or
            any(type(x) is not int or x <= 0 or x + 2048 > 24564 for x in peaks) or
            not source.is_file() or digest(source) != evidence.get("source_artifact_sha256") or
            any(manifest["resource_request"]["per_gpu_peak_vram_gib_estimate"] * 1024 < x for x in peaks)):
        raise RuntimeError("Measured FP8 peak evidence missing or fails 2 GiB reserve")
    # The shared launcher makes the lease first; allow its state write to complete.
    lease_deadline = time.monotonic() + 30
    while True:
        try:
            owned_lease()
            break
        except RuntimeError:
            if time.monotonic() >= lease_deadline:
                raise
            time.sleep(0.2)
    rows = gpu_rows()
    if any(int(row["free_mib"]) < peak + 2048 for row, peak in zip(rows, peaks)):
        raise RuntimeError("Live GPU headroom below measured peak plus reserve")
    artifact = MANIFEST.parent
    telemetry = artifact / "telemetry.jsonl"
    log_path = artifact / "server.log"
    env = os.environ.copy()
    env.update({"CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": "2,3,4",
                "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"})
    started = time.monotonic()
    with log_path.open("a") as log, telemetry.open("a") as metrics:
        process = subprocess.Popen(SERVER_ARGS, cwd=ROOT, env=env, stdout=log,
                                   stderr=subprocess.STDOUT, start_new_session=True)
        result = {"server_pid": process.pid, "server_argv": SERVER_ARGS, "environment":
                  {key: env[key] for key in ("CUDA_DEVICE_ORDER", "CUDA_VISIBLE_DEVICES",
                                             "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")},
                  "source_sha256": PINNED, "model_revision": "2173ae2effcf4237ac75bb802ad150fba2e447f2"}
        try:
            next_sample = 0.0
            while time.monotonic() - started < 840:
                elapsed = time.monotonic() - started
                if process.poll() is not None:
                    raise RuntimeError(f"vLLM exited during startup: {process.returncode}")
                if elapsed >= next_sample:
                    rows = gpu_rows()
                    metrics.write(json.dumps({"elapsed_seconds": elapsed, "gpus": rows,
                                              "worker_processes": worker_processes()}) + "\n")
                    metrics.flush()
                    if any(int(row["free_mib"]) < 2048 for row in rows):
                        raise RuntimeError("2 GiB GPU reserve breached")
                    next_sample = elapsed + 2
                try:
                    models = http_json("http://127.0.0.1:8030/v1/models")
                    if any(x.get("id") == REQUEST["model"] for x in models.get("data", [])):
                        result["readiness_seconds"] = elapsed
                        break
                except (OSError, ValueError, urllib.error.URLError):
                    pass
                time.sleep(1)
            else:
                raise RuntimeError("Startup deadline 840 seconds exceeded")
            result["request"] = REQUEST
            result["response"] = http_json("http://127.0.0.1:8030/v1/chat/completions", REQUEST)
            rows = gpu_rows()
            metrics.write(json.dumps({"elapsed_seconds": time.monotonic() - started, "gpus": rows,
                                      "worker_processes": worker_processes()}) + "\n")
            metrics.flush()
            if any(int(row["free_mib"]) < 2048 for row in rows):
                raise RuntimeError("2 GiB GPU reserve breached after request")
            result["elapsed_seconds"] = time.monotonic() - started
            choices = result["response"].get("choices", [])
            if len(choices) != 1 or not isinstance(choices[0].get("message"), dict):
                raise RuntimeError("Malformed OpenAI response")
            if result["elapsed_seconds"] >= 900:
                raise RuntimeError("Overall 900-second deadline exceeded")
            result["status"] = "completed_short_probe"
        except BaseException as exc:
            result["status"] = "failed"
            result["error"] = repr(exc)
            raise
        finally:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait(timeout=5)
            result["server_returncode"] = process.returncode
            result["stopped_elapsed_seconds"] = time.monotonic() - started
            (artifact / "probe_result.json").write_text(json.dumps(result, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if args.dry_run == args.execute:
        parser.error("select exactly one mode")
    manifest = json.loads(MANIFEST.read_text())
    validate(manifest)
    if args.dry_run:
        print(json.dumps({"status": "blocked", "source_sha256": PINNED,
                          "lease_command": [sys.executable, str(ROOT / "grpo_workstation_lab/orchestration/lease_run.py"), str(MANIFEST)],
                          "unit": UNIT, "server_argv": SERVER_ARGS, "request": REQUEST}, indent=2))
    else:
        execute(manifest)


if __name__ == "__main__":
    main()
