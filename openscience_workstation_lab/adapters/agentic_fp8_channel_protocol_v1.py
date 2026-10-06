"""Bounded final/tool/75k protocol probe for the exact Agentic FP8 4090 service."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import signal
import subprocess
import sys
import threading
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

from tokenizers import Tokenizer
import agentic_fp8_channel_probe_v1 as base


ROOT = base.ROOT
MANIFEST = ROOT / "openscience_workstation_lab/experiments/AGENTICFP8CHANNEL2/manifest.json"
UNIT = "grpo-lab-agenticfp8channel2.service"
SERVER_ARGS = ["8032" if item == "8030" else item for item in base.SERVER_ARGS]
PINNED_EXTRA = {
    "openscience_workstation_lab/adapters/agentic_fp8_channel_probe_v1.py":
        "108708164dc3c49fb02d60c73e39ba9ab2f53402abe3a600817b10465dc8c04b",
    "models/agentic-27b/tokenizer.json": "06b9509352d2af50381ab2247e083b80d32d5c0aba91c272ca9ff729b6a0e523",
    "benchmarks/results/agentic-27b/mini-swe-agent/httpx_3672/result.json":
        "ef39c782eef53fb444e6eabe444607e3a47b405fcbe2d513805346a9950e44da",
    "benchmarks/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/quantization/online/fp8.py":
        "9a85ec701ae187898af9c65a3ce17ad0c3d5d741e60eb8f8c61ef48b036ac4a6",
    "benchmarks/.venv/lib/python3.12/site-packages/vllm/model_executor/model_loader/base_loader.py":
        "5291c330c4ed5634a9ea1d535364c26162b60251aa2af03fd409b88c34d836e2",
    "benchmarks/.venv/lib/python3.12/site-packages/vllm/entrypoints/openai/chat_completion/protocol.py":
        "51fb06a943201ffdc0a0bbae44b79a996bdd6ae3373593a67666868d996451b2",
    "benchmarks/.venv/lib/python3.12/site-packages/vllm/entrypoints/openai/chat_completion/serving.py":
        "ea1f76074a9587c8054f54d30a6ba748b6a5fc4d90dd82c801504505c1da1f92",
}
PINNED_SOURCES = {**base.PINNED,
    "grpo_workstation_lab/orchestration/lease_run.py":
        "0881acc8a8cc318af54db35d693a2aacb05180ec9928511b00cb381afc51c307",
    **PINNED_EXTRA}
UNIT_LIMIT_SECONDS = 900
INTERNAL_DEADLINE_SECONDS = 840
CLEANUP_BUDGET_SECONDS = 20
FINAL_MESSAGE = "Reply with the single word OK."
TOOL_MESSAGE = "Call the noop tool with an empty object, then stop."
TOOL = {"type": "function", "function": {"name": "noop", "description": "No operation",
        "parameters": {"type": "object", "properties": {}, "additionalProperties": False}}}
LONG_PREFIX = "Read the following repeated context and reply OK.\n"
LONG_BLOCK = "Review this repository observation. Keep context; answer OK when finished.\n"
LONG_SUFFIX = "End of context. Reply OK."
REPETITIONS = 5400


def utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def request_plan() -> dict:
    return {
        "final": {"messages": [{"role": "user", "content": FINAL_MESSAGE}],
                  "temperature": 0, "top_p": 1, "max_tokens": 256},
        "tool": {"messages": [{"role": "user", "content": TOOL_MESSAGE}],
                 "tools": [TOOL], "tool_choice": {"type": "function", "function": {"name": "noop"}},
                 "temperature": 0, "top_p": 1, "max_tokens": 256},
        "long": {"prefix": LONG_PREFIX, "block": LONG_BLOCK, "repetitions": REPETITIONS,
                 "suffix": LONG_SUFFIX, "temperature": 0, "top_p": 1, "max_tokens": 16,
                 "minimum_observed_prompt_tokens": 75000},
    }


def long_content() -> tuple[str, int]:
    content = LONG_PREFIX + LONG_BLOCK * REPETITIONS + LONG_SUFFIX
    tokenizer = Tokenizer.from_file(str(ROOT / "models/agentic-27b/tokenizer.json"))
    raw_tokens = len(tokenizer.encode(content).ids)
    if raw_tokens < 75000 or raw_tokens > 80000:
        raise RuntimeError(f"Long prompt token count drift: {raw_tokens}")
    return content, raw_tokens


def validate(manifest: dict) -> int:
    for relative, expected in PINNED_SOURCES.items():
        if base.digest(ROOT / relative) != expected:
            raise RuntimeError(f"Source drift: {relative}")
    revision = (ROOT / "models/agentic-27b/.cache/huggingface/download/config.json.metadata").read_text().splitlines()[0]
    config = json.loads((ROOT / "models/agentic-27b/config.json").read_text())
    index = json.loads((ROOT / "models/agentic-27b/model.safetensors.index.json").read_text())
    shards = set(index["weight_map"].values())
    if (revision != "2173ae2effcf4237ac75bb802ad150fba2e447f2" or
            config["architectures"] != ["Qwen3_5ForConditionalGeneration"] or
            config["text_config"]["max_position_embeddings"] != 262144 or len(shards) != 12):
        raise RuntimeError("Model revision/architecture/shard drift")
    for name in shards:
        metadata = ROOT / "models/agentic-27b/.cache/huggingface/download" / f"{name}.metadata"
        if (not (ROOT / "models/agentic-27b" / name).is_file() or not metadata.is_file() or
                metadata.read_text().splitlines()[0] != revision):
            raise RuntimeError(f"Model shard revision drift: {name}")
    cohort = json.loads((ROOT / "openscience_workstation_lab/cohorts_v1.json").read_text())
    frozen = {row["instance_id"]: row for row in cohort["agentic_baseline_48"]}
    peaks = []
    for instance_id in cohort["stage_one_24"]:
        row = frozen[instance_id]
        path = ROOT / row["result_path"]
        if base.digest(path) != row["result_sha256"]:
            raise RuntimeError(f"Frozen baseline drift: {instance_id}")
        peaks.append((json.loads(path.read_text())["usage"]["peak_prompt_tokens"], instance_id))
    if max(peaks) != (74890, "httpx_3672"):
        raise RuntimeError("Frozen first-24 peak prompt drift")
    req = manifest["resource_request"]
    if (manifest["id"] != "AGENTICFP8CHANNEL2" or
            (manifest["status"], manifest["admission"]) not in {
                ("candidate_pending_independent_review", "candidate_pending_independent_review"),
                ("approved_for_one_bounded_probe", "approved_after_independent_review")} or
            manifest["command"] != [sys.executable, str(Path(__file__).resolve()), "--execute"] or
            manifest["server_argv"] != SERVER_ARGS or manifest["request_plan"] != request_plan() or
            req["physical_gpu_indices"] != [2, 3, 4] or req["gpu_uuids"] != base.GPU_UUIDS or
            req["ports"] != [8032] or req["per_gpu_peak_vram_gib_estimate"] != 21 or
            req["per_gpu_reserve_gib"] != 2 or req["cpu_threads"] != 8 or
            req["host_ram_peak_gib_estimate"] != 64 or req["host_ram_reserve_gib"] != 32 or
            req["disk_free_min_gib"] != 100 or req["disk_output_quota_gib"] != 2 or
            req["docker_slots"] != 0 or req["timeout_seconds"] != UNIT_LIMIT_SECONDS or
            req["timeout_stop_seconds"] != CLEANUP_BUDGET_SECONDS or
            manifest["internal_deadline_seconds"] != INTERNAL_DEADLINE_SECONDS or
            manifest["cleanup_budget_seconds"] != CLEANUP_BUDGET_SECONDS or
            manifest["accounting_reservation_seconds"] != 930 or
            req["artifact_root"] != str(MANIFEST.parent)):
        raise RuntimeError("Protocol manifest drift")
    return long_content()[1]


def reviewed(manifest: dict) -> None:
    if manifest["admission"] != "approved_after_independent_review":
        raise RuntimeError("Independent review gate pending")
    review = manifest.get("independent_review") or {}
    path = Path(review.get("artifact_path", ""))
    if (review.get("decision") != "approved" or not path.is_file() or
            not path.resolve().is_relative_to(ROOT / "openscience_workstation_lab/reports") or
            base.digest(path) != review.get("artifact_sha256") or
            "APPROVED_AGENTICFP8CHANNEL2" not in path.read_text()):
        raise RuntimeError("Independent review artifact missing or invalid")


def owned_lease() -> None:
    state = json.loads(base.STATE.read_text())
    matches = [x for x in state["active_lab_jobs"] if x["id"] == "AGENTICFP8CHANNEL2"]
    if (len(matches) != 1 or matches[0]["unit"] != UNIT or
            matches[0]["gpu_uuids"] != base.GPU_UUIDS or matches[0]["ports"] != [8032]):
        raise RuntimeError("Exact shared GRPO lease not active")
    for lease in state["active_lab_jobs"]:
        if lease["id"] != "AGENTICFP8CHANNEL2" and (
                set(lease["gpu_uuids"]) & set(base.GPU_UUIDS) or 8032 in lease["ports"]):
            raise RuntimeError("Shared lease conflict")


def snapshot() -> dict[str, str]:
    directory = MANIFEST.parent / "source_snapshot_v1"
    directory.mkdir()
    receipt = {}
    for source in (Path(__file__).resolve(), Path(base.__file__).resolve(), MANIFEST):
        data = source.read_bytes()
        target = directory / source.name
        with target.open("xb") as output:
            output.write(data)
        target.chmod(0o400)
        receipt[str(source)] = hashlib.sha256(data).hexdigest()
    (directory / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    return receipt


def cgroup_swap_path() -> Path:
    result = subprocess.run(["systemctl", "--user", "show", UNIT, "-p", "ControlGroup", "--value"],
                            text=True, capture_output=True, check=True)
    control_group = result.stdout.strip()
    if not control_group.startswith("/user.slice/"):
        raise RuntimeError("Owned unit cgroup unavailable")
    path = Path("/sys/fs/cgroup") / control_group.lstrip("/") / "memory.swap.current"
    if not path.is_file():
        raise RuntimeError("Owned unit swap counter unavailable")
    return path


def host_memory() -> dict:
    fields = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        key, _, value = line.partition(":")
        if key in ("MemAvailable", "SwapTotal", "SwapFree"):
            fields[key + "_kib"] = int(value.strip().split()[0])
    return fields


def monitor(process: subprocess.Popen, stop: threading.Event, fault: list[str],
            metrics: Path, log_path: Path, swap_path: Path, started: float) -> None:
    with metrics.open("x") as output:
        while not stop.is_set():
            try:
                rows = base.gpu_rows()
                swap_bytes = int(swap_path.read_text().strip())
                sample = {"utc": utc(), "elapsed_seconds": time.monotonic() - started,
                          "gpus": rows, "workers": base.worker_processes(),
                          "host": host_memory(), "unit_swap_bytes": swap_bytes}
                output.write(json.dumps(sample) + "\n")
                output.flush()
                if any(int(row["free_mib"]) < 2048 for row in rows):
                    raise RuntimeError("2 GiB GPU reserve breached")
                if swap_bytes:
                    raise RuntimeError("Owned unit swapped memory")
                with log_path.open("rb") as log:
                    log.seek(max(0, log.seek(0, 2) - 8192))
                    tail = log.read().lower()
                if b"out of memory" in tail or b"cuda oom" in tail:
                    raise RuntimeError("vLLM reported OOM")
            except BaseException as exc:
                fault.append(repr(exc))
                if process.poll() is None:
                    os.killpg(process.pid, signal.SIGTERM)
                break
            stop.wait(2)


def post(request: dict, timeout: float) -> dict:
    encoded = json.dumps(request, separators=(",", ":")).encode()
    call = urllib.request.Request("http://127.0.0.1:8032/v1/chat/completions", data=encoded,
                                  headers={"Content-Type": "application/json"})
    started = time.monotonic()
    start_utc = utc()
    def expired(_signum, _frame):
        raise TimeoutError("HTTP request hard deadline exceeded")
    previous = signal.signal(signal.SIGALRM, expired)
    signal.setitimer(signal.ITIMER_REAL, timeout)
    try:
        with urllib.request.urlopen(call, timeout=timeout) as response:
            result = json.load(response)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)
    return {"request_sha256": hashlib.sha256(encoded).hexdigest(),
            "request_bytes": len(encoded), "request_started_utc": start_utc,
            "response_ended_utc": utc(), "elapsed_seconds": time.monotonic() - started,
            "response": result}


def checked_case(name: str, payload: dict, timeout: float, result: dict) -> None:
    request = {"model": "agentic-27b-fp8-channel", **payload}
    request["return_token_ids"] = name != "long"
    result["cases"][name] = {"request_started_utc": utc(),
        "request_sha256": hashlib.sha256(json.dumps(request, separators=(",", ":")).encode()).hexdigest()}
    try:
        call = post(request, timeout)
    except BaseException as exc:
        result["cases"][name]["error"] = repr(exc)
        raise
    response = call.pop("response")
    choices = response.get("choices", [])
    if len(choices) != 1 or not isinstance(choices[0].get("message"), dict):
        result["cases"][name]["response"] = response
        raise RuntimeError(f"{name}: malformed OpenAI response")
    choice = choices[0]
    message = choice["message"]
    usage = response.get("usage") or {}
    call.update({"id": response.get("id"), "model": response.get("model"),
                 "usage": usage, "finish_reason": choice.get("finish_reason"),
                 "message": message})
    result["cases"][name] = call
    if name == "final" and (choice.get("finish_reason") != "stop" or
                            not isinstance(message.get("content"), str) or
                            not message["content"].strip()):
        raise RuntimeError("Final answer did not complete")
    if name == "tool":
        calls = message.get("tool_calls") or []
        # Installed vLLM 0.30 reports "stop" for a named tool_choice.
        if (choice.get("finish_reason") != "stop" or len(calls) != 1 or
                not isinstance(calls[0].get("id"), str) or not calls[0]["id"].strip() or
                calls[0].get("type") != "function" or
                calls[0].get("function", {}).get("name") != "noop" or
                json.loads(calls[0]["function"]["arguments"]) != {}):
            raise RuntimeError("No valid noop tool call")
    if name == "long" and (usage.get("prompt_tokens", 0) < 75000 or
                           usage.get("completion_tokens", 0) < 1):
        raise RuntimeError("Observed long prompt/generation threshold unmet")


def save(result: dict, *, create: bool) -> None:
    path = MANIFEST.parent / "probe_result.json"
    if create:
        with path.open("x") as output:
            json.dump(result, output, indent=2)
            output.write("\n")
    else:
        temp = path.with_suffix(".json.tmp")
        temp.write_text(json.dumps(result, indent=2) + "\n")
        os.replace(temp, path)


def execute(manifest: dict, raw_tokens: int) -> None:
    path = MANIFEST.parent / "probe_result.json"
    if path.exists():
        raise RuntimeError("This candidate ID already has a receipt; no retry")
    result = {"status": "prelaunch", "utc": utc(), "manifest_sha256": base.digest(MANIFEST),
              "model_revision": "2173ae2effcf4237ac75bb802ad150fba2e447f2",
              "source_sha256": PINNED_SOURCES, "cases": {},
              "long_raw_content_tokens": raw_tokens}
    process = None
    stop = threading.Event()
    thread = None
    started = time.monotonic()
    def on_term(_signum, _frame):
        raise RuntimeError("Owned unit received SIGTERM")
    previous = signal.signal(signal.SIGTERM, on_term)
    try:
        reviewed(manifest)
        result["source_snapshot_sha256"] = snapshot()
        lease_deadline = time.monotonic() + 30
        while True:
            try:
                owned_lease()
                break
            except RuntimeError:
                if time.monotonic() >= lease_deadline:
                    raise
                time.sleep(0.2)
        if any(int(row["free_mib"]) < 23 * 1024 for row in base.gpu_rows()):
            raise RuntimeError("Live GPU free below 21 GiB estimate plus 2 GiB reserve")
        swap_path = cgroup_swap_path()
        env = os.environ.copy()
        env.update({"CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": "2,3,4",
                    "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"})
        result["server_argv"] = SERVER_ARGS
        result["environment"] = {key: env[key] for key in ("CUDA_DEVICE_ORDER", "CUDA_VISIBLE_DEVICES",
                                                       "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")}
        log_path = MANIFEST.parent / "server.log"
        with log_path.open("x") as log:
            process = subprocess.Popen(SERVER_ARGS, cwd=ROOT, env=env, stdout=log,
                                       stderr=subprocess.STDOUT, start_new_session=True)
        result["server_pid"] = process.pid
        result["status"] = "running"
        save(result, create=True)
        fault = []
        thread = threading.Thread(target=monitor, args=(process, stop, fault,
            MANIFEST.parent / "telemetry.jsonl", log_path, swap_path, started), daemon=True)
        thread.start()
        while time.monotonic() - started < 300:
            if fault:
                raise RuntimeError(fault[0])
            if process.poll() is not None:
                raise RuntimeError(f"vLLM exited during readiness: {process.returncode}")
            try:
                models = base.http_json("http://127.0.0.1:8032/v1/models")
                if any(item.get("id") == "agentic-27b-fp8-channel" for item in models.get("data", [])):
                    result["readiness_seconds"] = time.monotonic() - started
                    break
            except (OSError, ValueError):
                pass
            time.sleep(1)
        else:
            raise TimeoutError("300-second server readiness deadline")
        cases = request_plan()
        for name in ("final", "tool", "long"):
            if fault:
                raise RuntimeError(fault[0])
            remaining = INTERNAL_DEADLINE_SECONDS - (time.monotonic() - started)
            if remaining <= 15:
                raise TimeoutError("840-second internal probe deadline")
            payload = dict(cases[name])
            if name == "long":
                content, _ = long_content()
                payload = {"messages": [{"role": "user", "content": content}],
                           "temperature": 0, "top_p": 1, "max_tokens": 16}
                result["long_content_sha256"] = hashlib.sha256(content.encode()).hexdigest()
                result["long_content_chars"] = len(content)
            checked_case(name, payload, min(remaining, 600 if name == "long" else 120), result)
            save(result, create=False)
        if fault:
            raise RuntimeError(fault[0])
        result["status"] = "protocol_pass"
    except BaseException as exc:
        result["status"] = "failed"
        result["error"] = repr(exc)
    finally:
        # Keep the unit alive long enough to terminate its own child even if
        # a receipt write or an external stop signal arrives during cleanup.
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        result["cleanup_state"] = "stopping"
        try:
            save(result, create=not path.exists())
        except BaseException as exc:
            result["status"] = "failed"
            result["receipt_error"] = repr(exc)
        stop.set()
        try:
            if process and process.poll() is None:
                try:
                    os.killpg(process.pid, signal.SIGTERM)
                    process.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait(timeout=4)
        except BaseException as exc:
            result["status"] = "failed"
            result["cleanup_error"] = repr(exc)
        try:
            if thread:
                thread.join(timeout=4)
        except BaseException as exc:
            result["status"] = "failed"
            result["cleanup_error"] = repr(exc)
        result["server_returncode"] = process.returncode if process else None
        result["elapsed_seconds"] = time.monotonic() - started
        result["cleanup_state"] = "stopped" if not thread or not thread.is_alive() else "monitor_thread_alive"
        if result["cleanup_state"] != "stopped":
            result["status"] = "failed"
        try:
            save(result, create=not path.exists())
        finally:
            signal.signal(signal.SIGTERM, previous)
    if result["status"] != "protocol_pass":
        raise RuntimeError(result.get("error", "Protocol probe failed during cleanup"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if args.dry_run == args.execute:
        parser.error("select exactly one mode")
    manifest = json.loads(MANIFEST.read_text())
    raw_tokens = validate(manifest)
    if args.execute:
        execute(manifest, raw_tokens)
    else:
        print(json.dumps({"admission": manifest["admission"], "unit": UNIT,
                          "lease_command": [sys.executable, str(ROOT / "grpo_workstation_lab/orchestration/lease_run.py"), str(MANIFEST)],
                          "server_argv": SERVER_ARGS, "request_plan": request_plan(),
                          "long_raw_content_tokens": raw_tokens,
                          "source_sha256": PINNED_SOURCES}, indent=2))


if __name__ == "__main__":
    main()
