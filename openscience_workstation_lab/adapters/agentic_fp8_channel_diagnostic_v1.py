"""One bounded 75k-prefill then named-tool diagnostic on Agentic FP8 PP3."""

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
from pathlib import Path

import agentic_fp8_channel_protocol_v1 as prior


ROOT = prior.ROOT
MANIFEST = ROOT / "openscience_workstation_lab/experiments/AGENTICFP8CHANNEL3/manifest.json"
UNIT = "grpo-lab-agenticfp8channel3.service"
SERVER_ARGS = ["8033" if item == "8032" else item for item in prior.SERVER_ARGS]
PINNED = {**prior.PINNED_SOURCES,
    "openscience_workstation_lab/adapters/agentic_fp8_channel_protocol_v1.py":
        "cd9c964ad51cf468b2f5150743fb15d5a99c8b061606081d17d3f3a734b01f93",
    "openscience_workstation_lab/reports/agentic_fp8_channel2_independent_terminal_review_v1.md":
        "d44de6dc40cbc7d672f55cbcefacd6bddef9205dfea85338a1e8e916800ad1a6"}


def request_plan() -> dict:
    return {
        "long": {"prefix": prior.LONG_PREFIX, "block": prior.LONG_BLOCK,
                 "repetitions": prior.REPETITIONS, "suffix": prior.LONG_SUFFIX,
                 "temperature": 0, "top_p": 1, "max_tokens": 16,
                 "minimum_observed_prompt_tokens": 75000, "return_token_ids": True},
        "tool": {"messages": [{"role": "user", "content": prior.TOOL_MESSAGE}],
                 "tools": [prior.TOOL],
                 "tool_choice": {"type": "function", "function": {"name": "noop"}},
                 "temperature": 0, "top_p": 1, "max_tokens": 512,
                 "return_token_ids": True},
    }


def validate(manifest: dict) -> int:
    for relative, expected in PINNED.items():
        if prior.base.digest(ROOT / relative) != expected:
            raise RuntimeError(f"Source drift: {relative}")
    raw_tokens = prior.validate(json.loads(prior.MANIFEST.read_text()))
    req = manifest["resource_request"]
    if (manifest["id"] != "AGENTICFP8CHANNEL3" or
            (manifest["status"], manifest["admission"]) not in {
                ("candidate_pending_independent_review", "candidate_pending_independent_review"),
                ("approved_for_one_bounded_probe", "approved_after_independent_review")} or
            manifest["command"] != [sys.executable, str(Path(__file__).resolve()), "--execute"] or
            manifest["server_argv"] != SERVER_ARGS or manifest["request_plan"] != request_plan() or
            manifest["internal_deadline_seconds"] != 840 or
            manifest["cleanup_budget_seconds"] != 20 or
            manifest["accounting_reservation_seconds"] != 930 or
            req["physical_gpu_indices"] != [2, 3, 4] or
            req["gpu_uuids"] != prior.base.GPU_UUIDS or req["ports"] != [8033] or
            req["per_gpu_peak_vram_gib_estimate"] != 21 or req["per_gpu_reserve_gib"] != 2 or
            req["cpu_threads"] != 8 or req["host_ram_peak_gib_estimate"] != 64 or
            req["host_ram_reserve_gib"] != 32 or req["disk_free_min_gib"] != 100 or
            req["disk_output_quota_gib"] != 2 or req["docker_slots"] != 0 or
            req["timeout_seconds"] != 900 or req["timeout_stop_seconds"] != 20 or
            req["artifact_root"] != str(MANIFEST.parent)):
        raise RuntimeError("Diagnostic manifest drift")
    return raw_tokens


def reviewed(manifest: dict) -> None:
    if manifest["admission"] != "approved_after_independent_review":
        raise RuntimeError("Independent review gate pending")
    review = manifest.get("independent_review") or {}
    path = Path(review.get("artifact_path", ""))
    if (review.get("decision") != "approved" or not path.is_file() or
            not path.resolve().is_relative_to(ROOT / "openscience_workstation_lab/reports") or
            prior.base.digest(path) != review.get("artifact_sha256") or
            "APPROVED_AGENTICFP8CHANNEL3" not in path.read_text()):
        raise RuntimeError("Independent review artifact missing or invalid")


def owned_lease() -> None:
    state = json.loads(prior.base.STATE.read_text())
    matches = [x for x in state["active_lab_jobs"] if x["id"] == "AGENTICFP8CHANNEL3"]
    if (len(matches) != 1 or matches[0]["unit"] != UNIT or
            matches[0]["gpu_uuids"] != prior.base.GPU_UUIDS or matches[0]["ports"] != [8033]):
        raise RuntimeError("Exact shared GRPO lease not active")
    for lease in state["active_lab_jobs"]:
        if lease["id"] != "AGENTICFP8CHANNEL3" and (
                set(lease["gpu_uuids"]) & set(prior.base.GPU_UUIDS) or 8033 in lease["ports"]):
            raise RuntimeError("Shared lease conflict")


def cgroup_swap_path() -> Path:
    output = subprocess.run(["systemctl", "--user", "show", UNIT, "-p", "ControlGroup", "--value"],
                            text=True, capture_output=True, check=True).stdout.strip()
    if not output.startswith("/user.slice/"):
        raise RuntimeError("Owned unit cgroup unavailable")
    path = Path("/sys/fs/cgroup") / output.lstrip("/") / "memory.swap.current"
    if not path.is_file():
        raise RuntimeError("Owned unit swap counter unavailable")
    return path


def snapshot() -> dict[str, str]:
    directory = MANIFEST.parent / "source_snapshot_v1"
    directory.mkdir()
    receipt = {}
    for source in (Path(__file__).resolve(), Path(prior.__file__).resolve(),
                   Path(prior.base.__file__).resolve(), MANIFEST):
        data = source.read_bytes()
        target = directory / source.name
        with target.open("xb") as output:
            output.write(data)
        target.chmod(0o400)
        receipt[str(source)] = hashlib.sha256(data).hexdigest()
    (directory / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    return receipt


def send_case(name: str, request: dict, timeout: float, result: dict) -> dict:
    """Save exact request/response bytes, including long prompt and tool token IDs."""
    artifact = MANIFEST.parent
    encoded = json.dumps(request, separators=(",", ":")).encode()
    request_path = artifact / f"{name}_request.json"
    with request_path.open("xb") as output:
        output.write(encoded)
    call = urllib.request.Request("http://127.0.0.1:8033/v1/chat/completions", data=encoded,
                                  headers={"Content-Type": "application/json"})
    record = {"request_path": str(request_path), "request_sha256": hashlib.sha256(encoded).hexdigest(),
              "request_bytes": len(encoded), "started_utc": prior.utc()}
    result["cases"][name] = record
    started = time.monotonic()
    def expired(_signum, _frame):
        raise TimeoutError(f"{name} HTTP hard deadline exceeded")
    previous = signal.signal(signal.SIGALRM, expired)
    signal.setitimer(signal.ITIMER_REAL, timeout)
    try:
        with urllib.request.urlopen(call, timeout=timeout) as response:
            raw = response.read(10_000_001)
        if len(raw) > 10_000_000:
            raise RuntimeError("Response exceeds 10 MB receipt bound")
        response_path = artifact / f"{name}_response.json"
        with response_path.open("xb") as output:
            output.write(raw)
        record.update({"response_path": str(response_path),
                       "response_sha256": hashlib.sha256(raw).hexdigest(),
                       "response_bytes": len(raw), "ended_utc": prior.utc(),
                       "elapsed_seconds": time.monotonic() - started})
        return json.loads(raw)
    except BaseException as exc:
        record["error"] = repr(exc)
        record["ended_utc"] = prior.utc()
        record["elapsed_seconds"] = time.monotonic() - started
        raise
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


def assess_long(response: dict, result: dict) -> None:
    usage = response.get("usage") or {}
    choices = response.get("choices") or []
    prompt_ids = response.get("prompt_token_ids")
    if len(choices) != 1:
        raise RuntimeError("Long response has no unique choice")
    result["cases"]["long"].update({"id": response.get("id"), "usage": usage,
        "finish_reason": choices[0].get("finish_reason"), "stop_reason": choices[0].get("stop_reason"),
        "prompt_token_ids_count": len(prompt_ids) if isinstance(prompt_ids, list) else None,
        "completion_token_ids_count": len(choices[0].get("token_ids") or [])})
    if (usage.get("prompt_tokens", 0) < 75000 or usage.get("completion_tokens", 0) < 1 or
            not isinstance(prompt_ids, list) or len(prompt_ids) != usage["prompt_tokens"]):
        raise RuntimeError("Observed 75k prompt/output IDs or usage threshold unmet")


def assess_tool(response: dict, result: dict) -> None:
    choices = response.get("choices") or []
    if len(choices) != 1:
        raise RuntimeError("Tool response has no unique choice")
    choice = choices[0]
    message = choice.get("message") or {}
    calls = message.get("tool_calls") or []
    ids = choice.get("token_ids")
    usage = response.get("usage") or {}
    result["cases"]["tool"].update({"id": response.get("id"), "usage": usage,
        "finish_reason": choice.get("finish_reason"), "stop_reason": choice.get("stop_reason"),
        "tool_calls": calls, "completion_token_ids_count": len(ids) if isinstance(ids, list) else None})
    if (not isinstance(ids, list) or len(ids) != usage.get("completion_tokens") or
            choice.get("finish_reason") != "stop" or len(calls) != 1 or
            not isinstance(calls[0].get("id"), str) or not calls[0]["id"].strip() or
            calls[0].get("type") != "function" or
            calls[0].get("function", {}).get("name") != "noop" or
            json.loads(calls[0]["function"]["arguments"]) != {}):
        raise RuntimeError("Named noop continuation did not complete cleanly")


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
        raise RuntimeError("Candidate ID already has receipt; no retry")
    result = {"status": "prelaunch", "utc": prior.utc(), "manifest_sha256": prior.base.digest(MANIFEST),
              "model_revision": "2173ae2effcf4237ac75bb802ad150fba2e447f2",
              "source_sha256": PINNED, "long_raw_content_tokens": raw_tokens, "cases": {}}
    process = None
    thread = None
    stop = threading.Event()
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
        if any(int(row["free_mib"]) < 23 * 1024 for row in prior.base.gpu_rows()):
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
        thread = threading.Thread(target=prior.monitor, args=(process, stop, fault,
            MANIFEST.parent / "telemetry.jsonl", log_path, swap_path, started), daemon=True)
        thread.start()
        while time.monotonic() - started < 300:
            if fault:
                raise RuntimeError(fault[0])
            if process.poll() is not None:
                raise RuntimeError(f"vLLM exited during readiness: {process.returncode}")
            try:
                models = prior.base.http_json("http://127.0.0.1:8033/v1/models")
                if any(item.get("id") == "agentic-27b-fp8-channel" for item in models.get("data", [])):
                    result["readiness_seconds"] = time.monotonic() - started
                    break
            except (OSError, ValueError):
                pass
            time.sleep(1)
        else:
            raise TimeoutError("300-second server readiness deadline")
        content, _ = prior.long_content()
        long_request = {"model": "agentic-27b-fp8-channel",
            "messages": [{"role": "user", "content": content}],
            "temperature": 0, "top_p": 1, "max_tokens": 16, "return_token_ids": True}
        remaining = 840 - (time.monotonic() - started)
        if remaining <= 15:
            raise TimeoutError("840-second internal deadline before long request")
        long_response = send_case("long", long_request, min(remaining, 600), result)
        assess_long(long_response, result)
        save(result, create=False)
        if (fault or process.poll() is not None or
                any(int(row["free_mib"]) < 2048 for row in prior.base.gpu_rows()) or
                int(swap_path.read_text().strip()) != 0):
            raise RuntimeError("Resource gate failed before tool continuation")
        tool_request = {"model": "agentic-27b-fp8-channel", **request_plan()["tool"]}
        remaining = 840 - (time.monotonic() - started)
        if remaining <= 15:
            raise TimeoutError("840-second internal deadline before tool request")
        tool_response = send_case("tool", tool_request, min(remaining, 120), result)
        assess_tool(tool_response, result)
        if fault:
            raise RuntimeError(fault[0])
        result["status"] = "diagnostic_pass"
    except BaseException as exc:
        result["status"] = "failed"
        result["error"] = repr(exc)
    finally:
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
    if result["status"] != "diagnostic_pass":
        raise RuntimeError(result.get("error", "Diagnostic failed during cleanup"))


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
            "long_raw_content_tokens": raw_tokens, "source_sha256": PINNED}, indent=2))


if __name__ == "__main__":
    main()
