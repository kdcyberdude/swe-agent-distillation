"""One parent-admitted Agentic FP8 automatic bash(command) protocol probe."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

from tokenizers import Tokenizer
import agentic_fp8_channel_diagnostic_v1 as previous


ROOT = previous.ROOT
MANIFEST = ROOT / "openscience_workstation_lab/configs/agentic_fp8_auto_bash_v1_proposal.json"
ARTIFACT = ROOT / "openscience_workstation_lab/experiments/AGENTICFP8AUTOBASH1"
UNIT = "grpo-lab-agenticfp8autobash1.service"
PORT = 8035
SERVER_ARGS = [str(PORT) if item == "8033" else item for item in previous.SERVER_ARGS]
SOURCE_PINS = {
    **previous.PINNED,
    "openscience_workstation_lab/adapters/agentic_fp8_channel_diagnostic_v1.py":
        "89cecb861e5a21eb191afe005023dd744797c568b65fac5dbeb1bf5e0b14aaab",
    "openscience_workstation_lab/cohorts_v1.json":
        "799fdb572502a548e08a87d7415342b51588f07a3fc646c26da345cf719315e9",
    "benchmarks/vendor/mini-swe-agent/src/minisweagent/models/utils/actions_toolcall.py":
        "47b666412e4f838508b50009cf34c7f63fe15e9e40affc257a17c0829896526f",
    "openscience_workstation_lab/adapters/agentic_fp8_named_bash_probe_v1.py":
        "af5d810a5eef995b0074dd5ef2374d66c246f598ca18f85f5488e4852910fc99",
    "models/agentic-27b/chat_template.jinja":
        "c3cf9e34abf4f9e36c2d72165aa9c132d3e2a725b6c2586aaa3a8af9d7a81041",
}
EXPECTED_TOOL = {"type": "function", "function": {"name": "bash",
    "description": "Execute a bash command", "parameters": {"type": "object",
    "properties": {"command": {"type": "string", "description": "The bash command to execute"}},
    "required": ["command"]}}}
PROMPT = "Use the bash tool to run pwd, then stop."


def request_plan() -> dict:
    return {"model": "agentic-27b-fp8-channel",
            "messages": [{"role": "user", "content": PROMPT}],
            "tools": [EXPECTED_TOOL],
            "tool_choice": "auto",
            "temperature": 0, "top_p": 1, "seed": 20260929, "max_tokens": 512,
            "return_token_ids": True}


def validate(manifest: dict) -> None:
    for relative, expected in SOURCE_PINS.items():
        if previous.prior.base.digest(ROOT / relative) != expected:
            raise RuntimeError(f"Source drift: {relative}")
    # The previous frozen validator checks local revision, architecture, all shard
    # metadata, installed vLLM sources and every first-24 baseline result hash.
    previous.prior.validate(json.loads(previous.prior.MANIFEST.read_text()))
    req = manifest["resource_request"]
    if (manifest["id"] != "AGENTICFP8AUTOBASH1" or
        (manifest["status"], manifest["admission"]) not in {
            ("candidate_pending_independent_review", "candidate_pending_independent_review"),
            ("approved_for_one_bounded_probe", "approved_after_independent_review")} or
        manifest["command"] != [sys.executable, str(Path(__file__).resolve()), "--execute"] or
        manifest["server_argv"] != SERVER_ARGS or manifest["request_plan"] != request_plan() or
        manifest["internal_deadline_seconds"] != 840 or
        manifest["accounting_reservation_seconds"] != 930 or
        req != {"artifact_root": str(ARTIFACT), "physical_gpu_indices": [2, 3, 4],
                "gpu_uuids": previous.prior.base.GPU_UUIDS, "ports": [PORT],
                "cpu_threads": 8, "host_ram_peak_gib_estimate": 64,
                "host_ram_reserve_gib": 32, "docker_slots": 0,
                "disk_free_min_gib": 100, "disk_output_quota_gib": 2,
                "per_gpu_peak_vram_gib_estimate": 21, "per_gpu_reserve_gib": 2,
                "timeout_seconds": 900, "timeout_stop_seconds": 20}):
        raise RuntimeError("Auto bash manifest drift")


def reviewed(manifest: dict) -> None:
    if manifest["admission"] != "approved_after_independent_review":
        raise RuntimeError("Independent auto bash review gate pending")
    review = manifest.get("independent_review") or {}
    path = Path(review.get("artifact_path", ""))
    if (review.get("decision") != "approved" or not path.is_file() or
        not path.resolve().is_relative_to(ROOT / "openscience_workstation_lab/reports") or
        previous.prior.base.digest(path) != review.get("artifact_sha256") or
        "APPROVED_AGENTICFP8AUTOBASH1" not in path.read_text()):
        raise RuntimeError("Independent review artifact missing or invalid")


def owned_lease() -> None:
    state = json.loads(previous.prior.base.STATE.read_text())
    matches = [x for x in state["active_lab_jobs"] if x["id"] == "AGENTICFP8AUTOBASH1"]
    if (len(matches) != 1 or matches[0]["unit"] != UNIT or
        matches[0]["gpu_uuids"] != previous.prior.base.GPU_UUIDS or
        matches[0]["ports"] != [PORT]):
        raise RuntimeError("Exact shared lease not active")
    for lease in state["active_lab_jobs"]:
        if lease["id"] != "AGENTICFP8AUTOBASH1" and (
            set(lease["gpu_uuids"]) & set(previous.prior.base.GPU_UUIDS) or PORT in lease["ports"]):
            raise RuntimeError("Shared lease conflict")


def assess(response: dict) -> dict:
    choices = response.get("choices") or []
    if len(choices) != 1:
        raise RuntimeError("Expected one response choice")
    choice = choices[0]
    ids = choice.get("token_ids")
    usage = response.get("usage") or {}
    if not isinstance(ids, list) or not ids or len(ids) > 512 or len(ids) != usage.get("completion_tokens"):
        raise RuntimeError("Raw completion IDs missing or inconsistent")
    raw = Tokenizer.from_file(str(ROOT / "models/agentic-27b/tokenizer.json")).decode(
        ids, skip_special_tokens=False)
    calls = (choice.get("message") or {}).get("tool_calls") or []
    receipt = {"response_id": response.get("id"), "finish_reason": choice.get("finish_reason"),
               "stop_reason": choice.get("stop_reason"), "completion_token_ids": ids,
               "raw_decoded": raw, "tool_calls": calls, "usage": usage}
    # A partial parser artifact, including the CHANNEL3 whitespace loop, must fail.
    match = re.search(r"<tool_call>\s{0,32}<function=bash>\s{0,32}"
                      r"<parameter=command>\s{0,32}pwd\s{0,32}</parameter>\s{0,32}"
                      r"</function>\s{0,32}</tool_call>", raw)
    suffix = raw[match.end():] if match else ""
    if (choice.get("finish_reason") != "stop" or not match or
        re.search(r"\s{33,}", raw) or
        not re.fullmatch(r"\s{0,32}(?:<\|im_end\|>)?\s{0,32}", suffix) or
        raw.count("<tool_call>") != 1 or raw.count("</tool_call>") != 1 or
        len(calls) != 1 or calls[0].get("type") != "function" or
        not isinstance(calls[0].get("id"), str) or not calls[0]["id"].strip() or
        calls[0].get("function", {}).get("name") != "bash" or
        json.loads(calls[0]["function"].get("arguments", "null")) != {"command": "pwd"}):
        raise RuntimeError("Raw and parsed auto bash(pwd) call did not close cleanly")
    return receipt


def save(result: dict) -> None:
    path = ARTIFACT / "probe_result.json"
    if path.exists():
        temp = path.with_suffix(".json.tmp")
        temp.write_text(json.dumps(result, indent=2) + "\n")
        os.replace(temp, path)
    else:
        with path.open("x") as output:
            json.dump(result, output, indent=2)
            output.write("\n")


def execute(manifest: dict) -> None:
    reviewed(manifest)
    ARTIFACT.mkdir(exist_ok=True)
    if (ARTIFACT / "probe_result.json").exists():
        raise RuntimeError("One-shot receipt already exists")
    result = {"status": "prelaunch", "manifest_sha256": previous.prior.base.digest(MANIFEST),
              "source_sha256": SOURCE_PINS, "started_utc": previous.prior.utc()}
    process = None
    monitor_thread = None
    stop = threading.Event()
    faults = []
    started = time.monotonic()
    old_term = signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(RuntimeError("SIGTERM")))
    try:
        deadline = time.monotonic() + 30
        while True:
            try:
                owned_lease()
                break
            except RuntimeError:
                if time.monotonic() >= deadline:
                    raise
                time.sleep(.2)
        if any(int(row["free_mib"]) < 23 * 1024 for row in previous.prior.base.gpu_rows()):
            raise RuntimeError("Selected GPU headroom below estimate plus reserve")
        cgroup = subprocess.run(["systemctl", "--user", "show", UNIT, "-p", "ControlGroup", "--value"],
                                text=True, capture_output=True, check=True).stdout.strip()
        swap_path = Path("/sys/fs/cgroup") / cgroup.lstrip("/") / "memory.swap.current"
        if not cgroup.startswith("/user.slice/") or not swap_path.is_file():
            raise RuntimeError("Owned unit swap counter unavailable")
        env = os.environ.copy()
        env.update({"CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": "2,3,4",
                    "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"})
        with (ARTIFACT / "server.log").open("x") as log:
            process = subprocess.Popen(SERVER_ARGS, cwd=ROOT, env=env, stdout=log,
                                       stderr=subprocess.STDOUT, start_new_session=True)
        result.update(status="running", server_pid=process.pid, server_argv=SERVER_ARGS)
        save(result)
        monitor_thread = threading.Thread(target=previous.prior.monitor,
            args=(process, stop, faults, ARTIFACT / "telemetry.jsonl", ARTIFACT / "server.log",
                  swap_path, started), daemon=True)
        monitor_thread.start()
        while time.monotonic() - started < 300:
            if faults or process.poll() is not None:
                raise RuntimeError("Server exited or resource monitor failed during readiness")
            try:
                models = previous.prior.base.http_json(f"http://127.0.0.1:{PORT}/v1/models")
                if any(x.get("id") == "agentic-27b-fp8-channel" for x in models.get("data", [])):
                    break
            except (OSError, ValueError):
                pass
            time.sleep(1)
        else:
            raise TimeoutError("300-second readiness deadline")
        if faults or int(swap_path.read_text().strip()) or any(
                int(x["free_mib"]) < 2048 for x in previous.prior.base.gpu_rows()):
            raise RuntimeError("Resource gate failed before auto bash request")
        remaining = 840 - (time.monotonic() - started)
        if remaining < 15:
            raise TimeoutError("Internal deadline exhausted")
        request = request_plan()
        # Save exact bytes, response, raw generated IDs, and finish reason.
        encoded = json.dumps(request, separators=(",", ":")).encode()
        with (ARTIFACT / "tool_request.json").open("xb") as output:
            output.write(encoded)
        result["request_sha256"] = hashlib.sha256(encoded).hexdigest()
        save(result)
        response = send_request(encoded, min(remaining, 120))
        with (ARTIFACT / "tool_response.json").open("xb") as output:
            output.write(response)
        result["response_sha256"] = hashlib.sha256(response).hexdigest()
        parsed = json.loads(response)
        result["raw_evidence"] = extract_evidence(parsed)
        save(result)
        assess(parsed)
        if faults or process.poll() is not None or int(swap_path.read_text().strip()):
            raise RuntimeError("Resource or server gate failed after request")
        result["status"] = "auto_bash_pass"
    except BaseException as exc:
        result.update(status="failed", error=repr(exc))
    finally:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        stop.set()
        try:
            if process and process.poll() is None:
                try:
                    os.killpg(process.pid, signal.SIGTERM)
                    process.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait(timeout=4)
            if monitor_thread:
                monitor_thread.join(timeout=4)
            result["cleanup_state"] = "stopped" if not monitor_thread or not monitor_thread.is_alive() else "monitor_alive"
            if result["cleanup_state"] != "stopped":
                result["status"] = "failed"
        except BaseException as exc:
            result.update(status="failed", cleanup_error=repr(exc), cleanup_state="unresolved")
        result["elapsed_seconds"] = time.monotonic() - started
        save(result)
        signal.signal(signal.SIGTERM, old_term)
    if result["status"] != "auto_bash_pass":
        raise RuntimeError(result.get("error", "Probe failed during cleanup"))


def send_request(encoded: bytes, timeout: float) -> bytes:
    import urllib.request
    call = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions",
                                  data=encoded, headers={"Content-Type": "application/json"})
    def expired(*_):
        raise TimeoutError("Auto bash HTTP hard deadline exceeded")
    old = signal.signal(signal.SIGALRM, expired)
    signal.setitimer(signal.ITIMER_REAL, timeout)
    try:
        with urllib.request.urlopen(call, timeout=timeout) as response:
            raw = response.read(10_000_001)
        if len(raw) > 10_000_000:
            raise RuntimeError("Response exceeds 10 MB receipt bound")
        return raw
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old)


def extract_evidence(response: dict) -> dict:
    choice = (response.get("choices") or [{}])[0]
    ids = choice.get("token_ids")
    raw = (Tokenizer.from_file(str(ROOT / "models/agentic-27b/tokenizer.json"))
           .decode(ids, skip_special_tokens=False) if isinstance(ids, list) else None)
    return {"response_id": response.get("id"), "finish_reason": choice.get("finish_reason"),
            "stop_reason": choice.get("stop_reason"), "completion_token_ids": ids,
            "raw_decoded": raw, "tool_calls": (choice.get("message") or {}).get("tool_calls"),
            "usage": response.get("usage")}


def main() -> None:
    parser = argparse.ArgumentParser()
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--dry-run", action="store_true")
    modes.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    manifest = json.loads(MANIFEST.read_text())
    validate(manifest)
    if args.execute:
        execute(manifest)
    else:
        print(json.dumps({"admission": manifest["admission"], "unit": UNIT,
            "lease_command": [sys.executable, str(ROOT / "grpo_workstation_lab/orchestration/lease_run.py"), str(MANIFEST)],
            "server_argv": SERVER_ARGS, "request_plan": request_plan(), "source_sha256": SOURCE_PINS}, indent=2))


if __name__ == "__main__":
    main()
