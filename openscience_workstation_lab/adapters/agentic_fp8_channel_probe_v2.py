"""Reviewed-candidate 4090 FP8 load probe; dry-run is CPU-only."""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import agentic_fp8_channel_probe_v1 as base


ROOT = base.ROOT
MANIFEST = ROOT / "openscience_workstation_lab/experiments/AGENTICFP8CHANNEL1/manifest.json"
UNIT = "grpo-lab-agenticfp8channel1.service"
SERVER_ARGS = ["8031" if x == "8030" else x for x in base.SERVER_ARGS]
REQUEST = {**base.REQUEST, "return_token_ids": True}
PINNED_EXTRA = {
    "openscience_workstation_lab/adapters/agentic_fp8_channel_probe_v1.py":
        "108708164dc3c49fb02d60c73e39ba9ab2f53402abe3a600817b10465dc8c04b",
    "benchmarks/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/quantization/online/fp8.py":
        "9a85ec701ae187898af9c65a3ce17ad0c3d5d741e60eb8f8c61ef48b036ac4a6",
    "benchmarks/.venv/lib/python3.12/site-packages/vllm/model_executor/model_loader/base_loader.py":
        "5291c330c4ed5634a9ea1d535364c26162b60251aa2af03fd409b88c34d836e2",
    "benchmarks/.venv/lib/python3.12/site-packages/vllm/entrypoints/openai/chat_completion/protocol.py":
        "51fb06a943201ffdc0a0bbae44b79a996bdd6ae3373593a67666868d996451b2",
    "benchmarks/.venv/lib/python3.12/site-packages/vllm/entrypoints/openai/chat_completion/serving.py":
        "ea1f76074a9587c8054f54d30a6ba748b6a5fc4d90dd82c801504505c1da1f92",
}


def validate(manifest: dict) -> None:
    for relative, expected in {**base.PINNED, **PINNED_EXTRA}.items():
        if base.digest(ROOT / relative) != expected:
            raise RuntimeError(f"Source drift: {relative}")
    # Reuse the frozen metadata and 12-shard checks without accepting the old manifest.
    old = json.loads(base.MANIFEST.read_text())
    base.validate(old)
    req = manifest["resource_request"]
    if (manifest["id"] != "AGENTICFP8CHANNEL1" or
            (manifest["status"], manifest["admission"]) not in {
                ("candidate_pending_independent_review", "candidate_pending_independent_review"),
                ("approved_for_one_bounded_probe", "approved_after_independent_review")} or
            manifest["command"] != [sys.executable, str(Path(__file__).resolve()), "--execute"] or
            req["physical_gpu_indices"] != [2, 3, 4] or req["gpu_uuids"] != base.GPU_UUIDS or
            req["ports"] != [8031] or req["per_gpu_reserve_gib"] != 2 or
            req["per_gpu_peak_vram_gib_estimate"] != 21 or
            req["timeout_seconds"] != 900 or req["docker_slots"] != 0 or
            req["cpu_threads"] != 8 or req["host_ram_peak_gib_estimate"] != 64 or
            req["host_ram_reserve_gib"] != 32 or req["disk_free_min_gib"] != 100 or
            req["disk_output_quota_gib"] != 2 or
            req["artifact_root"] != str(MANIFEST.parent) or
            manifest["server_argv"] != SERVER_ARGS or manifest["request"] != REQUEST):
        raise RuntimeError("Candidate manifest drift")


def reviewed(manifest: dict) -> None:
    if manifest["admission"] != "approved_after_independent_review":
        raise RuntimeError("Independent review gate pending")
    review = manifest.get("independent_review") or {}
    path = Path(review.get("artifact_path", ""))
    if (review.get("decision") != "approved" or not path.is_file() or
            not path.resolve().is_relative_to(ROOT / "openscience_workstation_lab/reports") or
            base.digest(path) != review.get("artifact_sha256") or
            "APPROVED_AGENTICFP8CHANNEL1" not in path.read_text()):
        raise RuntimeError("Independent review artifact missing or invalid")


def owned_lease() -> None:
    state = json.loads(base.STATE.read_text())
    matches = [x for x in state["active_lab_jobs"] if x["id"] == "AGENTICFP8CHANNEL1"]
    if (len(matches) != 1 or matches[0]["unit"] != UNIT or
            matches[0]["gpu_uuids"] != base.GPU_UUIDS or matches[0]["ports"] != [8031]):
        raise RuntimeError("Exact shared GRPO lease not active")
    for lease in state["active_lab_jobs"]:
        if lease["id"] != "AGENTICFP8CHANNEL1" and (
                set(lease["gpu_uuids"]) & set(base.GPU_UUIDS) or 8031 in lease["ports"]):
            raise RuntimeError("Shared lease conflict")


def sample(metrics, elapsed: float) -> None:
    rows = base.gpu_rows()
    metrics.write(json.dumps({"elapsed_seconds": elapsed, "gpus": rows,
                              "worker_processes": base.worker_processes()}) + "\n")
    metrics.flush()
    if any(int(row["free_mib"]) < 2048 for row in rows):
        raise RuntimeError("2 GiB GPU reserve breached")


def snapshot_sources() -> dict[str, str]:
    """Capture the local import missed by the shared GRPO snapshot scanner."""
    snapshot = MANIFEST.parent / "source_snapshot_v2"
    snapshot.mkdir()  # An existing snapshot means this ID has already been used.
    sources = [Path(__file__).resolve(), Path(base.__file__).resolve(), MANIFEST]
    receipt = {}
    for source in sources:
        target = snapshot / source.name
        data = source.read_bytes()
        with target.open("xb") as output:
            output.write(data)
        target.chmod(0o400)
        receipt[str(source)] = base.digest(source)
    with (snapshot / "receipt.json").open("x") as output:
        json.dump(receipt, output, indent=2)
        output.write("\n")
    return receipt


def save_result(result: dict, *, create: bool) -> None:
    path = MANIFEST.parent / "probe_result.json"
    if create:
        with path.open("x") as output:
            json.dump(result, output, indent=2)
            output.write("\n")
    else:
        temp = path.with_suffix(".json.tmp")
        temp.write_text(json.dumps(result, indent=2) + "\n")
        os.replace(temp, path)


def _execute_inner(manifest: dict) -> None:
    reviewed(manifest)
    snapshot = snapshot_sources()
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
        raise RuntimeError("Live GPU free memory below 21 GiB estimate plus 2 GiB reserve")
    env = os.environ.copy()
    env.update({"CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": "2,3,4",
                "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"})
    artifact = MANIFEST.parent
    started = time.monotonic()
    result = {"server_argv": SERVER_ARGS, "request": REQUEST, "source_sha256":
              {**base.PINNED, **PINNED_EXTRA}, "model_revision":
              "2173ae2effcf4237ac75bb802ad150fba2e447f2",
              "source_snapshot_sha256": snapshot,
              "environment": {key: env[key] for key in ("CUDA_DEVICE_ORDER", "CUDA_VISIBLE_DEVICES",
                                                 "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")}}
    with (artifact / "server.log").open("a") as log, (artifact / "telemetry.jsonl").open("a") as metrics:
        process = subprocess.Popen(SERVER_ARGS, cwd=ROOT, env=env, stdout=log,
                                   stderr=subprocess.STDOUT, start_new_session=True)
        result["server_pid"] = process.pid
        try:
            result["status"] = "running"
            save_result(result, create=True)
            while time.monotonic() - started < 840:
                elapsed = time.monotonic() - started
                if process.poll() is not None:
                    raise RuntimeError(f"vLLM exited during startup: {process.returncode}")
                sample(metrics, elapsed)
                with (artifact / "server.log").open("rb") as current_log:
                    current_log.seek(max(0, current_log.seek(0, 2) - 8192))
                    tail = current_log.read().lower()
                if b"out of memory" in tail or b"cuda oom" in tail:
                    raise RuntimeError("vLLM reported OOM")
                try:
                    models = base.http_json("http://127.0.0.1:8031/v1/models")
                    if any(x.get("id") == REQUEST["model"] for x in models.get("data", [])):
                        result["readiness_seconds"] = elapsed
                        break
                except (OSError, ValueError):
                    pass
                time.sleep(2)
            else:
                raise RuntimeError("840-second readiness deadline")
            result["response"] = base.http_json("http://127.0.0.1:8031/v1/chat/completions", REQUEST)
            sample(metrics, time.monotonic() - started)
            if (len(result["response"].get("choices", [])) != 1 or
                    not isinstance(result["response"]["choices"][0].get("message"), dict)):
                raise RuntimeError("Malformed OpenAI response")
            result["status"] = "completed_short_probe"
        except BaseException as exc:
            result["status"] = "failed"
            result["error"] = repr(exc)
            raise
        finally:
            # Save an owned receipt before cleanup so an external unit stop
            # cannot erase the generation/telemetry outcome.
            result["cleanup_state"] = "stopping"
            try:
                save_result(result, create=False)
            finally:
                if process.poll() is None:
                    os.killpg(process.pid, signal.SIGTERM)
                    try:
                        process.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        os.killpg(process.pid, signal.SIGKILL)
                        process.wait(timeout=5)
            result["server_returncode"] = process.returncode
            result["elapsed_seconds"] = time.monotonic() - started
            result["cleanup_state"] = "stopped"
            save_result(result, create=False)


def execute(manifest: dict) -> None:
    path = MANIFEST.parent / "probe_result.json"
    if path.exists():
        raise RuntimeError("This candidate ID already has a probe receipt; no retry")
    def on_termination(_signum, _frame):
        raise RuntimeError("Owned systemd unit received SIGTERM")

    previous = signal.signal(signal.SIGTERM, on_termination)
    try:
        try:
            _execute_inner(manifest)
        except BaseException as exc:
            if path.exists():
                result = json.loads(path.read_text())
                result["status"] = "failed"
                result["cleanup_error"] = repr(exc)
                result["cleanup_state"] = "failed_or_interrupted"
                save_result(result, create=False)
            else:
                save_result({"status": "failed_before_or_during_launch", "error": repr(exc),
                             "utc": datetime.now(timezone.utc).isoformat(),
                             "manifest_sha256": base.digest(MANIFEST)}, create=True)
            raise
    finally:
        signal.signal(signal.SIGTERM, previous)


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
        print(json.dumps({"admission": manifest["admission"],
                          "lease_command": [sys.executable, str(ROOT / "grpo_workstation_lab/orchestration/lease_run.py"), str(MANIFEST)],
                          "unit": UNIT, "server_argv": SERVER_ARGS, "request": REQUEST,
                          "source_sha256": {**base.PINNED, **PINNED_EXTRA}}, indent=2))
    else:
        execute(manifest)


if __name__ == "__main__":
    main()
