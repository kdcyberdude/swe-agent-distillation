"""Prepare one bounded mini-swe-agent reset and optionally hold its container.

No model call or verifier is run. Scheduler use requires ``--hold``; one-shot
mode is a manual diagnostic that leaves its cleanup command to the operator.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import threading
import time


ROOT = Path(__file__).resolve().parents[2]
LAB = ROOT / "grpo_workstation_lab"
CONTRACT = LAB / "configs/action_parity_contract_v3.json"
CONTRACT_SHA256 = "1cc160e353b3ce8c11d041deb7233940037a7174f2fc1de5b4c82c33dfa82bb3"
INDEX = ROOT / "benchmarks/task_ids.json"
RUNNER_PATH = ROOT / "benchmarks/run_one.py"
MINI_SRC = ROOT / "benchmarks/vendor/mini-swe-agent/src"
CONTAINER_TTL_SECONDS = 1800
MAX_HOLD_SECONDS = 1700
sys.path.insert(0, str(MINI_SRC))
from minisweagent.environments.docker import DockerEnvironment  # noqa: E402

spec = importlib.util.spec_from_file_location("observed_reset_runner", RUNNER_PATH)
RUNNER = importlib.util.module_from_spec(spec)
spec.loader.exec_module(RUNNER)


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def save(path: Path, value: dict) -> None:
    with path.open("x") as stream:
        json.dump(value, stream, indent=2)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def selected_case(case_id: str, seed: int) -> dict:
    if sha(CONTRACT) != CONTRACT_SHA256:
        raise ValueError("active v3 contract SHA256 differs")
    contract = json.loads(CONTRACT.read_text())
    if contract.get("schema_version") != 3:
        raise ValueError("unexpected source contract")
    rows = [row for row in contract["fixed_case_selection"]["cases"]
            if row["case_id"] == case_id]
    if len(rows) != 1 or rows[0]["seed"] != seed:
        raise ValueError("case ID or fixed seed differs")
    row = rows[0]
    if (row["task_number"] not in (5, 6) or
            json.loads(INDEX.read_text())[row["task_number"] - 1] != row["instance_id"]):
        raise ValueError("canonical task index differs")
    return row


def checked_policy(condition: str, adapter_sha256: str | None) -> None:
    if condition == "zero_adapter" and adapter_sha256 is None:
        return
    if (condition == "nonzero_rank32_qv" and isinstance(adapter_sha256, str) and
            re.fullmatch(r"[0-9a-f]{64}", adapter_sha256)):
        return
    raise ValueError("policy condition and frozen adapter SHA256 differ")


def checked_command(argv: list[str]) -> list[str]:
    required = ("--rm", "--network=none", "--memory=8g", "--cpus=2",
                "--pids-limit=256", "--ulimit", "fsize=1073741824:1073741824")
    if any(item not in argv for item in required):
        raise ValueError("bounded Docker arguments missing")
    return argv


def docker_inspect(container_id: str, image_id: str) -> dict:
    result = subprocess.run(["docker", "inspect", container_id], check=True,
                            capture_output=True, text=True, timeout=30)
    rows = json.loads(result.stdout)
    if not isinstance(rows, list) or len(rows) != 1:
        raise ValueError("Docker inspect did not identify one container")
    row = rows[0]
    if (row.get("Id") != container_id or row.get("Image") != image_id or
            row.get("State", {}).get("Running") is not True or
            row.get("Config", {}).get("Image") != RUNNER.IMAGE or
            not isinstance(row.get("Name"), str) or not row["Name"].startswith("/")):
        raise ValueError("new container identity or running state differs")
    return {"container_id": container_id, "image_id": image_id,
            "image_tag": RUNNER.IMAGE, "created_utc": row.get("Created"),
            "container_name": row["Name"].lstrip("/"), "running": True}


def prepare(*, case_id: str, seed: int, policy_condition: str,
            policy_version: str, adapter_sha256: str | None,
            output_dir: Path, hold_mode: bool = False,
            stop_requested: threading.Event | None = None) -> dict:
    case = selected_case(case_id, seed)
    checked_policy(policy_condition, adapter_sha256)
    if not policy_version or not policy_version.strip():
        raise ValueError("nonempty policy version required")
    # Reserve output before any workspace or container side effect. No retry can
    # silently reuse an existing workspace, container, or previous receipt.
    output_dir.mkdir(parents=True, exist_ok=False)
    started = utc_now()
    environment = None
    container_id = None
    stage = "load_task"
    try:
        task = RUNNER.load_task(case["instance_id"])
        if stop_requested is not None and stop_requested.is_set():
            raise RuntimeError("reset stopped before workspace creation")
        snapshot = ROOT / "data/snapshots" / f"{case['instance_id']}.tgz"
        snapshot_sha = sha(snapshot)
        stage = "start_workspace"
        workspace = RUNNER.start_workspace(task, output_dir)
        snapshot_head_result = RUNNER.command(["git", "rev-parse", "HEAD"], cwd=workspace)
        if (snapshot_head_result.returncode or
                not re.fullmatch(r"[0-9a-f]{40}", snapshot_head_result.stdout.strip())):
            raise ValueError("snapshot Git HEAD missing")
        stage = "bounded_docker_start"
        argv = checked_command(RUNNER.docker_args(workspace, network="none"))
        image_result = subprocess.run(["docker", "image", "inspect", RUNNER.IMAGE,
                                       "--format", "{{.Id}}"], check=True,
                                      capture_output=True, text=True, timeout=30)
        image_id = image_result.stdout.strip()
        if not image_id.startswith("sha256:"):
            raise ValueError("Docker image ID missing")
        environment = DockerEnvironment(image=RUNNER.IMAGE, executable="docker",
                                        cwd="/workspace", run_args=argv,
                                        timeout=86400, container_timeout=str(CONTAINER_TTL_SECONDS),
                                        interpreter=["bash", "-c"])
        container_id = environment.container_id
        if not isinstance(container_id, str) or not re.fullmatch(r"[0-9a-f]{64}", container_id):
            raise ValueError("new Docker container ID missing")
        if stop_requested is not None and stop_requested.is_set():
            raise RuntimeError("reset stopped after container creation")
        docker_identity = docker_inspect(container_id, image_id)
        stage = "bootstrap"
        setup_log = output_dir / "sandbox_setup.log"
        command_returncodes = []
        original_command = RUNNER.command
        def tracking_command(args, **kwargs):
            result = original_command(args, **kwargs)
            command_returncodes.append(result.returncode)
            return result
        RUNNER.command = tracking_command
        try:
            RUNNER.bootstrap(container_id, task["repo"], setup_log,
                             created_at=task["created_at"])
        finally:
            RUNNER.command = original_command
        if not command_returncodes or any(code != 0 for code in command_returncodes):
            raise ValueError("bootstrap command exit status missing or nonzero")
        if stop_requested is not None and stop_requested.is_set():
            raise RuntimeError("reset stopped during bootstrap")
        if not setup_log.is_file():
            raise ValueError("successful bootstrap has no setup log")
        post_head = RUNNER.command(["git", "rev-parse", "HEAD"], cwd=workspace)
        container_head = RUNNER.command(["docker", "exec", "-w", "/workspace",
                                         container_id, "git", "rev-parse", "HEAD"])
        if (post_head.returncode or container_head.returncode or
                not re.fullmatch(r"[0-9a-f]{40}", post_head.stdout.strip()) or
                post_head.stdout.strip() != container_head.stdout.strip()):
            raise ValueError("post-bootstrap workspace/container Git HEAD differs")
        docker_inspect(container_id, image_id)
        stage = "save_receipt"
        receipt = {"schema_version": 1, "status": "clean_reset_observed",
                   "contract_sha256": CONTRACT_SHA256,
                   "provenance_stage": "preliminary_reset_before_first_request",
                   "lifecycle_mode": "held_scheduler" if hold_mode else "manual_diagnostic",
                   "external_lease_verification": "pending",
                   "case_id": case_id, "task_number": case["task_number"],
                   "instance_id": case["instance_id"], "seed": seed,
                   "fixed_seed": seed,
                   "policy_condition": policy_condition, "policy_version": policy_version,
                   "adapter_sha256": adapter_sha256, "started_utc": started,
                   "completed_utc": utc_now(), "snapshot_path": str(snapshot),
                   "snapshot_sha256": snapshot_sha, "workspace_path": str(workspace),
                   "snapshot_git_head": snapshot_head_result.stdout.strip(),
                   "workspace_git_head": post_head.stdout.strip(),
                   "container_git_head": container_head.stdout.strip(),
                   "docker_arguments": argv, "docker": docker_identity,
                   "container_id": container_id, "image_id": image_id,
                   "docker_argv": ["docker", "run", "-d", "--name",
                                   docker_identity["container_name"], "-w", "/workspace",
                                   *argv, RUNNER.IMAGE, "sleep", str(CONTAINER_TTL_SECONDS)],
                   "container_ttl_seconds": CONTAINER_TTL_SECONDS,
                   "holder_max_seconds": MAX_HOLD_SECONDS,
                   "setup_log_path": str(setup_log), "setup_log_sha256": sha(setup_log),
                   "setup_status": "completed", "setup_exit_status": 0,
                   "bootstrap_command_returncodes": command_returncodes,
                   "actor_call_count": 0,
                   "cleanup_command": ["docker", "rm", "-f", container_id],
                   "source_sha256": {str(RUNNER_PATH.relative_to(ROOT)): sha(RUNNER_PATH),
                                     str(CONTRACT.relative_to(ROOT)): sha(CONTRACT)}}
        # DockerEnvironment.__del__ otherwise stops the just-prepared container.
        # The parent owns cleanup after the actor/tool sequence.
        environment.container_id = None
        save(output_dir / "reset_receipt.json", receipt)
        return receipt
    except Exception as error:
        failure = {"status": "failed", "case_id": case_id, "started_utc": started,
                   "failed_utc": utc_now(), "error_type": type(error).__name__,
                   "failure_stage": stage, "container_id": container_id,
                   "cleanup_command": (["docker", "rm", "-f", container_id]
                                       if container_id is not None else None)}
        if container_id is not None:
            try:
                cleanup = subprocess.run(["docker", "rm", "-f", container_id],
                                         capture_output=True, text=True, timeout=90)
                failure["cleanup_returncode"] = cleanup.returncode
            except Exception as cleanup_error:
                failure["cleanup_error"] = repr(cleanup_error)
        if environment is not None:
            environment.container_id = None
        save(output_dir / "failure.json", failure)
        raise


def hold(receipt: dict, output_dir: Path, seconds: int,
         stop_requested: threading.Event | None = None) -> dict:
    """Hold a scheduler lease while the selected reset remains live; always remove it."""
    if (receipt.get("lifecycle_mode") != "held_scheduler" or
            receipt.get("container_ttl_seconds") != CONTAINER_TTL_SECONDS or
            receipt.get("holder_max_seconds") != MAX_HOLD_SECONDS or
            type(seconds) is not int or not 1 <= seconds <= MAX_HOLD_SECONDS):
        raise ValueError("held scheduler receipt and 1..1700 seconds required")
    container_id = receipt["docker"]["container_id"]
    image_id = receipt["docker"]["image_id"]
    stopped = stop_requested if stop_requested is not None else threading.Event()
    old_term = signal.getsignal(signal.SIGTERM)
    old_int = signal.getsignal(signal.SIGINT)

    def stop_handler(_number, _frame):
        stopped.set()

    signal.signal(signal.SIGTERM, stop_handler)
    signal.signal(signal.SIGINT, stop_handler)
    reason = "unknown"
    inspect_error = None
    try:
        started_utc = datetime.fromisoformat(receipt["started_utc"])
        if started_utc.tzinfo is None:
            raise ValueError("reset start time must include UTC offset")
        elapsed = (datetime.now(timezone.utc) - started_utc).total_seconds()
        deadline = time.monotonic() + min(seconds, max(0.0, MAX_HOLD_SECONDS - elapsed))
        while True:
            docker_inspect(container_id, image_id)
            if stopped.is_set():
                reason = "signal"
                break
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                reason = "timeout"
                break
            stopped.wait(min(2.0, remaining))
    except Exception as error:
        reason = "container_liveness_failed"
        inspect_error = type(error).__name__
    finally:
        cleanup_error = None
        cleanup_returncode = None
        removed = False
        try:
            cleanup = subprocess.run(["docker", "rm", "-f", container_id],
                                     capture_output=True, text=True, timeout=90)
            cleanup_returncode = cleanup.returncode
            probe = subprocess.run(["docker", "inspect", container_id],
                                   capture_output=True, text=True, timeout=30)
            removed = cleanup.returncode == 0 and probe.returncode != 0
        except Exception as error:
            cleanup_error = type(error).__name__
        outcome = {"schema_version": 1, "status": "removed" if removed else "cleanup_failed",
                   "reason": reason, "ended_utc": utc_now(), "container_id": container_id,
                   "cleanup_command": ["docker", "rm", "-f", container_id],
                   "cleanup_returncode": cleanup_returncode,
                   "container_absent_after_cleanup": removed,
                   "inspect_error_type": inspect_error, "cleanup_error_type": cleanup_error}
        try:
            save(output_dir / "hold_outcome.json", outcome)
        finally:
            signal.signal(signal.SIGTERM, old_term)
            signal.signal(signal.SIGINT, old_int)
    if not removed:
        raise RuntimeError("held container cleanup failed; inspect hold_outcome.json")
    if reason == "container_liveness_failed":
        raise RuntimeError("held container lost liveness; inspect hold_outcome.json")
    return outcome


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case-id", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--policy-condition", choices=("zero_adapter", "nonzero_rank32_qv"), required=True)
    parser.add_argument("--policy-version", required=True)
    parser.add_argument("--adapter-sha256")
    parser.add_argument("--output-dir", required=True, type=Path)
    lifecycle = parser.add_mutually_exclusive_group(required=True)
    lifecycle.add_argument("--hold", action="store_true",
                           help="required for scheduler use; blocks until signal or timeout and cleans up")
    lifecycle.add_argument("--manual-diagnostic", action="store_true",
                           help="one-shot manual mode; operator owns the printed cleanup command")
    parser.add_argument("--hold-seconds", type=int, default=MAX_HOLD_SECONDS)
    args = parser.parse_args()
    if not 1 <= args.hold_seconds <= MAX_HOLD_SECONDS:
        parser.error("--hold-seconds must be 1..1700")
    stop_requested = threading.Event() if args.hold else None
    old_term = signal.getsignal(signal.SIGTERM)
    old_int = signal.getsignal(signal.SIGINT)
    if stop_requested is not None:
        def request_stop(_number, _frame):
            stop_requested.set()
        signal.signal(signal.SIGTERM, request_stop)
        signal.signal(signal.SIGINT, request_stop)
    try:
        receipt = prepare(case_id=args.case_id, seed=args.seed,
                          policy_condition=args.policy_condition,
                          policy_version=args.policy_version,
                          adapter_sha256=args.adapter_sha256,
                          output_dir=args.output_dir, hold_mode=args.hold,
                          stop_requested=stop_requested)
        print(sha(args.output_dir / "reset_receipt.json"),
              args.output_dir / "reset_receipt.json", receipt["cleanup_command"], flush=True)
        if args.hold:
            outcome = hold(receipt, args.output_dir, args.hold_seconds,
                           stop_requested=stop_requested)
            print(sha(args.output_dir / "hold_outcome.json"),
                  args.output_dir / "hold_outcome.json", outcome["status"], flush=True)
    finally:
        if stop_requested is not None:
            signal.signal(signal.SIGTERM, old_term)
            signal.signal(signal.SIGINT, old_int)


if __name__ == "__main__":
    main()
