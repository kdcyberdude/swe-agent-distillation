"""Run six fresh, sequential QAT base-policy episodes through benchmarks/run_one.py.

This controller never gives the actor host shell access. run_one owns the Docker
workspace, model calls, exact capture, and independent hidden-test verifier.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import tarfile
from datetime import datetime, timezone
from urllib.parse import urlsplit


ROOT = Path(__file__).resolve().parents[2]
LAB = ROOT / "grpo_workstation_lab"
MODEL = "gemma-4-31b-it-qat-w4a16-ct"
RUNNER = ROOT / "benchmarks/run_one.py"
AGENT_PYTHON = ROOT / "benchmarks/agent-env/bin/python"
SPLIT = LAB / "configs/evaluation_contract.json"
K = 6


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def snapshot_head(path: Path) -> str:
    """Read the prepared Git HEAD from the immutable snapshot archive."""
    with tarfile.open(path, "r:gz") as archive:
        head = archive.extractfile("./.git/HEAD")
        if head is None:
            raise ValueError(f"{path}: snapshot Git HEAD missing")
        value = head.read().decode().strip()
        if value.startswith("ref: "):
            ref = value.removeprefix("ref: ")
            if not re.fullmatch(r"refs/[A-Za-z0-9._/-]+", ref) or ".." in ref:
                raise ValueError(f"{path}: invalid snapshot Git ref")
            member = archive.extractfile("./.git/" + ref)
            if member is None:
                raise ValueError(f"{path}: snapshot Git ref missing: {ref}")
            value = member.read().decode().strip()
        if not re.fullmatch(r"[0-9a-f]{40}", value):
            raise ValueError(f"{path}: invalid snapshot Git commit")
        return value


def jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def task_metadata(task_id: str) -> dict:
    # Select only actor-safe metadata; never write the reference or test patch.
    with (ROOT / "data/tasks.jsonl").open() as stream:
        for line in stream:
            task = json.loads(line)
            if task["instance_id"] == task_id:
                return {key: task[key] for key in ("instance_id", "repo", "base_commit")}
    raise ValueError(f"Unknown task {task_id}")


def train_number(task_id: str) -> int:
    contract = json.loads(SPLIT.read_text())
    for cluster in contract["partitions"]["train"]:
        for task in cluster["tasks"]:
            if task["instance_id"] == task_id:
                return int(task["task_number"])
    raise ValueError(f"{task_id} is outside the Stage A train split")


def validate_url(url: str) -> None:
    parsed = urlsplit(url)
    if parsed.scheme != "http" or parsed.hostname not in ("127.0.0.1", "localhost", "::1") or parsed.path.rstrip("/") != "/v1":
        raise ValueError("--base-url must be a local HTTP /v1 endpoint")


def command(args: argparse.Namespace, attempt: int) -> list[str]:
    seed = args.seed_base + attempt
    run_dir = args.group_dir / f"attempt_{attempt:02d}_seed_{seed}"
    return [str(AGENT_PYTHON), str(RUNNER), "--model", MODEL,
            "--harness", "mini-swe-agent", "--instance", args.task,
            "--base-url", args.base_url, "--output-dir", str(run_dir),
            "--context", str(args.context), "--history-mode", "summary",
            "--max-output-tokens", str(args.output_cap), "--temperature", "1",
            "--top-p", "1", "--seed", str(seed), "--max-steps", str(args.max_steps),
            "--tool-timeout-seconds", str(args.tool_timeout_seconds),
            "--capture-training-data", "--server-config", str(args.server_config)]


def validate_episode(run_dir: Path, *, task: dict, seed: int, args: argparse.Namespace,
                     snapshot_sha: str, expected_head: str, server_sha: str) -> dict:
    result = json.loads((run_dir / "result.json").read_text())
    expected = {"status": "complete", "instance_id": task["instance_id"],
                "model": MODEL, "policy_base": MODEL, "policy_version": "base",
                "harness": "mini-swe-agent", "history_mode": "summary",
                "context_window": args.context, "max_output_tokens_per_call": args.output_cap,
                "max_steps": args.max_steps, "tool_timeout_seconds": args.tool_timeout_seconds,
                "capture_training_data": True, "base_commit": task["base_commit"],
                "server_config_sha256": server_sha}
    for key, value in expected.items():
        if result.get(key) != value:
            raise ValueError(f"{key}: expected {value!r}, got {result.get(key)!r}")
    if result.get("snapshot_head") != expected_head:
        raise ValueError("snapshot HEAD differs from archived prepared snapshot")
    if sha256(ROOT / "data/snapshots" / f"{task['instance_id']}.tgz") != snapshot_sha:
        raise ValueError("snapshot archive changed during group")
    if sha256(run_dir / "server_config.json") != server_sha:
        raise ValueError("server configuration capture differs")
    if result.get("sampling") != {"temperature": 1.0, "top_p": 1.0, "seed": seed}:
        raise ValueError("sampling settings differ")
    if not result.get("model_revision") or result.get("policy_checkpoint") != result["model_revision"]:
        raise ValueError("base policy revision is missing or inconsistent")
    if result.get("served_model_alias") != MODEL or result.get("summary_model_alias") != MODEL:
        raise ValueError("policy or summary alias differs from base")
    if not result.get("grader_version") or not result.get("grader_image_id"):
        raise ValueError("grader provenance missing")
    if not isinstance((result.get("verification") or {}).get("resolved"), bool):
        raise ValueError("grader outcome missing")

    calls = jsonl(run_dir / "training_calls.jsonl")
    requests = [row for row in jsonl(run_dir / "context_requests.jsonl")
                if row.get("request_kind") == "agent"]
    if not calls or len(calls) != result.get("model_calls") or len(calls) != len(requests):
        raise ValueError("agent call capture count incomplete")
    by_segment = {row["segment_index"]: row for row in requests}
    if len(by_segment) != len(requests) or set(by_segment) != set(range(len(calls))):
        raise ValueError("agent request segments are missing or duplicated")
    for index, call in enumerate(calls):
        request = by_segment[index]
        if any(row.get("rollout_id") != result.get("rollout_id") for row in (call, request)):
            raise ValueError("call rollout identity differs")
        if any(call.get(key) != value for key, value in {
            "task_id": task["instance_id"], "segment_index": index,
            "request_kind": "agent", "policy_version": "base", "policy_base": MODEL,
            "policy_precision": "quantized", "served_model": MODEL,
            "checkpoint_id": result["model_revision"], "training_eligible": True,
        }.items()):
            raise ValueError(f"segment {index}: ineligible or wrong-policy call")
        if (call.get("sampling") or {}).get("top_k") != 0:
            raise ValueError(f"segment {index}: top_k=0 capture missing")
        prompt, completion, probs = (call.get(key) for key in
                                     ("prompt_token_ids", "completion_token_ids", "selected_logprobs"))
        if (not isinstance(prompt, list) or not prompt or
                not isinstance(completion, list) or not completion or
                not isinstance(probs, list) or len(probs) != len(completion) or
                any(not isinstance(p, int) for p in prompt + completion) or
                any(not isinstance(p, (int, float)) or not math.isfinite(p) for p in probs)):
            raise ValueError(f"segment {index}: token IDs or behavior logprobs incomplete")
        if (prompt != request.get("input_token_ids") or
                request.get("input_tokens") != len(prompt) or
                len(prompt) > args.input_cap or len(completion) > args.output_cap or
                len(prompt) + len(completion) > args.context):
            raise ValueError(f"segment {index}: prompt identity or token ceilings violated")
        choice = (call.get("response", {}).get("choices") or [{}])[0]
        token_logs = (choice.get("logprobs") or {}).get("content")
        if (call.get("response", {}).get("prompt_token_ids") != prompt or
                not isinstance(token_logs, list) or len(token_logs) != len(completion) or
                any(entry.get("token") != f"token_id:{token}" or entry.get("logprob") != prob
                    for entry, token, prob in zip(token_logs, completion, probs))):
            raise ValueError(f"segment {index}: exact response capture mismatch")
    return {"status": "complete", "resolved": result["verification"]["resolved"],
            "rollout_id": result["rollout_id"], "model_revision": result["model_revision"],
            "snapshot_head": result["snapshot_head"], "grader_version": result["grader_version"],
            "grader_image_id": result["grader_image_id"], "calls": len(calls),
            "started_at": result["started_at"], "finished_at": result["finished_at"]}


def save(path: Path, value: dict) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    os.replace(temporary, path)


def run_bounded(argv: list[str], log_path: Path, timeout_seconds: int) -> int:
    environment = os.environ.copy()
    environment["GRPO_LAB_BOUNDED_DOCKER"] = "1"
    with log_path.open("w") as log:
        process = subprocess.Popen(argv, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                   env=environment, start_new_session=True)
        try:
            return process.wait(timeout=timeout_seconds)
        except subprocess.TimeoutExpired as exc:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait(timeout=10)
            raise TimeoutError(f"episode exceeded {timeout_seconds}s; process group terminated") from exc


def readjudicate_group(group_dir: Path) -> dict:
    """Validate saved attempts without changing or rerunning the original group."""
    original_path = group_dir / "group.json"
    original = json.loads(original_path.read_text())
    if original.get("status") == "running" or len(original.get("attempts", [])) != K:
        raise ValueError("group is still running or lacks six attempts")
    task = original["task"]
    archive = ROOT / "data/snapshots" / f"{task['instance_id']}.tgz"
    archive_sha = sha256(archive)
    if archive_sha != original["snapshot_sha256"]:
        raise ValueError("snapshot archive changed since original group")
    expected_head = snapshot_head(archive)
    report = {"schema_version": 1, "kind": "read_only_readjudication",
              "created_at": now(), "original_group_status": original["status"],
              "original_group_sha256": sha256(original_path),
              "controller_sha256": sha256(Path(__file__)), "runner_sha256": sha256(RUNNER),
              "split_sha256": sha256(SPLIT), "snapshot_sha256": archive_sha,
              "snapshot_head": expected_head, "task_base_commit": task["base_commit"],
              "server_config_sha256": original["server_config_sha256"],
              "attempts": []}
    for prior in original["attempts"]:
        argv = prior["command"]
        option = lambda name: argv[argv.index(name) + 1]
        args = argparse.Namespace(context=int(option("--context")),
                                  input_cap=original["input_cap"],
                                  output_cap=int(option("--max-output-tokens")),
                                  max_steps=int(option("--max-steps")),
                                  tool_timeout_seconds=int(option("--tool-timeout-seconds")))
        entry = {"attempt_index": prior["attempt_index"], "seed": prior["seed"],
                 "run_dir": prior["run_dir"], "original_status": prior["status"],
                 "original_reason": prior.get("error")}
        try:
            entry.update(validate_episode(Path(prior["run_dir"]), task=task,
                                          seed=prior["seed"], args=args,
                                          snapshot_sha=archive_sha, expected_head=expected_head,
                                          server_sha=original["server_config_sha256"]))
        except Exception as exc:
            entry.update(status="invalid", new_reason=f"{type(exc).__name__}: {exc}")
        else:
            entry["new_reason"] = "accepted against prepared snapshot HEAD"
        report["attempts"].append(entry)
    accepted = [item for item in report["attempts"] if item["status"] == "complete"]
    for key in ("model_revision", "snapshot_head", "grader_version", "grader_image_id"):
        if len({item[key] for item in accepted}) > 1:
            for item in accepted:
                item.update(status="invalid", new_reason=f"{key} differs within group")
            break
    report["status"] = "complete" if all(item["status"] == "complete" for item in report["attempts"]) else "incomplete"
    destination = group_dir / "readjudication.json"
    if destination.exists():
        raise FileExistsError(destination)
    save(destination, report)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task")
    parser.add_argument("--group-dir", required=True, type=Path)
    parser.add_argument("--base-url")
    parser.add_argument("--server-config", type=Path)
    parser.add_argument("--seed-base", type=int)
    parser.add_argument("--context", type=int, default=32768)
    parser.add_argument("--input-cap", type=int, default=30720)
    parser.add_argument("--output-cap", type=int, default=2048)
    parser.add_argument("--max-steps", type=int, default=60)
    parser.add_argument("--tool-timeout-seconds", type=int, default=120)
    parser.add_argument("--episode-timeout-seconds", type=int, default=1200)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--readjudicate", action="store_true",
                        help="Recheck a finished group without rerunning attempts or editing group.json")
    args = parser.parse_args()
    if args.readjudicate:
        report = readjudicate_group(args.group_dir)
        print(args.group_dir / "readjudication.json")
        return 0 if report["status"] == "complete" else 1
    if args.task is None or args.base_url is None or args.server_config is None or args.seed_base is None:
        parser.error("--task, --base-url, --server-config and --seed-base are required for a new group")
    validate_url(args.base_url)
    if (args.seed_base < 0 or args.input_cap < 1 or args.output_cap < 512 or
            args.context > 32768 or args.context < args.input_cap + args.output_cap):
        parser.error("invalid seeds or token caps; competition context is at most 32768 total tokens")
    if args.max_steps < 1 or args.tool_timeout_seconds < 1 or args.episode_timeout_seconds < 1:
        parser.error("step and timeout limits must be positive")
    task = task_metadata(args.task)
    number = train_number(args.task)
    snapshot_sha = sha256(ROOT / "data/snapshots" / f"{args.task}.tgz")
    expected_head = snapshot_head(ROOT / "data/snapshots" / f"{args.task}.tgz")
    server_sha = sha256(args.server_config)
    json.loads(args.server_config.read_text())
    if not AGENT_PYTHON.is_file():
        raise FileNotFoundError(AGENT_PYTHON)
    commands = [command(args, i) for i in range(K)]
    if args.dry_run:
        print(json.dumps({"task_number": number, "task_id": args.task, "snapshot_sha256": snapshot_sha,
                          "snapshot_head": expected_head, "base_commit": task["base_commit"],
                          "server_config_sha256": server_sha, "retry_limit": 0,
                          "commands": commands}, indent=2))
        return 0
    args.group_dir.mkdir(parents=True, exist_ok=False)
    manifest = {"schema_version": 1, "status": "running", "task_number": number,
                "task": task, "split_sha256": sha256(SPLIT), "snapshot_sha256": snapshot_sha,
                "snapshot_head": expected_head,
                "server_config_sha256": server_sha, "model": MODEL, "policy_version": "base",
                "group_size": K, "seed_base": args.seed_base, "retry_limit": 0,
                "context": args.context, "input_cap": args.input_cap,
                "output_cap": args.output_cap, "episode_timeout_seconds": args.episode_timeout_seconds,
                "bounded_docker": True, "started_at": now(), "attempts": []}
    manifest_path = args.group_dir / "group.json"
    save(manifest_path, manifest)
    for index, argv in enumerate(commands):
        run_dir = args.group_dir / f"attempt_{index:02d}_seed_{args.seed_base + index}"
        entry = {"attempt_index": index, "seed": args.seed_base + index,
                 "run_dir": str(run_dir), "command": argv, "started_at": now(),
                 "status": "running"}
        manifest["attempts"].append(entry)
        save(manifest_path, manifest)
        try:
            if sha256(SPLIT) != manifest["split_sha256"] or sha256(args.server_config) != server_sha:
                raise ValueError("split or server configuration changed during group")
            run_dir.mkdir()
            entry["exit_code"] = run_bounded(argv, run_dir / "controller.log",
                                             args.episode_timeout_seconds)
            if entry["exit_code"]:
                raise RuntimeError(f"runner exited {entry['exit_code']}; inspect controller.log")
            entry.update(validate_episode(run_dir, task=task, seed=entry["seed"], args=args,
                                          snapshot_sha=snapshot_sha, expected_head=expected_head,
                                          server_sha=server_sha))
            revisions = {row.get("model_revision") for row in manifest["attempts"]
                         if row.get("status") == "complete"}
            if len(revisions) > 1:
                raise ValueError("base policy revision changed within group")
            for key in ("grader_version", "grader_image_id", "snapshot_head"):
                values = {row.get(key) for row in manifest["attempts"]
                          if row.get("status") == "complete"}
                if len(values) > 1:
                    raise ValueError(f"{key} changed within group")
        except TimeoutError as exc:
            entry.update(status="timeout", error_type=type(exc).__name__, error=str(exc))
        except Exception as exc:
            entry.update(status="invalid", error_type=type(exc).__name__, error=str(exc))
        finally:
            entry["finished_at"] = now()
            save(manifest_path, manifest)
    manifest["status"] = "complete" if all(row["status"] == "complete" for row in manifest["attempts"]) else "incomplete"
    manifest["finished_at"] = now()
    manifest["probability_basis"] = "captured selected-token server logprobs; raw-policy parity not yet proven"
    save(manifest_path, manifest)
    print(manifest_path)
    return 0 if manifest["status"] == "complete" else 1


if __name__ == "__main__":
    sys.exit(main())
