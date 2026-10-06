"""Prospective #5 K=6 controller; requires external *live* service/Docker witnesses.

No default service witness exists: archived server config and runner revision do
not prove resident weights, live worker identity, endpoint ownership, or Docker
cleanup. Calling ``collect`` without attestors fails before the first attempt.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import time
from urllib.parse import urlsplit

import group_rollout as prior

TASK = "fastapi_14301"
SEEDS = tuple(range(2026092900, 2026092906))
EPISODE_SECONDS = 900
GROUP_SECONDS = 6000


def _required(condition, reason):
    if not condition:
        raise ValueError(reason)


def _save(path, value):
    prior.save(path, value)


def run_bounded(argv, run_dir, timeout_seconds, environment):
    """Subprocess adapter; kills only its own process group on timeout."""
    with (run_dir / "controller.log").open("w") as log:
        proc = subprocess.Popen(argv, cwd=prior.ROOT, stdout=log, stderr=subprocess.STDOUT,
                                env=environment, start_new_session=True)
        try:
            return proc.wait(timeout=timeout_seconds)
        except subprocess.TimeoutExpired as exc:
            os.killpg(proc.pid, signal.SIGTERM)
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait(timeout=10)
            raise TimeoutError("attempt deadline; owned process group terminated") from exc


def _option(argv, name):
    _required(name in argv and argv.index(name) + 1 < len(argv), f"server {name} missing")
    return argv[argv.index(name) + 1]


def _server_config(path, base_url):
    prior.validate_url(base_url)
    config = json.loads(path.read_text())
    argv = config.get("argv")
    _required(isinstance(argv, list), "server argv missing")
    port = urlsplit(base_url).port
    _required(port is not None and _option(argv, "--port") == str(port), "server port mismatch")
    _required(_option(argv, "--served-model-name") == prior.MODEL, "served alias mismatch")
    _required("--enable-lora" in argv and int(_option(argv, "--max-lora-rank")) == 32,
              "rank-32 LoRA capacity missing")
    _required("--lora-modules" not in argv, "first group must request zero adapter")
    _required(_option(argv, "--logprobs-mode") == "raw_logprobs", "raw scores missing")
    return prior.sha256(path), port


def _binding(snapshot, *, config_sha, port):
    """Validate a live witness's bound IDs; the witness must observe them."""
    _required(isinstance(snapshot, dict) and snapshot.get("observed_live") is True,
              "live service witness absent")
    _required(snapshot.get("config_sha256") == config_sha and snapshot.get("port") == port
              and snapshot.get("adapter_request") is None, "service config/port/adapter drift")
    for key in ("unit", "invocation_id", "main_start_ticks", "cgroup", "worker_uuid",
                "worker_start_ticks", "endpoint_owner_pid"):
        _required(snapshot.get(key) not in (None, "", 0), f"live service {key} absent")
    for key in ("main_pid", "worker_pid", "endpoint_owner_pid"):
        _required(type(snapshot.get(key)) is int and snapshot[key] > 0, f"live service {key} invalid")
    return {key: snapshot[key] for key in (
        "unit", "invocation_id", "main_pid", "main_start_ticks", "cgroup",
        "worker_uuid", "worker_pid", "worker_start_ticks", "endpoint_owner_pid",
        "config_sha256", "port", "adapter_request")}


def collect(*, group_dir: Path, base_url: str, server_config: Path,
            service_witness=None, docker_witness=None, docker_cleanup=None, runner=run_bounded,
            validate=prior.validate_episode, monotonic=time.monotonic):
    """Save one incomplete/complete immutable group record; never retry an attempt.

    ``service_witness`` must observe the live unit, worker and endpoint owner at
    each call, not read a stale receipt. ``docker_witness`` must return True only
    when no container owned by this group remains. ``docker_cleanup`` reconciles
    only containers proven to belong to the exact attempt. None is supplied here.
    """
    _required(callable(service_witness) and callable(docker_witness) and callable(docker_cleanup),
              "external live service, owned-Docker witness and cleanup required")
    selection = json.loads((prior.LAB / "configs/next_group_selection.json").read_text())["primary"]
    _required(selection["task_number"] == 5 and selection["instance_id"] == TASK
              and selection["group_size"] == 6 and selection["seed_base"] == SEEDS[0]
              and selection["episode_timeout_seconds"] == EPISODE_SECONDS
              and selection["group_wall_seconds_max"] == GROUP_SECONDS
              and selection["infrastructure_retry_limit_per_attempt"] == 0,
              "frozen #5 selection changed")
    _required(selection["combined_tokens_per_call"] == 32768 and
              selection["input_tokens_per_call"] + selection["output_tokens_per_call"] <= 32768,
              "#5 selection exceeds competition context")
    _required(prior.train_number(TASK) == 5, "canonical train task changed")
    config_sha, port = _server_config(server_config, base_url)
    task = prior.task_metadata(TASK)
    snapshot_path = prior.ROOT / "data/snapshots" / f"{TASK}.tgz"
    snapshot_sha, expected_head = prior.sha256(snapshot_path), prior.snapshot_head(snapshot_path)
    args = argparse.Namespace(task=TASK, group_dir=group_dir, seed_base=SEEDS[0],
                              base_url=base_url, server_config=server_config,
                              context=selection["combined_tokens_per_call"],
                              input_cap=selection["input_tokens_per_call"],
                              output_cap=selection["output_tokens_per_call"],
                              max_steps=24, tool_timeout_seconds=60)
    group_dir.mkdir(parents=True, exist_ok=False)
    manifest = {"schema_version": 1, "status": "running", "task_number": 5,
                "task": task, "seeds": SEEDS, "retry_limit": 0,
                "snapshot_sha256": snapshot_sha, "snapshot_head": expected_head,
                "server_config_sha256": config_sha, "server_port": port,
                "selection_sha256": prior.sha256(prior.LAB / "configs/next_group_selection.json"),
                "episode_timeout_seconds": EPISODE_SECONDS, "group_wall_seconds_max": GROUP_SECONDS,
                "context_environment": ["GRPO_LAB_BOUNDED_DOCKER", "GRPO_LAB_EXACT_CONTEXT"],
                "attempts": []}
    destination = group_dir / "group_real5_v1.json"
    _save(destination, manifest)
    deadline = monotonic() + GROUP_SECONDS
    initial_binding = None
    rollout_ids = set()
    grader_identity = None
    for index, seed in enumerate(SEEDS):
        entry = {"attempt_index": index, "seed": seed, "status": "running"}
        manifest["attempts"].append(entry)
        _save(destination, manifest)
        launched = False
        run_dir = None
        try:
            remaining = deadline - monotonic()
            _required(remaining > 0, "group deadline reached")
            _required(docker_witness(group_dir), "owned Docker orphan before attempt")
            _required(prior.sha256(server_config) == config_sha and prior.sha256(snapshot_path) == snapshot_sha,
                      "config/snapshot drift")
            before = _binding(service_witness(), config_sha=config_sha, port=port)
            if initial_binding is None:
                initial_binding = before
            _required(before == initial_binding, "live service changed between attempts")
            entry["service_before"] = before
            run_dir = group_dir / f"attempt_{index:02d}_seed_{seed}"
            run_dir.mkdir()
            argv = prior.command(args, index)
            entry.update(run_dir=str(run_dir), command=argv)
            _save(destination, manifest)
            environment = os.environ.copy()
            environment.update(GRPO_LAB_BOUNDED_DOCKER="1", GRPO_LAB_EXACT_CONTEXT="1")
            attempt_started = monotonic()
            _required(attempt_started < deadline, "group deadline reached")
            launched = True
            code = runner(argv, run_dir, min(EPISODE_SECONDS, deadline - attempt_started), environment)
            entry["docker_cleanup"] = docker_cleanup(run_dir)
            _required(entry["docker_cleanup"].get("reconciled") is True,
                      "owned Docker cleanup did not reconcile")
            _required(docker_witness(group_dir), "owned Docker orphan after cleanup")
            _required(monotonic() <= attempt_started + EPISODE_SECONDS, "attempt deadline exceeded")
            _required(code == 0, f"runner exit {code}")
            _required(monotonic() <= deadline, "group deadline exceeded")
            after = _binding(service_witness(), config_sha=config_sha, port=port)
            entry["service_after"] = after
            _required(after == before, "live service changed during attempt")
            receipt = validate(run_dir, task=task, seed=seed, args=args,
                               snapshot_sha=snapshot_sha, expected_head=expected_head,
                               server_sha=config_sha)
            _required(receipt.get("status") == "complete", "capture incomplete")
            rollout_id = receipt.get("rollout_id")
            _required(isinstance(rollout_id, str) and rollout_id and rollout_id not in rollout_ids,
                      "duplicate/missing rollout")
            rollout_ids.add(rollout_id)
            grader = (receipt.get("grader_version"), receipt.get("grader_image_id"))
            _required(all(grader), "grader provenance missing")
            if grader_identity is None:
                grader_identity = grader
            _required(grader == grader_identity, "grader drift")
            entry.update(receipt)
            _required(monotonic() <= deadline, "group deadline exceeded after validation")
        except Exception as exc:
            entry.update(status="invalid", error_type=type(exc).__name__, error=str(exc))
            if launched and "docker_cleanup" not in entry:
                try:
                    entry["docker_cleanup"] = docker_cleanup(run_dir)
                    _required(entry["docker_cleanup"].get("reconciled") is True,
                              "owned Docker cleanup did not reconcile")
                except Exception as cleanup_exc:
                    entry["docker_cleanup_error"] = f"{type(cleanup_exc).__name__}: {cleanup_exc}"
            if launched and "service_after" not in entry:
                try:
                    entry["service_after_failure"] = _binding(
                        service_witness(), config_sha=config_sha, port=port)
                except Exception as witness_exc:
                    entry["service_after_failure_error"] = (
                        f"{type(witness_exc).__name__}: {witness_exc}")
            try:
                entry["owned_docker_reconciled"] = bool(docker_witness(group_dir))
            except Exception as witness_exc:
                entry["owned_docker_reconciled"] = False
                entry["docker_witness_error"] = f"{type(witness_exc).__name__}: {witness_exc}"
            manifest["status"] = "incomplete"
            _save(destination, manifest)
            return manifest
        _save(destination, manifest)
    manifest["status"] = "complete"
    _save(destination, manifest)
    return manifest
