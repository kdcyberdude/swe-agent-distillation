"""Fail-closed executable binding for the prospective real task #5 group.

The existing service witness cannot prove resident tensor bytes, and no
complete-capture admission witness is installed. The CLI therefore stops at
preflight until those independently reviewed gates are supplied.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import re
from urllib.parse import urlsplit

import group_rollout_real5_v1 as controller
from real5_cleanup_v1 import AttemptDockerCleanup
from real5_live_witness_v1 import DockerWitness, ServiceWitness


LAB = Path(__file__).resolve().parents[1]
PINNED_SOURCES = (
    "adapters/real5_live_group_entry_v1.py",
    "adapters/group_rollout_real5_v1.py",
    "adapters/real5_live_witness_v1.py",
    "adapters/real5_cleanup_v1.py",
    "configs/next_group_selection.json",
)


def _require(condition, reason):
    if not condition:
        raise ValueError(reason)


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _read_manifest(path):
    path = Path(path).resolve()
    _require(path.is_file(), "parent launch manifest missing")
    manifest = json.loads(path.read_text())
    _require(isinstance(manifest, dict) and manifest.get("schema_version") == 1,
             "launch manifest schema invalid")
    return manifest


def preflight(manifest_path, *, now=None):
    """Validate immutable inputs and remaining lease time without live I/O."""
    manifest = _read_manifest(manifest_path)
    _require(manifest.get("task_number") == 5 and manifest.get("instance_id") == controller.TASK,
             "canonical #5 task mismatch")
    selection = json.loads((LAB / "configs/next_group_selection.json").read_text())
    primary = selection["primary"]
    _require(primary["task_number"] == 5 and primary["instance_id"] == controller.TASK
             and primary["group_size"] == 6 and primary["seed_base"] == controller.SEEDS[0]
             and primary["docker_slots"] == 1 and primary["infrastructure_retry_limit_per_attempt"] == 0
             and primary["episode_timeout_seconds"] == controller.EPISODE_SECONDS
             and primary["group_wall_seconds_max"] == controller.GROUP_SECONDS
             and (primary["input_tokens_per_call"], primary["output_tokens_per_call"],
                  primary["combined_tokens_per_call"]) == (30720, 2048, 32768),
             "#5 pilot selection changed")
    pins = manifest.get("source_sha256")
    _require(isinstance(pins, dict) and set(pins) == set(PINNED_SOURCES), "source pins incomplete")
    for relative in PINNED_SOURCES:
        _require(re.fullmatch(r"[0-9a-f]{64}", str(pins[relative])) and
                 _sha(LAB / relative) == pins[relative], f"source pin drift: {relative}")
    config = Path(manifest.get("server_config", "")).resolve()
    _require(config.is_file() and _sha(config) == manifest.get("server_config_sha256"),
             "server config pin missing/drifted")
    url = manifest.get("base_url")
    _require(isinstance(url, str), "loopback endpoint missing")
    controller.prior.validate_url(url)
    parsed = urlsplit(url)
    _require(parsed.path.rstrip("/") == "/v1" and parsed.hostname in ("127.0.0.1", "::1")
             and parsed.port is not None,
             "exact loopback /v1 endpoint required")
    _require(manifest.get("service_unit") and isinstance(manifest["service_unit"], str),
             "service unit missing")
    uuids = manifest.get("expected_gpu_uuids")
    _require(isinstance(uuids, list) and len(uuids) == 3 and len(set(uuids)) == 3
             and all(isinstance(x, str) and re.fullmatch(r"GPU-[A-Za-z0-9-]+", x) for x in uuids),
             "three expected GPU UUIDs required")
    stop = manifest.get("parent_stop_command")
    _require(manifest.get("docker_slots") == 1 and manifest.get("lease_id") and
             manifest.get("holder_id") and isinstance(stop, list) and stop and
             all(isinstance(x, str) and x for x in stop),
             "one-slot lease/holder/stop record missing")
    group_dir = Path(manifest.get("group_dir", "")).resolve()
    _require((LAB / "experiments") in group_dir.parents and not group_dir.exists(),
             "new lab experiment group directory required")
    try:
        deadline = datetime.fromisoformat(manifest["lease_deadline_utc"].replace("Z", "+00:00"))
    except (KeyError, AttributeError, ValueError) as exc:
        raise ValueError("lease deadline missing/invalid") from exc
    _require(deadline.tzinfo is not None and deadline.utcoffset() == timedelta(0),
             "UTC lease deadline required")
    current = now or datetime.now(timezone.utc)
    _require(deadline - current >= timedelta(seconds=controller.GROUP_SECONDS + 120),
             "lease too short for group and cleanup")
    return manifest, group_dir, config


def run(manifest_path, *, capture_gate_witness=None, service_factory=ServiceWitness,
        docker_factory=DockerWitness, cleanup_factory=AttemptDockerCleanup,
        collect=controller.collect, now=None):
    """The default CLI remains closed until a real capture gate is installed."""
    manifest, group_dir, config = preflight(manifest_path, now=now)
    _require(callable(capture_gate_witness), "complete-capture admission witness unavailable")
    service = service_factory(unit=manifest["service_unit"], config_path=config,
                              base_url=manifest["base_url"],
                              expected_gpu_uuids=manifest["expected_gpu_uuids"])
    live = service()
    _require(isinstance(live, dict) and live.get("observed_live") is True and
             live.get("unit") == manifest["service_unit"] and
             live.get("config_sha256") == manifest["server_config_sha256"] and
             live.get("port") == urlsplit(manifest["base_url"]).port and
             live.get("invocation_id") and live.get("endpoint_owner_pid") and
             isinstance(live.get("workers"), list) and len(live["workers"]) == 3 and
             {worker.get("uuid") for worker in live["workers"]} == set(manifest["expected_gpu_uuids"]),
             "live PP3 service identity not established")
    _require(live.get("resident_weight_identity_verified") is True,
             "resident-weight identity not established")
    capture = capture_gate_witness(manifest, live)
    _require(isinstance(capture, dict) and capture.get("complete_capture_gate_verified") is True,
             "complete-capture gate not established")
    _require(datetime.fromisoformat(manifest["lease_deadline_utc"].replace("Z", "+00:00")) -
             (now or datetime.now(timezone.utc)) >= timedelta(seconds=controller.GROUP_SECONDS + 120),
             "lease expired during preflight")
    return collect(group_dir=group_dir, base_url=manifest["base_url"], server_config=config,
                   service_witness=service, docker_witness=docker_factory(),
                   docker_cleanup=cleanup_factory())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args()
    run(args.manifest)


if __name__ == "__main__":
    main()
