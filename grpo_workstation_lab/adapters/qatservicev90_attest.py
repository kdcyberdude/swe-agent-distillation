"""Create one live selected-resident attestation for QATSERVICEV90."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import stat

import qatservicev90_launcher as launcher
import vllm30_v2_natural14_live_witness_v1 as witness
from vllm30_v2_activation_v5 import STAGED, validate_lab_helpers, validate_pins
from vllm30_v2_resident_identity_v3 import VLLM_ROOT, check_small_source_pins

ROOT = launcher.ROOT
OUT = launcher.ARTIFACT
UNIT = launcher.UNIT
CGROUP = f"/user.slice/user-{os.getuid()}.slice/user@{os.getuid()}.service/app.slice/{UNIT}"
STATE = ROOT / "grpo_workstation_lab/orchestration/state.json"
OUTPUT = OUT / "pre_request_attestation.json"
SOURCE_SHA = {
    "grpo_workstation_lab/adapters/vllm30_v2_natural14_live_witness_v1.py":
        "f568e640a059756222994f220fe3c93fd52fbc566ac4402e7c63b87a333a8453",
    "grpo_workstation_lab/adapters/vllm30_v2_resident_identity_32k_v1.py":
        "001d9c19ce686d20eadb489288a10223bd85eb3065fc18e74a0208862ca59da8",
    "grpo_workstation_lab/adapters/vllm30_v2_resident_identity_v3.py":
        "ce8ad151fb169c0391546aec1d16ec743c935138f8323512ec4b0d7dd8c6fcbc",
}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_gate() -> dict:
    for relative, expected in SOURCE_SHA.items():
        if sha(ROOT / relative) != expected:
            raise RuntimeError(f"Source drift: {relative}")
    preflight = launcher.verify_sources()
    validate_pins(VLLM_ROOT.parent, STAGED)
    validate_lab_helpers(ROOT / "grpo_workstation_lab/adapters")
    installed = check_small_source_pins(VLLM_ROOT)
    manifest = json.loads((OUT / "manifest.json").read_text())
    if (manifest.get("id") != launcher.EXPERIMENT_ID
            or manifest.get("resource_request", {}).get("artifact_root") != str(OUT)
            or manifest["resource_request"].get("timeout_seconds") != 14400
            or manifest["resource_request"].get("gpu_uuids") != list(witness.UUIDS)
            or manifest["resource_request"].get("ports") != [8023]
            or manifest["command"] != [str(ROOT / "benchmarks/.venv/bin/python"),
                                       str(ROOT / "grpo_workstation_lab/adapters/qatservicev90_launcher.py"),
                                       "--execute"]):
        raise RuntimeError("QAT service lease manifest differs")
    return {"preflight": preflight, "installed": installed,
            "manifest_sha256": sha(OUT / "manifest.json")}


def _stable(snapshot: tuple) -> tuple:
    properties, members, compute, processes, listeners = snapshot
    return (properties, members, compute,
            {pid: {key: value for key, value in row.items() if key != "start_time_ns"}
             for pid, row in processes.items()}, listeners)


def process_env(pid: int) -> list[bytes]:
    return (Path("/proc") / str(pid) / "environ").read_bytes().split(b"\0")


def verify_activation_environment(pid: int, main: int, raw_env: list[bytes]) -> None:
    """Scope/import receipts prove worker activation; /proc records exec environment."""
    if any(item.startswith(b"GRPO_LAB_CAPTURE_DIR=") for item in raw_env):
        raise RuntimeError("QAT strict capture reached an evaluation process")
    if pid == main and (
        f"GRPO_LAB_QATSERVICEV90_ACTIVATION_CAPTURE_DIR={OUT / 'capture'}".encode()
            not in raw_env or
        f"PYTHONPATH={launcher.SITE}:{launcher.ADAPTERS}".encode() not in raw_env
    ):
        raise RuntimeError("QAT evaluation main launch environment differs")


def attest_snapshot(snapshot: tuple, pins: dict) -> dict:
    """Use the reviewed NATURAL14 witness in a process-local service binding."""
    properties, members, compute, processes, listeners = snapshot
    main = int(properties.get("MainPID", "0"))
    selected = {pid: uuid for pid, uuid in compute.items() if uuid in witness.UUIDS}
    if (properties.get("ActiveState") != "active"
            or properties.get("ControlGroup") != CGROUP
            or re.fullmatch(r"[0-9a-f]{32}", properties.get("InvocationID", "")) is None
            or main not in members or main not in processes
            or len(selected) != 3 or set(selected.values()) != set(witness.UUIDS)
            or not set(selected) <= members
            or any(pid not in processes or processes[pid].get("start_ticks", 0) <= 0
                   for pid in selected)
            or listeners != {main}):
        raise RuntimeError("QAT service PID, cgroup, GPU worker, or listener differs")
    witness.UNIT = UNIT
    witness.CGROUP = CGROUP
    witness.PRE_SHA = launcher.PINNED_SHA256[
        "grpo_workstation_lab/experiments/QATSERVICEV90/model_full_hash_preflight.json"]
    result = witness.attest_pre(properties=properties, members=members,
                                compute=compute, processes=processes,
                                listener_owners=listeners, artifact=OUT,
                                check_local=False, require_no_request=True)
    for pid in (main, *(worker["pid"] for worker in result["workers"])):
        scope, _ = witness._json(OUT / "imports" / f"eval-scope-{pid}.json")
        if (scope.get("event") != "evaluation_capture_suppressed_after_activation"
                or scope.get("pid") != pid
                or scope.get("invocation_id") != result["invocation_id"]
                or scope.get("activation_capture_dir") != str(OUT / "capture")
                or scope.get("strict_capture_env_absent") is not True
                or scope.get("max_model_len") != 32768
                or scope.get("base_and_post_request_bound") is not True
                or scope.get("resident_identity_module") != "vllm30_v2_resident_identity_32k_v1"
                or scope.get("resident_identity_source_sha256") != SOURCE_SHA[
                    "grpo_workstation_lab/adapters/vllm30_v2_resident_identity_32k_v1.py"]):
            raise RuntimeError("QAT evaluation capture scope receipt differs")
        verify_activation_environment(pid, main, process_env(pid))
    for worker in result["workers"]:
        rank, pid = worker["pp_rank"], worker["pid"]
        resident_path = OUT / "resident" / f"resident-pp{rank}-{pid}.json"
        resident, digest = witness._json(resident_path)
        source, selected = witness._expected_selected(rank)
        if (resident.get("max_model_len") != 32768
                or digest != worker["resident_sha256"]
                or resident.get("checkpoint") != source
                or resident.get("selected_tensors") != selected
                or resident.get("installed_source_sha256") != pins["installed"]
                or resident.get("full_resident_weight_equivalence_verified") is not False):
            raise RuntimeError("QAT selected resident/source bytes differ")
    if sha(OUT / "model_full_hash_preflight.json") != result["checkpoint_full_hash_preflight_sha256"]:
        raise RuntimeError("QAT full-hash preflight receipt changed")
    config_path = OUT / "server_config.json"
    info = config_path.lstat()
    config = json.loads(config_path.read_text())
    if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid()
            or stat.S_IMODE(info.st_mode) != 0o600
            or config.get("argv") != launcher.argv()
            or config.get("experiment_id") != launcher.EXPERIMENT_ID
            or config.get("model_full_hash_preflight_sha256") !=
            result["checkpoint_full_hash_preflight_sha256"]):
        raise RuntimeError("QAT service config differs from launcher")
    service_leases = [row for row in json.loads(STATE.read_text())["active_lab_jobs"]
                      if row.get("id") == launcher.EXPERIMENT_ID]
    if (len(service_leases) != 1 or service_leases[0].get("unit") != UNIT
            or service_leases[0].get("main_pid_at_launch") != str(result["main_pid"])):
        raise RuntimeError("Exact QAT service lease is absent")
    result.pop("actor_control_plan_sha256", None)
    result["server_config_sha256"] = sha(config_path)
    result["service_manifest_sha256"] = pins["manifest_sha256"]
    result["source_witness_sha256"] = SOURCE_SHA[
        "grpo_workstation_lab/adapters/vllm30_v2_natural14_live_witness_v1.py"]
    return result


def create_only(path: Path, data: dict) -> None:
    raw = (json.dumps(data, sort_keys=True, separators=(",", ":")) + "\n").encode()
    fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "wb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true", required=True)
    parser.parse_args()
    pins = source_gate()
    print(json.dumps({"dry_run": True, "unit": UNIT, "output": str(OUTPUT),
                      "manifest_sha256": pins["manifest_sha256"]}))


if __name__ == "__main__":
    main()
