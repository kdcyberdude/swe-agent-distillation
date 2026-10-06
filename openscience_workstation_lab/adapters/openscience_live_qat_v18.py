"""Fail-closed shared-lease and live Gemma QAT service gate for OpenScience v10."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import stat
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
STATE = ROOT / "grpo_workstation_lab/orchestration/state.json"
SERVICE_ROOT = ROOT / "grpo_workstation_lab/experiments"
MODEL = ROOT / "models/gemma-4-31b-it-qat-w4a16-ct"
ALIAS = "gemma-4-31b-it-qat-w4a16-ct"
WEIGHT_SHA = "1b9b1d622a93f02c0d33f98e502f233b5d707443af6ddc464ed0bf5498506c20"
UUIDS = {
    "GPU-c919cc4d-df44-8633-7870-f4f1ac6b21e4",
    "GPU-5e863c21-e0f3-44d3-5f6e-806a9e1efb67",
    "GPU-1738707b-dfa6-96df-839a-a291d4272011",
}


class TaskLeasePending(RuntimeError):
    """The exact task unit is live, but the shared scheduler has not committed its lease."""
sys.path.insert(0, str(ROOT / "grpo_workstation_lab/adapters"))
from vllm30_v2_resident_identity_v3 import selected_safetensors  # noqa: E402


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def private_json(path: Path) -> dict:
    info = path.lstat()
    if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid()
            or stat.S_IMODE(info.st_mode) != 0o600 or info.st_size > 262144):
        raise RuntimeError(f"Service receipt is absent, foreign, or not private: {path}")
    row = json.loads(path.read_bytes())
    if not isinstance(row, dict):
        raise RuntimeError("Service receipt is not an object")
    return row


def show(unit: str) -> dict:
    result = subprocess.run(["systemctl", "--user", "show", unit, "-p", "ActiveState",
                             "-p", "InvocationID", "-p", "MainPID", "-p", "ControlGroup",
                             "-p", "RuntimeMaxUSec", "-p", "ActiveEnterTimestampMonotonic"],
                            capture_output=True, text=True, check=True, timeout=8)
    return dict(line.split("=", 1) for line in result.stdout.splitlines() if "=" in line)


def start_ticks(pid: int) -> int:
    row = (Path("/proc") / str(pid) / "stat").read_text()
    return int(row.rsplit(") ", 1)[1].split()[19])


def current_pid() -> int:
    return os.getpid()


def current_invocation() -> str | None:
    return os.environ.get("INVOCATION_ID")


def task_identity(own_id: str) -> dict:
    own_unit = f"grpo-lab-{own_id.lower()}.service"
    properties = show(own_unit)
    pid = current_pid()
    invocation = current_invocation()
    cgroup = properties.get("ControlGroup", "")
    if (properties.get("ActiveState") != "active"
            or properties.get("MainPID") != str(pid)
            or properties.get("InvocationID") != invocation
            or not isinstance(invocation, str)
            or re.fullmatch(r"[0-9a-f]{32}", invocation) is None
            or own_unit not in Path(cgroup).parts
            or pid not in cgroup_members(cgroup)
            or start_ticks(pid) <= 0):
        raise RuntimeError("Exact task unit identity changed or stopped")
    return {"unit": own_unit, "pid": pid, "invocation_id": invocation,
            "start_ticks": start_ticks(pid), "control_group": cgroup}


def proc_argv(pid: int) -> list[str]:
    return [part.decode() for part in (Path("/proc") / str(pid) / "cmdline").read_bytes().split(b"\0")
            if part]


def expected_selected(rank: int) -> tuple[dict, list[dict]]:
    layer = 20 * rank
    prefix = f"model.language_model.layers.{layer}."
    names = (prefix + "input_layernorm.weight", prefix + "post_attention_layernorm.weight",
             prefix + "self_attn.o_proj.weight_shape")
    source, slices = selected_safetensors(MODEL / "model.safetensors", names)
    expected = [{"source_name": name,
                 "resident_name": name.replace("model.language_model.", "language_model.model."),
                 "dtype": slices[name]["dtype"], "shape": slices[name]["shape"],
                 "sha256": slices[name]["sha256"], "byte_equal": True,
                 "requires_grad": index < 2}
                for index, name in enumerate(names)]
    return source, expected


def cgroup_members(cgroup: str) -> set[int]:
    root = Path("/sys/fs/cgroup") / cgroup.lstrip("/")
    if not root.is_dir():
        raise RuntimeError("Live service cgroup is absent")
    members = set()
    for directory in (root, *sorted(p for p in root.rglob("*") if p.is_dir())):
        members.update(int(row) for row in (directory / "cgroup.procs").read_text().splitlines()
                       if row.strip())
    return members


def compute_workers() -> dict[int, str]:
    result = subprocess.run(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid",
                             "--format=csv,noheader"], capture_output=True, text=True,
                            check=True, timeout=8)
    rows = {}
    for line in result.stdout.splitlines():
        if line.strip():
            uuid, pid = (part.strip() for part in line.split(",", 1))
            if int(pid) in rows:
                raise RuntimeError("Duplicate GPU compute PID")
            rows[int(pid)] = uuid
    return rows


def loopback_listener_owner(cgroup_pids: set[int]) -> int:
    sockets = []
    for line in Path("/proc/net/tcp").read_text().splitlines()[1:]:
        parts = line.split()
        if len(parts) >= 10 and parts[1] == "0100007F:1F57" and parts[3] == "0A":
            sockets.append(parts[9])
    if len(sockets) != 1:
        raise RuntimeError("Expected exactly one loopback 8023 listener")
    target = f"socket:[{sockets[0]}]"
    owners = []
    for pid in cgroup_pids:
        for fd in (Path("/proc") / str(pid) / "fd").iterdir():
            try:
                if os.readlink(fd) == target:
                    owners.append(pid)
                    break
            except (FileNotFoundError, PermissionError):
                continue
    if len(owners) != 1:
        raise RuntimeError("Loopback 8023 listener is not uniquely service-owned")
    return owners[0]


def _option(argv: list[str], name: str) -> str | None:
    return argv[argv.index(name) + 1] if argv.count(name) == 1 and argv.index(name) + 1 < len(argv) else None


def validate_contract(manifest: dict, attestation: dict, config: dict,
                      service_root: Path, own_manifest: dict, promotion: dict) -> tuple[str, str]:
    req = manifest.get("resource_request") or {}
    service_id = manifest.get("id")
    binding = own_manifest.get("service_binding") or {}
    if (not isinstance(service_id, str)
            or re.fullmatch(r"QATSERVICEV[4-9][0-9]*", service_id) is None
            or binding.get("service_id") != service_id
            or service_root.name != service_id
            or binding.get("service_manifest_sha256") != sha(service_root / "manifest.json")):
        raise RuntimeError("Reviewed QAT service binding differs")
    suffix = service_id.lower()
    pins = binding.get("source_sha256")
    required = {
        f"grpo_workstation_lab/orchestration/{suffix}_promote.py",
        f"grpo_workstation_lab/adapters/{suffix}_attest.py",
        f"grpo_workstation_lab/adapters/{suffix}_launcher.py",
    }
    if not isinstance(pins, dict) or set(pins) != required:
        raise RuntimeError("Reviewed QAT service source pins are incomplete")
    for relative, expected in pins.items():
        if (not isinstance(relative, str) or not relative.startswith("grpo_workstation_lab/")
                or ".." in Path(relative).parts
                or (ROOT / relative).is_symlink() or not (ROOT / relative).is_file()
                or not isinstance(expected, str)
                or re.fullmatch(r"[0-9a-f]{64}", expected) is None
                or sha(ROOT / relative) != expected):
            raise RuntimeError("Reviewed QAT service source pin differs")
    unit = f"grpo-lab-{str(service_id).lower()}.service"
    if (req.get("artifact_root") != str(service_root)
            or len(req.get("gpu_uuids") or []) != 3
            or set(req.get("gpu_uuids") or []) != UUIDS
            or req.get("ports") != [8023] or req.get("docker_slots") != 0
            or req.get("timeout_seconds", 0) < 3600):
        raise RuntimeError("Bounded QAT service resource contract differs")
    argv = config.get("argv")
    if (config.get("experiment_id") != service_id
            or not isinstance(argv, list) or len(argv) < 3
            or argv[1:3] != ["serve", str(MODEL)]
            or _option(argv, "--served-model-name") != ALIAS
            or _option(argv, "--host") != "127.0.0.1"
            or _option(argv, "--port") != "8023"
            or _option(argv, "--pipeline-parallel-size") != "3"
            or _option(argv, "--max-model-len") != "32768"
            or _option(argv, "--logprobs-mode") != "raw_logprobs"
            or _option(argv, "--max-lora-rank") != "32"
            or "--no-async-scheduling" not in argv
            or "--lora-modules" in argv):
        raise RuntimeError("Live QAT serving config differs")
    if (attestation.get("status") != "live_selected_resident_identity_pass"
            or attestation.get("attestation_limit") !=
            "selected_resident_bytes_and_quant_structure_not_full_resident_equivalence"
            or attestation.get("unit") != unit
            or attestation.get("checkpoint_full_sha256_prior_preflight") != WEIGHT_SHA
            or attestation.get("server_config_sha256") != sha(service_root / "server_config.json")
            or attestation.get("service_manifest_sha256") != sha(service_root / "manifest.json")
            or len(attestation.get("workers") or []) != 3
            or attestation.get("invocation_id") is None):
        raise RuntimeError("Selected resident QAT attestation differs")
    if (promotion.get("schema_version") != 1
            or promotion.get("status") != "promoted"
            or promotion.get("unit") != unit
            or promotion.get("invocation_id") != attestation["invocation_id"]
            or promotion.get("main_pid") != attestation.get("main_pid")
            or promotion.get("worker_count") != 3
            or promotion.get("attestation_sha256") !=
            sha(service_root / "pre_request_attestation.json")):
        raise RuntimeError("QAT promotion is absent or not linked to attestation")
    own_req = own_manifest.get("resource_request") or {}
    if (own_req.get("uses_live_service") != unit
            or own_req.get("gpu_uuids") != [] or own_req.get("ports") != []
            or own_req.get("docker_slots") != 1
            or own_req.get("timeout_seconds") != 3600):
        raise RuntimeError("OpenScience one-slot service dependency differs")
    return service_id, unit


def _duration_us(value: str) -> int:
    if value in {"infinity", ""}:
        raise RuntimeError("Service has no bounded runtime cap")
    pieces = re.findall(r"(\d+)(h|min|ms|us|s)", value)
    if not pieces or "".join(number + unit for number, unit in pieces) != value.replace(" ", ""):
        raise RuntimeError("Unknown systemd service runtime unit")
    scale = {"h": 3_600_000_000, "min": 60_000_000, "s": 1_000_000,
             "ms": 1000, "us": 1}
    return sum(int(number) * scale[unit] for number, unit in pieces)


def attest(plan: dict, *, require_own_lease: bool = True,
           require_full_lifetime: bool = False) -> dict:
    """Re-read all live identities; never accept a saved alias as service proof."""
    service_root = Path(plan["service_root"]).resolve()
    if not service_root.is_relative_to(SERVICE_ROOT.resolve()) or service_root == SERVICE_ROOT.resolve():
        raise RuntimeError("Service artifact is outside the QAT lab")
    manifest_path = service_root / "manifest.json"
    config_path = service_root / "server_config.json"
    attestation_path = service_root / "pre_request_attestation.json"
    promotion_path = service_root / "promotion.json"
    manifest = json.loads(manifest_path.read_text())
    config = json.loads(config_path.read_text())
    attestation = private_json(attestation_path)
    promotion = private_json(promotion_path)
    preflight_path = service_root / "model_full_hash_preflight.json"
    preflight = private_json(preflight_path)
    weight_info = (MODEL / "model.safetensors").stat()
    if (sha(preflight_path) != attestation.get("checkpoint_full_hash_preflight_sha256")
            or preflight.get("sha256") != WEIGHT_SHA
            or preflight.get("path") != str(MODEL / "model.safetensors")
            or (preflight.get("device"), preflight.get("inode"), preflight.get("size_bytes"),
                preflight.get("mtime_ns")) !=
               (weight_info.st_dev, weight_info.st_ino, weight_info.st_size, weight_info.st_mtime_ns)):
        raise RuntimeError("QAT checkpoint full-hash preflight identity changed")
    own_manifest_path = Path(plan["task_manifest_path"]).resolve()
    own_manifest = json.loads(own_manifest_path.read_text())
    if own_manifest.get("status") != "independently_reviewed_live_candidate":
        raise RuntimeError("OpenScience task manifest is not approved for live admission")
    own_command = own_manifest.get("command") or []
    if ("--execute" not in own_command
            or str(ROOT / "openscience_workstation_lab/adapters/run_one_openscience_v18.py") not in own_command
            or "GRPO_LAB_BOUNDED_DOCKER=1" not in own_command
            or _option(own_command, "--service-root") != str(service_root)
            or _option(own_command, "--server-config") != str(config_path)
            or _option(own_command, "--task-manifest") != str(own_manifest_path)
            or _option(own_command, "--output-dir") != plan["output_dir"]):
        raise RuntimeError("Task lease command differs from reviewed OpenScience invocation")
    service_id, unit = validate_contract(manifest, attestation, config, service_root,
                                         own_manifest, promotion)
    req = manifest["resource_request"]
    if (sha(manifest_path) != plan["service_manifest_sha256"]
            or sha(config_path) != plan["server_config_sha256"]
            or sha(attestation_path) != plan["service_attestation_sha256"]
            or sha(promotion_path) != plan["service_promotion_sha256"]
            or sha(own_manifest_path) != plan["task_manifest_sha256"]):
        raise RuntimeError("Frozen service or task artifact changed")
    state = json.loads(STATE.read_text())
    service_leases = [row for row in state["active_lab_jobs"] if row.get("id") == service_id]
    if (len(service_leases) != 1 or service_leases[0].get("unit") != unit
            or service_leases[0].get("main_pid_at_launch") != str(attestation["main_pid"])):
        raise RuntimeError("Exact service has no active shared lease")
    if require_own_lease:
        own_id = own_manifest["id"]
        own_unit = f"grpo-lab-{own_id.lower()}.service"
        task_leases = [row for row in state["active_lab_jobs"] if row.get("id") == own_id]
        task_owner = task_identity(own_id)
        if not task_leases:
            raise TaskLeasePending("Exact one-Docker-slot task lease is absent")
        if (len(task_leases) != 1 or task_leases[0].get("unit") != own_unit
                or task_leases[0].get("docker_slots") != 1
                or task_leases[0].get("main_pid_at_launch") != str(task_owner["pid"])):
            raise RuntimeError("Exact one-Docker-slot task lease differs")
    properties = show(unit)
    invocation = attestation["invocation_id"]
    main = attestation["main_pid"]
    cgroup = attestation["control_group"]
    if (properties.get("ActiveState") != "active"
            or properties.get("InvocationID") != invocation
            or properties.get("MainPID") != str(main)
            or properties.get("ControlGroup") != cgroup
            or unit not in Path(cgroup).parts
            or not re.fullmatch(r"[0-9a-f]{32}", invocation)):
        raise RuntimeError("Live QAT service invocation changed or stopped")
    if require_full_lifetime:
        try:
            cap = _duration_us(properties["RuntimeMaxUSec"])
            entered = int(properties["ActiveEnterTimestampMonotonic"])
        except (KeyError, ValueError) as exc:
            raise RuntimeError("Service lifetime cap unavailable") from exc
        if cap != req["timeout_seconds"] * 1_000_000:
            raise RuntimeError("Live service runtime cap differs from lease manifest")
        remaining = (entered + cap - time.clock_gettime_ns(time.CLOCK_MONOTONIC) // 1000) / 1_000_000
        if remaining < own_manifest["resource_request"]["timeout_seconds"] + 90:
            raise RuntimeError("Live QAT service cannot outlive bounded OpenScience task")
    members = cgroup_members(cgroup)
    if main not in members or start_ticks(main) != attestation.get("main_start_ticks"):
        raise RuntimeError("Live QAT frontend PID was replaced")
    cmdline = proc_argv(main)
    # The reviewed parent helper permits the console-script exec transition.
    python = str(ROOT / "benchmarks/.venv/bin/python")
    if cmdline not in (config["argv"], [python, *config["argv"]]):
        raise RuntimeError("Live QAT frontend command differs from frozen config")
    compute = compute_workers()
    selected = {pid: uuid for pid, uuid in compute.items() if uuid in UUIDS}
    if len(selected) != 3 or set(selected.values()) != UUIDS or not set(selected) <= members:
        raise RuntimeError("Live QAT PP worker set differs")
    observed = []
    if {worker.get("pp_rank") for worker in attestation["workers"]} != {0, 1, 2}:
        raise RuntimeError("Selected resident PP ranks differ")
    for worker in attestation["workers"]:
        pid, uuid = worker.get("pid"), worker.get("gpu_uuid")
        if (not isinstance(pid, int) or selected.get(pid) != uuid
                or start_ticks(pid) != worker.get("start_ticks")):
            raise RuntimeError("Live QAT PP worker PID was replaced")
        resident_path = service_root / "resident" / f"resident-pp{worker['pp_rank']}-{pid}.json"
        resident = private_json(resident_path)
        source, selected_expected = expected_selected(worker["pp_rank"])
        if (sha(resident_path) != worker.get("resident_sha256")
                or resident.get("max_model_len") != 32768
                or resident.get("pid") != pid
                or resident.get("invocation_id") != invocation
                or resident.get("pp_rank") != worker["pp_rank"]
                or resident.get("checkpoint") != source
                or resident.get("selected_tensors") != selected_expected
                or resident.get("policy_version") != "base"
                or resident.get("quant_config_name") != "compressed-tensors"
                or resident.get("quant_scheme") !=
                "vllm.model_executor.layers.quantization.compressed_tensors.schemes.compressed_tensors_wNa16.CompressedTensorsWNA16"
                or resident.get("quant_kernel") !=
                "vllm.model_executor.kernels.linear.mixed_precision.marlin.MarlinLinearKernel"
                or resident.get("packed_dtype") != "torch.int32"
                or resident.get("scale_dtype") != "torch.bfloat16"
                or resident.get("full_resident_weight_equivalence_verified") is not False):
            raise RuntimeError("Live QAT resident provenance differs")
        observed.append({"pid": pid, "uuid": uuid, "start_ticks": worker["start_ticks"],
                         "resident_sha256": worker["resident_sha256"]})
    if loopback_listener_owner(members) != main:
        raise RuntimeError("Loopback model listener owner changed")
    return {"service_id": service_id, "unit": unit, "invocation_id": invocation,
            "main_pid": main, "workers": observed, "attestation_sha256": sha(attestation_path),
            "promotion_sha256": sha(promotion_path),
            "task_owner": task_owner if require_own_lease else None,
            "limit": attestation["attestation_limit"]}


def await_initial_attestation(plan: dict, *, timeout_seconds: float = 10,
                              poll_seconds: float = 0.1) -> dict:
    """Wait only for the exact scheduler lease while the task unit identity stays fixed."""
    own_id = json.loads(Path(plan["task_manifest_path"]).read_text())["id"]
    baseline = task_identity(own_id)
    deadline = time.monotonic() + timeout_seconds
    while True:
        if task_identity(own_id) != baseline:
            raise RuntimeError("Task unit changed during lease-arrival handshake")
        try:
            result = attest(plan, require_full_lifetime=True)
        except TaskLeasePending:
            if time.monotonic() >= deadline:
                raise RuntimeError("Exact task lease did not arrive within bounded handshake")
            time.sleep(poll_seconds)
            continue
        if result["task_owner"] != baseline:
            raise RuntimeError("Task unit changed during lease-arrival handshake")
        return result
