"""Read-only live identity gate for the frozen NATURAL17 PP3 service.

Only selected resident tensor bytes are witnessed. The prior full-file hash is
bound to the same inode/size/mtime; this does not prove all resident weights.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import subprocess
import time

from server_worker_identity import _compute_map, _members, _process
from vllm30_v2_activation_v5 import LAB_HELPER_PINS, PINNED, STAGED, VERSION, validate_lab_helpers, validate_pins
from vllm30_v2_natural17_resident_launcher_v1 import (
    ARTIFACT, MODEL, PINNED_SHA256, ROOT, UNIT, verify_preflight,
)
from vllm30_v2_natural17_actor_v1 import (
    PROMPT_SHA as ACTOR_PROMPT_SHA, compact, frozen_requests, require_complete_action,
)
from vllm30_v2_capture_tap_v2 import bind_captured_completion
from vllm30_v2_resident_identity_v3 import (
    EXPECTED_WEIGHT_SHA256, VLLM_PINS, VLLM_ROOT, check_small_source_pins,
    selected_safetensors,
)


UUIDS = (
    "GPU-c919cc4d-df44-8633-7870-f4f1ac6b21e4",
    "GPU-5e863c21-e0f3-44d3-5f6e-806a9e1efb67",
    "GPU-1738707b-dfa6-96df-839a-a291d4272011",
)
PROMPT_SHA = "73ac79a2029f37039cd84ec4f7296758863979867087e93f0d8d7e93788d926e"
WORKER_MODULE = "vllm.v1.worker.gpu.model_runner"
PRE_SHA = PINNED_SHA256["grpo_workstation_lab/experiments/VLLM30V2NATURAL17/model_full_hash_preflight.json"]
ACTOR_PLAN_SHA = "43e1aafe2d0c3919f8e25ab2eb4fb57f9c2750ac0747b7ab6c4804d1c331df04"
CGROUP = f"/user.slice/user-{os.getuid()}.slice/user@{os.getuid()}.service/app.slice/{UNIT}"


def _sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _json(path: Path) -> tuple[dict, str]:
    info = path.lstat()
    if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or
            stat.S_IMODE(info.st_mode) != 0o600 or info.st_size > 131072):
        raise ValueError(f"missing, foreign, or oversized receipt: {path}")
    raw = path.read_bytes()
    if len(raw) != info.st_size:
        raise ValueError(f"receipt changed during read: {path}")
    row = json.loads(raw)
    if not isinstance(row, dict):
        raise ValueError(f"receipt is not an object: {path}")
    return row, _sha(raw)


def _one(directory: Path, pattern: str, *, pid: int | None = None) -> tuple[dict, str]:
    matches = list(directory.glob(pattern))
    if len(matches) != 1:
        raise ValueError(f"expected exactly one receipt: {directory / pattern}; found {len(matches)}")
    row, digest = _json(matches[0])
    if pid is not None and row.get("pid") != pid:
        raise ValueError(f"receipt PID differs: {matches[0]}")
    return row, digest


def _receipt_process(row: dict, process: dict, invocation: str, boot: str | None = None) -> None:
    if (row.get("pid") != process["pid"] or row.get("invocation_id") != invocation or
            (boot is not None and row.get("boot_id") != boot) or
            not isinstance(row.get("time_ns"), int) or
            row["time_ns"] < process["start_time_ns"] - 2_000_000_000):
        raise ValueError("receipt has stale/foreign process, boot, or invocation identity")


def _expected_selected(rank: int) -> tuple[dict, list[dict]]:
    index = 20 * rank
    prefix = f"model.language_model.layers.{index}."
    names = (prefix + "input_layernorm.weight",
             prefix + "post_attention_layernorm.weight",
             prefix + "self_attn.o_proj.weight_shape")
    source, slices = selected_safetensors(MODEL / "model.safetensors", names)
    expected = [{"source_name": name,
                 "resident_name": name.replace("model.language_model.", "language_model.model."),
                 "dtype": slices[name]["dtype"], "shape": slices[name]["shape"],
                 "sha256": slices[name]["sha256"], "byte_equal": True,
                 "requires_grad": index < 2}
                for index, name in enumerate(names)]
    return source, expected


def _local_pins() -> dict:
    if _sha((ARTIFACT / "model_full_hash_preflight.json").read_bytes()) != PRE_SHA:
        raise ValueError("full-hash preflight receipt changed")
    preflight = verify_preflight()  # stat/identity only; never rehash 23 GB here
    if preflight["sha256"] != EXPECTED_WEIGHT_SHA256:
        raise ValueError("checkpoint full-hash preflight differs")
    if _sha((ARTIFACT / "actor_control_plan.json").read_bytes()) != ACTOR_PLAN_SHA:
        raise ValueError("frozen actor control plan changed")
    validate_pins(VLLM_ROOT.parent, STAGED)
    validate_lab_helpers(ROOT / "grpo_workstation_lab/adapters")
    installed = check_small_source_pins(VLLM_ROOT)
    return {"preflight": preflight, "installed": installed}


def _private_dir(path: Path) -> None:
    info = path.lstat()
    if (not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or
            stat.S_IMODE(info.st_mode) != 0o700):
        raise ValueError(f"NATURAL17 receipt directory is not private: {path}")


def attest_pre(*, properties: dict, members: set[int], compute: dict[int, str],
               processes: dict[int, dict], artifact: Path = ARTIFACT,
               check_local: bool = True, require_no_request: bool = True,
               listener_owners: set[int] | None = None) -> dict:
    """Validate injectable live snapshots and on-disk receipts before actor admission."""
    if artifact.resolve() != ARTIFACT.resolve() and check_local:
        raise ValueError("production attestation root differs")
    invocation = properties.get("InvocationID")
    main = int(properties.get("MainPID", "0"))
    if (properties.get("ActiveState") != "active" or properties.get("ControlGroup") != CGROUP or
            not isinstance(invocation, str) or re.fullmatch(r"[0-9a-fA-F]{32}", invocation) is None or
            main not in members or set(processes) != members):
        raise ValueError("unit properties, invocation, or process membership differ")
    for pid, process in processes.items():
        if (process.get("pid") != pid or process.get("start_ticks", 0) <= 0 or
                not isinstance(process.get("start_time_ns"), int) or
                not any(line == f"0::{CGROUP}" or line.startswith(f"0::{CGROUP}/")
                        for line in process.get("cgroup", []))):
            raise ValueError("live process identity or cgroup differs")
    selected = {pid: uuid for pid, uuid in compute.items() if uuid in UUIDS}
    if (len(selected) != 3 or set(selected.values()) != set(UUIDS) or
            any(pid not in members for pid in selected)):
        raise ValueError("missing, foreign, or duplicated selected GPU worker")
    resident_dir = artifact / "resident"
    imports_dir = artifact / "imports"
    if check_local:
        for directory in (artifact, resident_dir, imports_dir, artifact / "capture"):
            _private_dir(directory)
    if (list(resident_dir.glob("guard-failure-*.json")) or
            len(list(resident_dir.glob("resident-*.json"))) != 3 or
            (require_no_request and list(resident_dir.glob("request-*.json")))):
        raise ValueError("resident count differs or request already admitted")
    if require_no_request and (any((artifact / name).exists() for name in (
            "tokenize.request.body", "tokenize.response.body", "action.request.body",
            "action.response.body", "natural_join.json")) or
            ((artifact / "actor.log").exists() and (artifact / "actor.log").stat().st_size)):
        raise ValueError("actor attempt already left an artifact")
    if listener_owners is not None and (not listener_owners or not listener_owners <= members):
        raise ValueError("exact loopback listener owner is outside live unit")
    pins = _local_pins() if check_local else None
    workers = []
    for rank, uuid in enumerate(UUIDS):
        pid = next(pid for pid, value in selected.items() if value == uuid)
        process = processes[pid]
        resident, resident_sha = _one(resident_dir, f"resident-pp{rank}-{pid}.json", pid=pid)
        boot = resident.get("boot_id")
        if not isinstance(boot, str) or re.fullmatch(r"[0-9a-f]{16}", boot) is None:
            raise ValueError("resident boot ID invalid")
        _receipt_process(resident, process, invocation, boot)
        activation, activation_sha = _one(imports_dir, f"activate-{pid}-{boot}.json", pid=pid)
        _receipt_process(activation, process, invocation, boot)
        module, module_sha = _one(imports_dir,
                                  f"import-{pid}-{boot}-{WORKER_MODULE.replace('.', '_')}.json", pid=pid)
        _receipt_process(module, process, invocation, boot)
        relative, installed_sha, staged_sha = PINNED[WORKER_MODULE]
        if (activation.get("event") != "overlay_activated" or
                activation.get("vllm_version") != VERSION or
                activation.get("installed_root") != str(VLLM_ROOT.parent.resolve()) or
                activation.get("staged_root") != str(STAGED.resolve()) or
                activation.get("lab_helper_sha256") != LAB_HELPER_PINS or
                module.get("event") != "module_imported" or module.get("module") != WORKER_MODULE or
                module.get("module_file") != str((STAGED / relative).resolve()) or
                module.get("installed_sha256") != installed_sha or
                module.get("staged_sha256") != staged_sha or
                module.get("vllm_version") != VERSION):
            raise ValueError("activation or staged import source differs")
        if (resident.get("schema_version") != 1 or
                resident.get("level") != "selected_resident_bytes_and_quant_structure" or
                resident.get("pp_rank") != rank or resident.get("pp_layers") != [rank * 20, (rank + 1) * 20] or
                resident.get("model_class") != "vllm.model_executor.models.gemma4_mm.Gemma4ForConditionalGeneration" or
                resident.get("language_model_class") != "vllm.model_executor.models.gemma4.Gemma4ForCausalLM" or
                resident.get("text_model_class") != "vllm.model_executor.models.gemma4.Gemma4Model" or
                resident.get("quant_config_class") !=
                "vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors.CompressedTensorsConfig" or
                resident.get("quant_config_name") != "compressed-tensors" or
                resident.get("policy_version") != "base" or resident.get("lora_rank_capacity") != 32 or
                resident.get("loaded_lora_adapter_ids") != [] or
                resident.get("actual_request_lora_checked") is not False or
                resident.get("quant_scheme") !=
                "vllm.model_executor.layers.quantization.compressed_tensors.schemes.compressed_tensors_wNa16.CompressedTensorsWNA16" or
                resident.get("quant_kernel") !=
                "vllm.model_executor.kernels.linear.mixed_precision.marlin.MarlinLinearKernel" or
                resident.get("packed_dtype") != "torch.int32" or
                resident.get("scale_dtype") != "torch.bfloat16" or
                resident.get("packed_requires_grad") is not False or
                resident.get("scale_requires_grad") is not False or
                resident.get("weight_shape_requires_grad") is not False or
                set(resident.get("quant_samples", {})) != {"packed", "scale"} or
                not resident.get("packed_shape") or not resident.get("scale_shape")):
            raise ValueError("resident QAT/base/LoRA/PP metadata differs")
        if check_local:
            source, expected = _expected_selected(rank)
            if (resident.get("checkpoint") != source or
                    resident.get("selected_tensors") != expected or
                    resident.get("installed_source_sha256") != pins["installed"] or
                    resident.get("full_resident_weight_equivalence_verified") is not False):
                raise ValueError("selected resident/source fingerprint or provenance differs")
        workers.append({"pp_rank": rank, "pid": pid, "start_ticks": process["start_ticks"],
                        "gpu_uuid": uuid, "boot_id": boot,
                        "resident_sha256": resident_sha,
                        "activation_sha256": activation_sha,
                        "worker_import_sha256": module_sha,
                        "selected_tensors": resident.get("selected_tensors"),
                        "quant_samples": resident.get("quant_samples")})
    return {"schema_version": 1, "phase": "pre_request", "status": "live_selected_resident_identity_pass",
            "attestation_limit": "selected_resident_bytes_and_quant_structure_not_full_resident_equivalence",
            "unit": UNIT, "control_group": CGROUP, "invocation_id": invocation,
            "main_pid": main, "main_start_ticks": processes[main]["start_ticks"],
            "listener_owner_pids": sorted(listener_owners) if listener_owners is not None else None,
            "unit_processes": [{"pid": pid, "start_ticks": processes[pid]["start_ticks"],
                                "start_time_ns": processes[pid]["start_time_ns"]}
                               for pid in sorted(members)],
            "checkpoint_full_hash_preflight_sha256": PRE_SHA,
            "actor_control_plan_sha256": ACTOR_PLAN_SHA,
            "checkpoint_full_sha256_prior_preflight": EXPECTED_WEIGHT_SHA256,
            "workers": workers}


def _loopback_listener_owners(members: set[int]) -> set[int]:
    matches = []
    for line in Path("/proc/net/tcp").read_text().splitlines()[1:]:
        columns = line.split()
        if len(columns) >= 10 and columns[1] == "0100007F:1F57" and columns[3] == "0A":
            matches.append(columns[9])
    if len(matches) != 1:
        raise ValueError("expected exactly one 127.0.0.1:8023 LISTEN socket")
    target = f"socket:[{matches[0]}]"
    owners = set()
    for pid in members:
        fd_dir = Path("/proc") / str(pid) / "fd"
        for fd in fd_dir.iterdir():
            try:
                if os.readlink(fd) == target:
                    owners.add(pid)
            except FileNotFoundError:
                continue
    if not owners:
        raise ValueError("NATURAL17 unit does not own exact loopback listener")
    return owners


def live_snapshot() -> tuple[dict, set[int], dict[int, str], dict[int, dict], set[int]]:
    show = subprocess.run(["systemctl", "--user", "show", UNIT, "-p", "ActiveState",
                           "-p", "ControlGroup", "-p", "InvocationID", "-p", "MainPID"],
                          check=True, capture_output=True, text=True, timeout=10)
    properties = dict(line.split("=", 1) for line in show.stdout.splitlines() if "=" in line)
    members = _members(Path("/sys/fs/cgroup") / CGROUP.lstrip("/"))
    smi = subprocess.run(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader"],
                         check=True, capture_output=True, text=True, timeout=10)
    compute = _compute_map(smi.stdout)
    from vllm30_v2_natural4_boot_clock_v1 import process_start_epoch_ns
    wall_ns = time.time_ns()
    boottime_ns = time.clock_gettime_ns(7)
    hz = os.sysconf("SC_CLK_TCK")
    processes = {}
    for pid in members:
        row = _process(pid, Path("/proc"))
        row["start_time_ns"] = process_start_epoch_ns(
            row["start_ticks"], wall_ns=wall_ns, boottime_ns=boottime_ns, hz=hz)
        processes[pid] = row
    return properties, members, compute, processes, _loopback_listener_owners(members)


def attest_live_pre(*, require_no_request: bool = True) -> dict:
    snapshot = live_snapshot()
    result = attest_pre(properties=snapshot[0], members=snapshot[1],
                        compute=snapshot[2], processes=snapshot[3],
                        listener_owners=snapshot[4], require_no_request=require_no_request)
    next_snapshot = live_snapshot()
    if snapshot != next_snapshot:
        # start_time_ns derives from wall clock and may vary slightly; compare
        # the stable fields rather than its reconstruction offset.
        def stable(value):
            properties, members, compute, processes, listener_owners = value
            return (properties, members, compute,
                    {pid: {k: v for k, v in row.items() if k != "start_time_ns"}
                     for pid, row in processes.items()}, listener_owners)
        if stable(snapshot) != stable(next_snapshot):
            raise ValueError("unit, cgroup, PID start, or GPU process changed during attestation")
    return result


def verify_all_pp_native_finish(*, resident_dir: Path, now: dict, requests: list[dict], native: str) -> list[dict]:
    post_paths = list(resident_dir.glob("post-request-*.json"))
    if len(post_paths) != 3:
        raise ValueError("expected exactly three all-PP native finish receipts")
    post_rows = []
    for worker, request in zip(now["workers"], requests, strict=True):
        rank, pid = worker["pp_rank"], worker["pid"]
        post, post_sha = _one(resident_dir, f"post-request-pp{rank}-{pid}-*.json", pid=pid)
        expected_file = f"post-request-pp{rank}-{pid}-{_sha(native.encode())}.json"
        if (expected_file not in {path.name for path in post_paths} or
                post.get("schema_version") != 1 or
                post.get("event") != "selected_base_unchanged_after_native_finish" or
                post.get("pp_rank") != rank or post.get("boot_id") != worker["boot_id"] or
                post.get("invocation_id") != now["invocation_id"] or
                post.get("native_request_id") != native or
                not isinstance(request.get("time_ns"), int) or
                not isinstance(post.get("time_ns"), int) or
                post["time_ns"] < request["time_ns"] or
                post.get("policy_version") != "base" or
                post.get("loaded_lora_adapter_ids") != [] or
                post.get("selected_base_identity_unchanged") is not True or
                post.get("resident_receipt_sha256") != worker["resident_sha256"] or
                post.get("request_receipt_sha256") != request["receipt_sha256"] or
                post.get("selected_tensors") != worker["selected_tensors"] or
                post.get("quant_samples") != worker["quant_samples"]):
            raise ValueError("native finish selected resident identity differs")
        post_rows.append({"pp_rank": rank, "pid": pid, "receipt_sha256": post_sha})
    return post_rows


def attest_post(*, before: dict, now: dict, artifact: Path = ARTIFACT) -> dict:
    """Join exactly one admitted request across every PP rank and the HTTP actor."""
    if (before.get("phase") != "pre_request" or
            before.get("status") != "live_selected_resident_identity_pass" or
            before.get("workers") != now.get("workers") or
            any(before.get(key) != now.get(key) for key in (
                "unit", "control_group", "invocation_id", "main_pid", "main_start_ticks",
                "listener_owner_pids", "checkpoint_full_hash_preflight_sha256"))):
        raise ValueError("live worker or service identity changed between pre/post")
    resident_dir = artifact / "resident"
    paths = list(resident_dir.glob("request-*.json"))
    if len(paths) != 3:
        raise ValueError("expected exactly three per-PP zero-adapter request receipts")
    rows = []
    for worker in now["workers"]:
        rank, pid, boot = worker["pp_rank"], worker["pid"], worker["boot_id"]
        row, digest = _one(resident_dir, f"request-pp{rank}-{pid}-*.json", pid=pid)
        if (row.get("schema_version") != 1 or row.get("event") != "zero_adapter_request_registered" or
                row.get("pp_rank") != rank or row.get("boot_id") != boot or
                row.get("invocation_id") != now["invocation_id"] or
                row.get("policy_version") != "base" or row.get("lora_request", object()) is not None or
                row.get("loaded_lora_adapter_ids") != [] or
                row.get("resident_receipt_sha256") != worker["resident_sha256"] or
                row.get("prompt_sha256") != ACTOR_PROMPT_SHA or
                row.get("prompt_token_count") != 1302 or
                not isinstance(row.get("native_request_id"), str) or not row["native_request_id"] or
                Path(f"request-pp{rank}-{pid}-{_sha(row['native_request_id'].encode())}.json").name !=
                next(path.name for path in paths if path.name.startswith(f"request-pp{rank}-{pid}-"))):
            raise ValueError("zero-adapter native request receipt differs")
        rows.append({"pp_rank": rank, "pid": pid, "receipt_sha256": digest,
                     "time_ns": row.get("time_ns"),
                     "native_request_id": row["native_request_id"]})
    native = rows[0]["native_request_id"]
    if any(row["native_request_id"] != native for row in rows):
        raise ValueError("PP request IDs differ")
    post_rows = verify_all_pp_native_finish(resident_dir=resident_dir, now=now,
                                            requests=rows, native=native)
    join, join_sha = _json(artifact / "natural_join.json")
    worker_names, terminal_name = join.get("worker_files"), join.get("terminal_file")
    if (not isinstance(worker_names, list) or not 1 <= len(worker_names) <= 1024 or
            any(not isinstance(name, str) or not re.fullmatch(r"worker-[A-Za-z0-9_.-]+\.json", name)
                for name in worker_names) or len(set(worker_names)) != len(worker_names) or
            not isinstance(terminal_name, str) or not re.fullmatch(r"terminal-[A-Za-z0-9_.-]+\.json", terminal_name) or
            {path.name for path in (artifact / "capture").glob("worker-*.json")} != set(worker_names) or
            len(list((artifact / "capture").glob("terminal-*.json"))) != 1):
        raise ValueError("worker/native capture count or path differs")
    steps_and_hashes = [_json(artifact / "capture" / name) for name in worker_names]
    steps = [row for row, _ in steps_and_hashes]
    step_shas = [digest for _, digest in steps_and_hashes]
    if [row.get("position") for row in steps] != list(range(len(steps))):
        raise ValueError("worker position gap or order differs")
    terminal, terminal_sha = _json(artifact / "capture" / terminal_name)
    terminal_pid = terminal.get("pid")
    matching = [row for row in now["unit_processes"] if row["pid"] == terminal_pid]
    if len(matching) != 1:
        raise ValueError("native terminal PID is not a live NATURAL17 unit process")
    terminal_process = {**matching[0], "cgroup": [f"0::{CGROUP}"]}
    activation, _ = _one(artifact / "imports", f"activate-{terminal_pid}-*.json",
                          pid=terminal_pid)
    terminal_boot = activation.get("boot_id")
    _receipt_process(activation, terminal_process, now["invocation_id"], terminal_boot)
    module_name = "vllm.v1.engine.output_processor"
    module, terminal_import_sha = _one(artifact / "imports",
                                       f"import-{terminal_pid}-{terminal_boot}-{module_name.replace('.', '_')}.json",
                                       pid=terminal_pid)
    _receipt_process(module, terminal_process, now["invocation_id"], terminal_boot)
    relative, installed_sha, staged_sha = PINNED[module_name]
    if (module.get("event") != "module_imported" or module.get("module") != module_name or
            module.get("module_file") != str((STAGED / relative).resolve()) or
            module.get("installed_sha256") != installed_sha or
            module.get("staged_sha256") != staged_sha or
            module.get("vllm_version") != VERSION):
        raise ValueError("native terminal staged module import differs")
    if (step_shas != join.get("worker_sha256") or terminal_sha != join.get("terminal_sha256") or
            any(step.get("pid") != now["workers"][-1]["pid"] or
                step.get("native_request_id") != native or
                step.get("prompt_sha256") != PROMPT_SHA for step in steps) or
            terminal.get("native_request_id") != native):
        raise ValueError("actor capture and all-PP native request differ")
    action_http, _ = _json(artifact / "action.http.json")
    request_raw = (artifact / "action.request.body").read_bytes()
    response_raw = (artifact / "action.response.body").read_bytes()
    frozen_tokenize, frozen_action, expected_ids = frozen_requests()
    token_http, _ = _json(artifact / "tokenize.http.json")
    token_request = (artifact / "tokenize.request.body").read_bytes()
    token_response = (artifact / "tokenize.response.body").read_bytes()
    observed = json.loads(token_response)
    if (token_request != compact(frozen_tokenize) or
            token_http.get("status") != 200 or
            token_http.get("request_sha256") != _sha(token_request) or
            token_http.get("response_sha256") != _sha(token_response) or
            observed.get("tokens") != expected_ids or observed.get("count") != 1302 or
            request_raw != compact(frozen_action)):
        raise ValueError("frozen tokenize/action body or live prompt IDs differ")
    if (action_http.get("status") != 200 or action_http.get("request_sha256") != _sha(request_raw) or
            action_http.get("response_sha256") != _sha(response_raw)):
        raise ValueError("HTTP body receipt differs")
    result = bind_captured_completion(steps=steps, terminal=terminal,
                                      request_body=json.loads(request_raw),
                                      response=json.loads(response_raw), http_status=200)
    require_complete_action(result, json.loads(response_raw))
    if result != join.get("result") or result.get("native_request_id") != native:
        raise ValueError("worker/native/HTTP actor join differs")
    return {"schema_version": 1, "phase": "post_request", "status": "all_pp_zero_adapter_join_pass",
            "invocation_id": now["invocation_id"], "native_request_id": native,
            "external_request_id": result["external_request_id"],
            "prompt_sha256": PROMPT_SHA, "requests": rows,
            "post_request_receipts": post_rows,
            "all_pp_post_request_unchanged": True,
            "natural_join_sha256": join_sha, "worker_sha256": step_shas,
            "terminal_sha256": terminal_sha, "terminal_import_sha256": terminal_import_sha,
            "terminal_pid": terminal_pid, "terminal_start_ticks": matching[0]["start_ticks"]}


def _create(path: Path, row: dict) -> None:
    raw = (json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n").encode()
    fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "wb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("pre", "post"), required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--before", type=Path)
    args = parser.parse_args()
    if args.phase == "pre":
        result = attest_live_pre()
    else:
        if args.before is None or args.before.resolve().parent != ARTIFACT.resolve():
            raise ValueError("post requires NATURAL17 pre-request attestation")
        before, before_sha = _json(args.before)
        deadline = time.monotonic() + 15
        while len(list((ARTIFACT / "resident").glob("post-request-*.json"))) < 3:
            if list((ARTIFACT / "resident").glob("guard-failure-*.json")):
                raise ValueError("native finish resident guard failed")
            if time.monotonic() >= deadline:
                raise ValueError("all-PP native finish receipts missing after 15 seconds")
            time.sleep(0.2)
        now = attest_live_pre(require_no_request=False)
        result = attest_post(before=before, now=now)
        result["pre_request_attestation_sha256"] = before_sha
    if args.output:
        if args.output.parent.resolve() != ARTIFACT.resolve():
            raise ValueError("attestation output must be in private NATURAL17 root")
        _create(args.output, result)
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
