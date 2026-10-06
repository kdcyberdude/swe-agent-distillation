"""Final read-only gate before the single NATURAL10 actor request."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat
import subprocess
import sys
import time
from urllib.request import urlopen

from vllm30_v2_natural10_live_witness_v1 import ARTIFACT, CGROUP, UUIDS, UNIT, attest_live_pre, live_snapshot
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "orchestration"))
from vllm30_v2_natural10_promotion_v1 import verify_promotion


ACTOR_PLAN_SHA = "6efa534c0f3c45f4af56b54c31ee316c50ba5b7fb0e252e33900a2deb50535df"
ALIAS = "gemma-4-31b-it-qat-w4a16-ct"
MODEL = Path(__file__).resolve().parents[2] / "models" / ALIAS


def _sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def private(path: Path, mode: int) -> None:
    info = path.lstat()
    if info.st_uid != os.getuid() or stat.S_IMODE(info.st_mode) != mode or (
            not stat.S_ISDIR(info.st_mode) if mode == 0o700 else not stat.S_ISREG(info.st_mode)):
        raise ValueError(f"private actor artifact mode/owner differs: {path}")


def check_actor_plan() -> tuple[dict, str]:
    path = ARTIFACT / "actor_control_plan.json"
    private(path, 0o600)
    raw = path.read_bytes()
    if _sha(raw) != ACTOR_PLAN_SHA:
        raise ValueError("actor control plan changed")
    plan = json.loads(raw)
    if (plan.get("id") != "VLLM30V2NATURAL10" or
            plan.get("server_unit") != UNIT or
            plan.get("actor_runtime_seconds_max") != 360 or
            plan.get("admit_if_server_elapsed_seconds_at_most") != 500 or
            plan.get("server_monitor_stop_seconds") != 895 or
            plan.get("resident_promotion_cutoff_seconds") != 300 or
            plan.get("actor_start_grace_seconds_max") != 30 or
            plan.get("post_attestation_grace_seconds_max") != 30 or
            plan.get("all_pp_native_finish_required") is not True or
            plan.get("one_actor_no_retry") is not True or
            plan.get("argv", [None, None, None])[:3] != [
                "systemd-run", "--user", "--unit=grpo-lab-vllm30v2natural10-actor.service"]):
        raise ValueError("actor time/unit contract differs")
    actor_source = Path(__file__).resolve().parent / "vllm30_v2_natural10_actor_v1.py"
    if plan.get("actor_source_sha256") != _sha(actor_source.read_bytes()):
        raise ValueError("actor source changed after plan freeze")
    for name in ("imports", "capture", "resident"):
        private(ARTIFACT / name, 0o700)
    private(ARTIFACT, 0o700)
    private(ARTIFACT / "actor.log", 0o600)
    if any((ARTIFACT / name).exists() for name in (
            "tokenize.request.body", "action.request.body", "natural_join.json")):
        raise ValueError("actor attempt already started")
    if any((ARTIFACT / "capture").iterdir()) or any(
            (ARTIFACT / "resident").glob("request-*.json")):
        raise ValueError("capture/request receipt exists before actor")
    return plan, _sha(raw)


def check_pressure(cgroup: str, gpu_csv: str) -> dict:
    root = Path("/sys/fs/cgroup") / cgroup.lstrip("/")
    swap = int((root / "memory.swap.current").read_text())
    events = dict(line.split() for line in (root / "memory.events").read_text().splitlines())
    pressure = (root / "memory.pressure").read_text().splitlines()
    full_rows = [line for line in pressure if line.startswith("full ")]
    if swap < 0 or not {"oom", "oom_kill"}.issubset(events) or len(full_rows) != 1:
        raise ValueError("cgroup memory metrics missing")
    avg10 = [field[6:] for field in full_rows[0].split() if field.startswith("avg10=")]
    if len(avg10) != 1:
        raise ValueError("cgroup full-pressure avg10 missing")
    full_avg10 = float(avg10[0])
    if not math.isfinite(full_avg10) or full_avg10 < 0:
        raise ValueError("cgroup full-pressure avg10 invalid")
    mem = dict(line.split(":", 1) for line in Path("/proc/meminfo").read_text().splitlines())
    available = int(mem["MemAvailable"].split()[0])
    if (swap or int(events.get("oom", 0)) or int(events.get("oom_kill", 0)) or
            available < 40 * 1024 * 1024 or full_avg10 >= 1.0):
        raise ValueError("cgroup swap/OOM or host RAM reserve failed")
    free = {}
    for line in gpu_csv.splitlines():
        fields = [part.strip() for part in line.split(",")]
        if len(fields) != 3:
            raise ValueError("malformed GPU free row")
        index, uuid, mib = int(fields[0]), fields[1], int(fields[2])
        if index in (0, 1, 5):
            expected = UUIDS[(0, 1, 5).index(index)]
            if index in free or uuid != expected or mib < 2048:
                raise ValueError("selected GPU UUID/free reserve differs")
            free[index] = mib
    if set(free) != {0, 1, 5}:
        raise ValueError("selected GPU free sample incomplete")
    return {"cgroup_swap_bytes": swap, "cgroup_oom_events": int(events.get("oom", 0)),
            "cgroup_memory_full_avg10": full_avg10,
            "host_mem_available_kib": available, "selected_gpu_free_mib": free}


def check_listener(ss_output: str, members: set[int]) -> list[int]:
    lines = [line for line in ss_output.splitlines() if line.strip()]
    if len(lines) != 1 or not re.search(r"(?:127\.0\.0\.1|\[::1\]):8023\b", lines[0]):
        raise ValueError("exact loopback port-8023 listener missing")
    pids = {int(value) for value in re.findall(r"\bpid=(\d+)\b", lines[0])}
    if not pids or not pids.issubset(members):
        raise ValueError("listener PID outside owned service")
    return sorted(pids)


def check_endpoint(health_status: int, models_status: int, models: dict) -> dict:
    if health_status != 200 or models_status != 200:
        raise ValueError("server endpoint health failed")
    rows = models.get("data")
    if not isinstance(rows, list):
        raise ValueError("models response missing")
    matched = [row for row in rows if row.get("id") == ALIAS]
    if len(matched) != 1 or Path(matched[0].get("root", "")).resolve() != MODEL.resolve():
        raise ValueError("served alias/checkpoint root differs")
    return {"served_alias": ALIAS, "served_root": str(MODEL.resolve()),
            "models_sha256": _sha(json.dumps(models, sort_keys=True).encode())}


def admit(*, pre: dict, properties: dict, members: set[int], processes: dict,
          actor_state: str, ss_output: str, gpu_csv: str, health_status: int,
          models_status: int, models: dict, monotonic_now: float) -> dict:
    plan, plan_sha = check_actor_plan()
    if (pre.get("status") != "live_selected_resident_identity_pass" or
            properties.get("ActiveState") != "active" or
            properties.get("InvocationID") != pre.get("invocation_id") or
            properties.get("ControlGroup") != CGROUP or
            int(properties.get("MainPID", "0")) != pre.get("main_pid") or
            actor_state not in ("inactive", "not-found")):
        raise ValueError("resident or actor/service unit identity differs")
    if any(worker["pid"] not in members or processes[worker["pid"]]["start_ticks"] !=
           worker["start_ticks"] for worker in pre["workers"]):
        raise ValueError("PP worker changed after resident attestation")
    main_start = processes[pre["main_pid"]]["start_ticks"]
    if main_start != pre["main_start_ticks"]:
        raise ValueError("service main PID reused")
    elapsed = monotonic_now - main_start / os.sysconf("SC_CLK_TCK")
    if not 0 <= elapsed <= 500:
        raise ValueError("actor cannot finish within common server deadline")
    listener = check_listener(ss_output, members)
    pressure = check_pressure(CGROUP, gpu_csv)
    endpoint = check_endpoint(health_status, models_status, models)
    return {"schema_version": 1, "status": "pre_actor_admitted", "experiment_id": plan["id"],
            "actor_control_plan_sha256": plan_sha,
            "server_invocation_id": pre["invocation_id"],
            "server_main_pid": pre["main_pid"], "server_main_start_ticks": main_start,
            "elapsed_server_seconds": elapsed, "actor_runtime_seconds_max": 360,
            "listener_pids": listener, "pre_attestation_sha256": _sha(json.dumps(
                pre, sort_keys=True, separators=(",", ":")).encode()),
            **pressure, **endpoint}


def _get(url: str) -> tuple[int, bytes]:
    with urlopen(url, timeout=10) as response:
        return response.status, response.read(1024 * 1024 + 1)


def stable_pre_attestation(row: dict) -> dict:
    # Each capture reconstructs wall start time from CLOCK_BOOTTIME; its
    # nanoseconds can differ slightly while the PID/start ticks stay fixed.
    copy = dict(row)
    copy["unit_processes"] = [
        {key: value for key, value in process.items() if key != "start_time_ns"}
        for process in row.get("unit_processes", [])]
    return copy


def live_admit() -> dict:
    pre = attest_live_pre()
    pre_path = ARTIFACT / "pre_request_attestation.json"
    private(pre_path, 0o600)
    pre_raw = pre_path.read_bytes()
    if stable_pre_attestation(json.loads(pre_raw)) != stable_pre_attestation(pre):
        raise ValueError("saved all-PP pre-request attestation differs from fresh live state")
    properties, members, compute, processes, listener_owners = live_snapshot()
    if set(pre.get("listener_owner_pids", [])) != listener_owners:
        raise ValueError("listener owners changed after saved PP attestation")
    gpu_workers = {uuid: [] for uuid in UUIDS}
    for pid, uuid in compute.items():
        if uuid in gpu_workers:
            gpu_workers[uuid].append({"pid": pid, "start_ticks": processes[pid]["start_ticks"]})
    promotion = verify_promotion(invocation=pre["invocation_id"],
                                 main_pid=pre["main_pid"],
                                 main_start_ticks=pre["main_start_ticks"],
                                 workers=gpu_workers)
    actor = subprocess.run(["systemctl", "--user", "show",
                            "grpo-lab-vllm30v2natural10-actor.service", "-p", "ActiveState"],
                           check=True, capture_output=True, text=True, timeout=5)
    actor_state = actor.stdout.strip().partition("=")[2]
    ss = subprocess.run(["ss", "-ltnpH", "( sport = :8023 )"],
                        check=True, capture_output=True, text=True, timeout=5)
    smi = subprocess.run(["nvidia-smi", "--query-gpu=index,uuid,memory.free",
                          "--format=csv,noheader,nounits"],
                         check=True, capture_output=True, text=True, timeout=5)
    health_status, health = _get("http://127.0.0.1:8023/health")
    models_status, raw = _get("http://127.0.0.1:8023/v1/models")
    if len(health) > 1024 * 1024 or len(raw) > 1024 * 1024:
        raise ValueError("endpoint response exceeds admission bound")
    result = admit(pre=pre, properties=properties, members=members,
                   processes=processes, actor_state=actor_state,
                   ss_output=ss.stdout, gpu_csv=smi.stdout,
                   health_status=health_status, models_status=models_status,
                   models=json.loads(raw), monotonic_now=time.monotonic())
    result["pre_request_receipt_sha256"] = _sha(pre_raw)
    result["resident_promotion_sha256"] = _sha(
        (ARTIFACT / "resident_promotion.json").read_bytes())
    result["resident_promotion_elapsed_seconds"] = promotion["elapsed_seconds"]
    final_properties, final_members, _, final_processes, final_listener_owners = live_snapshot()
    if (properties != final_properties or members != final_members or
            listener_owners != final_listener_owners or
            {pid: row["start_ticks"] for pid, row in processes.items()} !=
            {pid: row["start_ticks"] for pid, row in final_processes.items()}):
        raise ValueError("service process set changed during actor admission")
    return result


def write_live_admission(path: Path) -> dict:
    if path.parent.resolve() != ARTIFACT.resolve():
        raise ValueError("admission receipt must be in NATURAL10 root")
    result = live_admit()
    raw = (json.dumps(result, sort_keys=True, separators=(",", ":")) + "\n").encode()
    fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "wb") as output:
        output.write(raw)
        output.flush()
        os.fsync(output.fileno())
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = write_live_admission(args.output)
    print(json.dumps({"status": result["status"],
                      "server_invocation_id": result["server_invocation_id"],
                      "elapsed_server_seconds": result["elapsed_server_seconds"]}))


if __name__ == "__main__":
    main()
