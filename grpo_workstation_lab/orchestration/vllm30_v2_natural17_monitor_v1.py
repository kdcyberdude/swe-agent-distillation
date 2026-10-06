#!/usr/bin/python3
"""Bounded, exact-unit safety monitor for VLLM30V2NATURAL17."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import signal
import stat
import subprocess
import time

from stack_monitor import System as BaseSystem, atomic_json
from lease_run import systemd_command
from vllm30_v2_natural17_promotion_v1 import (
    CUTOFF_SECONDS, eligible, verify_promotion, write_promotion,
)


LAB = Path(__file__).resolve().parents[1]
OUT = LAB / "experiments/VLLM30V2NATURAL17"
UNIT = "grpo-lab-vllm30v2natural17.service"
UUIDS = (
    "GPU-c919cc4d-df44-8633-7870-f4f1ac6b21e4",
    "GPU-5e863c21-e0f3-44d3-5f6e-806a9e1efb67",
    "GPU-1738707b-dfa6-96df-839a-a291d4272011",
)
INDICES = (0, 1, 5)
POST_ATTESTATION_GRACE_SECONDS = 30
FROZEN_GATES_SHA256 = "c769a64f506f114b3fb2afd274355f383f465f7d050e3b034b8611b09ef705f0"
FROZEN_LAUNCHER_SHA256 = "8460a9b415cf1a4136c7a7ee2e5afc538794ed87ef592899eefe8f31b5a5d41e"
FROZEN_ADMISSION_GUARD_SHA256 = "54de26b3768a8bcc32aa6a2a6503b53c67128ec4c0f261dfbd4f8b3d5845704f"
ACTOR_UNIT = "grpo-lab-vllm30v2natural17-actor.service"
INVOCATION = re.compile(r"invocation ID: ([0-9a-f]{32})")


def actor_cgroup_empty(cgroup: str) -> bool:
    path = Path("/sys/fs/cgroup") / cgroup.lstrip("/") / "cgroup.procs"
    return not path.exists() or not path.read_text().strip()


def actor_pid_start_ticks(pid: int) -> int | None:
    try:
        raw = (Path("/proc") / str(pid) / "stat").read_text()
    except FileNotFoundError:
        return None
    return int(raw.rsplit(") ", 1)[1].split()[19])


def create_receipt(path: Path, row: dict) -> None:
    """Durably reserve a one-shot operation before an external command."""
    raw = (json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n").encode()
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "wb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    directory = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require_gate_sources() -> dict:
    gates_path = OUT / "live_gates_plan.json"
    if gates_path.is_symlink() or sha(gates_path) != FROZEN_GATES_SHA256:
        raise RuntimeError("NATURAL17 live gates changed")
    gates = json.loads(gates_path.read_text())
    sources = (
        ("witness_source_sha256", "vllm30_v2_natural17_live_witness_v1.py"),
        ("admission_source_sha256", "vllm30_v2_natural17_actor_admission_v1.py"),
    )
    for key, filename in sources:
        source = LAB / "adapters" / filename
        if source.is_symlink() or not source.is_file() or sha(source) != gates.get(key):
            raise RuntimeError(f"NATURAL17 gate source changed: {filename}")
    launcher = LAB / "adapters/vllm30_v2_natural17_resident_launcher_v1.py"
    guard = LAB / "adapters/vllm30_v2_natural17_admission_guard_v1.py"
    if (launcher.is_symlink() or sha(launcher) != FROZEN_LAUNCHER_SHA256 or
            guard.is_symlink() or sha(guard) != FROZEN_ADMISSION_GUARD_SHA256):
        raise RuntimeError("NATURAL17 launcher or admission guard changed")
    return gates


def bound_launch() -> tuple[int, str]:
    manifest = json.loads((OUT / "manifest.json").read_text())
    plan = json.loads((OUT / "external_controls_plan.json").read_text())
    launched = json.loads((OUT / "launch.json").read_text())
    outer = json.loads((OUT / "lease_invocation.json").read_text())
    req = manifest["resource_request"]
    if (manifest.get("id") != "VLLM30V2NATURAL17" or
            req.get("gpu_uuids") != list(UUIDS) or
            req.get("physical_gpu_indices") != list(INDICES) or
            req.get("timeout_seconds") != 900 or
            req.get("timeout_stop_seconds") != 90 or
            req.get("terminal_reservation_seconds_estimate") != 1000 or
            req.get("ports") != [8023] or
            req.get("docker_slots") != 0 or
            req.get("cpu_threads") != 8 or
            req.get("host_ram_peak_gib_estimate") != 32 or
            req.get("host_ram_reserve_gib") != 32 or
            req.get("per_gpu_peak_vram_gib_estimate") != 27.5 or
            req.get("per_gpu_reserve_gib") != 2 or
            req.get("disk_free_min_gib") != 100 or
            req.get("disk_output_quota_gib") != 2 or
            Path(req.get("artifact_root", "")).resolve() != OUT.resolve() or
            plan.get("manifest_sha256") != sha(OUT / "manifest.json") or
            plan.get("contract_sha256") != sha(LAB / "configs/vllm30_v2_natural17_contract_v1.json") or
            plan.get("launcher_source_sha256") != sha(LAB / "adapters/vllm30_v2_natural17_resident_launcher_v1.py") or
            plan.get("launcher_source_sha256") != FROZEN_LAUNCHER_SHA256 or
            plan.get("actor_source_sha256") != sha(LAB / "adapters/vllm30_v2_natural17_actor_v1.py") or
            plan.get("actor_plan_sha256") != sha(OUT / "actor_control_plan.json") or
            plan.get("monitor_source_sha256") != sha(Path(__file__)) or
            plan.get("promotion_source_sha256") != sha(LAB / "orchestration/vllm30_v2_natural17_promotion_v1.py") or
            plan.get("live_gates_sha256") != sha(OUT / "live_gates_plan.json") or
            plan.get("live_gates_sha256") != FROZEN_GATES_SHA256 or
            plan.get("admission_guard_source_sha256") != sha(
                LAB / "adapters/vllm30_v2_natural17_admission_guard_v1.py") or
            plan.get("admission_guard_source_sha256") != FROZEN_ADMISSION_GUARD_SHA256 or
            plan.get("resident_promotion_cutoff_seconds") != CUTOFF_SECONDS or
            plan.get("actor_start_grace_seconds_max") != 30 or
            plan.get("post_attestation_grace_seconds_max") != POST_ATTESTATION_GRACE_SECONDS or
            plan.get("short_tmpdir_helper_sha256") != sha(LAB / "adapters/vllm30_v2_natural17_tmp_v1.py") or
            plan.get("terminal_gate_source_sha256") != sha(
                LAB / "orchestration/vllm30_v2_natural17_terminal_v1.py") or
            plan.get("telemetry_source_sha256") != sha(LAB / "orchestration/sample_resource.py") or
            plan.get("lease_source_sha256") != sha(LAB / "orchestration/lease_run.py") or
            plan.get("terminal_reservation") != {
                "service_active_runtime_seconds_max": 900,
                "service_stop_timeout_seconds": 90,
                "parent_reconciliation_margin_seconds": 10,
                "wall_seconds_estimate": 1000,
                "reserved_rtx5090_gpu_seconds_estimate": 3000,
            } or
            any("--property=MemorySwapMax=0" not in plan.get(name, [])
                for name in ("monitor_command", "telemetry_command")) or
            plan.get("gpu_command") != manifest["command"] or
            outer.get("argv") != plan.get("lease_command") or
            outer.get("returncode") != 0):
        raise RuntimeError("frozen V2 natural controls differ")
    systemd = systemd_command(manifest)
    if (plan.get("gpu_systemd_command") != systemd or
            launched.get("argv") != systemd or launched.get("returncode") != 0 or
            launched.get("source_sha256", {}).get(
                "grpo_workstation_lab/experiments/VLLM30V2NATURAL17/manifest.json")
            != sha(OUT / "manifest.json")):
        raise RuntimeError("resolved systemd command differs")
    require_gate_sources()
    lease = json.loads(outer["stdout"].strip())
    pid = int(lease["main_pid_at_launch"])
    if (lease.get("id") != "VLLM30V2NATURAL17" or lease.get("unit") != UNIT or
            lease.get("gpu_uuids") != list(UUIDS) or
            lease.get("artifact_root") != str(OUT) or
            lease.get("timeout_seconds") != 900 or pid <= 1):
        raise RuntimeError("lease receipt identity differs")
    return pid, sha(OUT / "manifest.json")


class System(BaseSystem):
    def __init__(self):
        super().__init__()
        self.unit = UNIT

    def properties(self) -> dict[str, str]:
        raw = subprocess.check_output([
            "systemctl", "--user", "show", UNIT, "-p", "ActiveState",
            "-p", "ControlGroup", "-p", "InvocationID", "-p", "MainPID"],
            text=True, timeout=5)
        return dict(line.split("=", 1) for line in raw.splitlines() if "=" in line)

    def free_and_processes(self, cgroup: str) -> tuple[dict[int, int], dict[str, list[dict]]]:
        raw = subprocess.check_output([
            "nvidia-smi", "--query-gpu=index,uuid,memory.free", "--format=csv,noheader,nounits"],
            text=True, timeout=5)
        free = {}
        for line in raw.splitlines():
            fields = [part.strip() for part in line.split(",")]
            if len(fields) != 3:
                raise RuntimeError("malformed GPU free row")
            index, uuid, mib_text = fields
            index, mib = int(index), int(mib_text)
            if index in INDICES:
                if index in free:
                    raise RuntimeError("duplicate selected GPU")
                if uuid != UUIDS[INDICES.index(index)]:
                    raise RuntimeError("selected GPU index/UUID mapping differs")
                free[index] = mib
        if set(free) != set(INDICES):
            raise RuntimeError("selected GPU free rows missing")
        raw = subprocess.check_output([
            "nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader"],
            text=True, timeout=5)
        workers = {uuid: [] for uuid in UUIDS}
        for line in raw.splitlines():
            fields = [part.strip() for part in line.split(",")]
            if len(fields) != 2:
                raise RuntimeError("malformed GPU compute row")
            uuid, pid_text = fields
            if uuid not in workers:
                continue
            pid = int(pid_text)
            start = self.identity(pid, cgroup)
            if pid <= 1 or start is None:
                raise RuntimeError("unowned selected GPU compute process")
            workers[uuid].append({"pid": pid, "start_ticks": start})
        return free, workers


class Monitor:
    def __init__(self, system: System | None = None):
        self.system = system or System()
        self.receipts = OUT / "monitor_receipts"
        self.binding = None

    def record(self, name: str, **values) -> None:
        atomic_json(self.receipts / name, {"unit": UNIT,
                    "invocation_id": self.binding[0] if self.binding else None, **values})

    def stop(self, reason: str) -> None:
        if self.binding is None:
            raise RuntimeError("cannot stop without exact unit binding")
        path = self.receipts / "stop.json"
        if not path.exists():
            self.record("stop.json", reason=reason, status="intent")
        invocation, cgroup, pid, start = self.binding
        props = self.system.properties()
        if (props.get("ActiveState") != "active" or
                props.get("InvocationID") != invocation or
                props.get("ControlGroup") != cgroup or
                int(props.get("MainPID", "0")) != pid or
                self.system.identity(pid, cgroup) != start):
            raise RuntimeError("owned unit changed before stop")
        try:
            launch = self.receipts / "actor_launch.json"
            if launch.exists():
                self.stop_owned_actor(invocation)
            elif (self.receipts / "actor_launch_attempt.json").exists():
                self.recover_actor_launch(invocation)
        except BaseException as error:
            self.record("actor_cleanup_unresolved.json",
                        reason=f"{type(error).__name__}: {error}")
        self.system.stop(invocation, cgroup)
        self.record("stop.json", reason=reason, status="stopped")

    def stop_owned_actor(self, server_invocation: str) -> None:
        launch = self.receipts / "actor_launch.json"
        self.verify_actor_launch(launch, server_invocation)
        props = self.actor_properties()
        if props.get("ActiveState") != "active":
            return
        owned = json.loads(launch.read_text())
        if (props.get("InvocationID") != owned.get("actor_invocation_id") or
                int(props.get("MainPID", "0")) != owned.get("actor_pid") or
                props.get("ControlGroup") != owned.get("actor_cgroup") or
                self.system.identity(owned["actor_pid"], owned["actor_cgroup"])
                != owned.get("actor_start_ticks")):
            raise ValueError("actor unit changed before exact owned stop")
        result = subprocess.run(["systemctl", "--user", "stop", ACTOR_UNIT],
                                capture_output=True, text=True, timeout=20)
        if result.returncode or self.actor_properties().get("ActiveState") == "active":
            raise RuntimeError("exact owned actor did not stop")

    def recover_actor_launch(self, server_invocation: str) -> None:
        """Never infer ownership from a same-name or same-command unit."""
        attempt = json.loads((self.receipts / "actor_launch_attempt.json").read_text())
        actor_plan = json.loads((OUT / "actor_control_plan.json").read_text())
        command_sha = hashlib.sha256(json.dumps(actor_plan["argv"]).encode()).hexdigest()
        if (attempt.get("server_invocation_id") != server_invocation or
                attempt.get("command_sha256") != command_sha):
            raise ValueError("attempted actor launch belongs to another server")
        props = self.actor_properties()
        terminal = self.receipts / "actor_launch_terminal.json"
        returned = []
        if terminal.exists():
            row = json.loads(terminal.read_text())
            if (row.get("invocation_id") == server_invocation and
                    row.get("returncode") == 0 and isinstance(row.get("stderr"), str)):
                returned = INVOCATION.findall(row["stderr"])
        if len(returned) != 1 or props.get("InvocationID") != returned[0]:
            self.record("actor_cleanup_unresolved.json",
                        reason="attempted actor has no matching returned invocation",
                        observed=props)
            return
        if props.get("ActiveState") not in ("active", "activating"):
            self.record("actor_launch_recovery.json",
                        status="returned_invocation_terminal",
                        actor_invocation_id=returned[0], observed=props)
            return
        actor_pid = int(props.get("MainPID", "0"))
        actor_cgroup = (f"/user.slice/user-{os.getuid()}.slice/"
                        f"user@{os.getuid()}.service/app.slice/{ACTOR_UNIT}")
        start_ticks = self.system.identity(actor_pid, actor_cgroup)
        if (props.get("ActiveState") != "active" or
                props.get("ControlGroup") != actor_cgroup or
                actor_pid <= 1 or start_ticks is None or
                attempt.get("actor_admission_sha256") != sha(OUT / "actor_admission.json")):
            self.record("actor_cleanup_unresolved.json", reason="actor unit ownership unproven",
                        observed=props)
            return
        create_receipt(self.receipts / "actor_launch.json", {
            "server_invocation_id": server_invocation,
            "actor_invocation_id": props["InvocationID"], "actor_pid": actor_pid,
            "actor_start_ticks": start_ticks, "actor_cgroup": actor_cgroup,
            "actor_admission_sha256": attempt["actor_admission_sha256"],
            "recovered_from_attempt": True})
        self.stop_owned_actor(server_invocation)
        self.record("actor_launch_recovery.json", status="exact_actor_stopped")

    def actor_properties(self) -> dict[str, str]:
        raw = subprocess.check_output([
            "systemctl", "--user", "show", ACTOR_UNIT, "-p", "ActiveState",
            "-p", "InvocationID", "-p", "MainPID", "-p", "ControlGroup",
            "-p", "Result"],
            text=True, timeout=5)
        return dict(line.split("=", 1) for line in raw.splitlines() if "=" in line)

    def wait_actor_identity(self, invocation: str) -> tuple[int, str, int]:
        actor_cgroup = (f"/user.slice/user-{os.getuid()}.slice/"
                        f"user@{os.getuid()}.service/app.slice/{ACTOR_UNIT}")
        for attempt in range(10):
            props = self.actor_properties()
            actor_pid = int(props.get("MainPID", "0"))
            if props.get("InvocationID") not in ("", invocation):
                raise ValueError("launched actor invocation changed")
            if (props.get("ActiveState") == "active" and
                    props.get("InvocationID") == invocation and
                    props.get("ControlGroup") == actor_cgroup and actor_pid > 1):
                start = self.system.identity(actor_pid, actor_cgroup)
                if start is not None:
                    return actor_pid, actor_cgroup, start
            if attempt != 9:
                time.sleep(0.2)
        raise ValueError("launched actor identity was not ready")

    def actor_launch_state(self, *, invocation: str, pid: int, start: int,
                           elapsed: float) -> bool:
        """Admit and start one actor from this monitor after exact promotion."""
        if not (OUT / "resident_promotion.json").exists():
            return True
        admission = OUT / "actor_admission.json"
        admission_intent = self.receipts / "admission_attempt.json"
        launch_intent = self.receipts / "actor_launch_attempt.json"
        launch_receipt = self.receipts / "actor_launch.json"
        gates = require_gate_sources()
        if not admission.exists():
            if admission_intent.exists():
                self.stop("actor_admission_interrupted_no_retry")
                return False
            if elapsed > 500:
                self.stop("actor_admission_500s_timeout")
                return False
            command = gates.get("actor_admission_command")
            expected = [str(LAB.parent / "benchmarks/.venv/bin/python"),
                        str(LAB / "adapters/vllm30_v2_natural17_admission_guard_v1.py"),
                        "--output", str(admission)]
            if command != expected:
                raise ValueError("frozen actor admission command differs")
            create_receipt(admission_intent, {"server_invocation_id": invocation,
                       "server_main_pid": pid, "server_main_start_ticks": start,
                       "command_sha256": hashlib.sha256(json.dumps(command).encode()).hexdigest()})
            try:
                result = subprocess.run(command, capture_output=True, text=True, timeout=40)
            except subprocess.TimeoutExpired:
                self.stop("actor_admission_command_timeout")
                return False
            self.record("admission_terminal.json", returncode=result.returncode,
                        stdout=result.stdout[-2048:], stderr=result.stderr[-2048:])
            if result.returncode or not admission.exists():
                self.stop("actor_admission_failed")
                return False
        elif not admission_intent.exists():
            raise ValueError("actor admission was not monitor initiated")
        intent = json.loads(admission_intent.read_text())
        if (intent.get("server_invocation_id") != invocation or
                intent.get("server_main_pid") != pid or
                intent.get("server_main_start_ticks") != start):
            raise ValueError("actor admission intent binding differs")
        if not self.actor_start_state(elapsed=elapsed, invocation=invocation,
                                      pid=pid, start=start):
            return False
        if (OUT / "actor_start.json").exists():
            if not launch_receipt.exists():
                raise ValueError("actor start without monitor launch receipt")
            self.verify_actor_launch(launch_receipt, invocation)
            return True
        if launch_intent.exists():
            if not launch_receipt.exists():
                self.recover_actor_launch(invocation)
                self.stop("actor_launch_interrupted_no_retry")
                return False
            self.verify_actor_launch(launch_receipt, invocation)
            return True
        elapsed = time.monotonic() - start / os.sysconf("SC_CLK_TCK")
        if elapsed > 470:
            self.stop("actor_launch_insufficient_start_grace")
            return False
        actor_plan = json.loads((OUT / "actor_control_plan.json").read_text())
        if (actor_plan.get("id") != "VLLM30V2NATURAL17" or
                actor_plan.get("actor_runtime_seconds_max") != 360 or
                actor_plan.get("one_actor_no_retry") is not True or
                actor_plan.get("argv") != gates.get("actor_command") or
                actor_plan.get("actor_source_sha256") != sha(
                    LAB / "adapters/vllm30_v2_natural17_actor_v1.py")):
            raise ValueError("actor plan/source changed")
        if self.actor_properties().get("ActiveState") not in ("inactive", "not-found"):
            raise ValueError("actor unit existed before launch")
        command = actor_plan["argv"]
        create_receipt(launch_intent, {"server_invocation_id": invocation,
                       "server_main_pid": pid, "server_main_start_ticks": start,
                       "actor_admission_sha256": sha(admission),
                       "command_sha256": hashlib.sha256(json.dumps(command).encode()).hexdigest()})
        try:
            result = subprocess.run(command, capture_output=True, text=True, timeout=15)
        except subprocess.TimeoutExpired as error:
            self.record("actor_launch_uncertain.json", reason="systemd_run_timeout",
                        stderr=str(error.stderr)[-2048:])
            self.stop("actor_launch_timeout_no_retry")
            return False
        # The shared atomic_json writer uses the service's umask (0002) and
        # produced 0664 here on NATURAL15. This receipt is a private actor
        # ownership proof, so reserve it explicitly with 0600 before parsing.
        create_receipt(self.receipts / "actor_launch_terminal.json",
                       {"unit": UNIT, "invocation_id": self.binding[0],
                        "returncode": result.returncode,
                        "stdout": result.stdout[-2048:],
                        "stderr": result.stderr[-2048:]})
        if result.returncode:
            self.stop("actor_launch_failed_no_retry")
            return False
        found = INVOCATION.findall(result.stderr)
        if len(found) != 1:
            self.stop("actor_launch_invocation_missing_no_retry")
            return False
        actor_pid, actor_cgroup, actor_start = self.wait_actor_identity(found[0])
        create_receipt(launch_receipt, {"server_invocation_id": invocation,
                       "actor_invocation_id": found[0], "actor_pid": actor_pid,
                       "actor_start_ticks": actor_start, "actor_cgroup": actor_cgroup,
                       "actor_admission_sha256": sha(admission)})
        return True

    def verify_actor_launch(self, receipt_path: Path, invocation: str) -> None:
        receipt = json.loads(receipt_path.read_text())
        props = self.actor_properties()
        if (receipt.get("server_invocation_id") != invocation or
                receipt.get("actor_admission_sha256") != sha(OUT / "actor_admission.json") or
                not isinstance(receipt.get("actor_invocation_id"), str) or
                not re.fullmatch(r"[0-9a-f]{32}", receipt["actor_invocation_id"]) or
                not isinstance(receipt.get("actor_pid"), int) or receipt["actor_pid"] <= 1 or
                not isinstance(receipt.get("actor_start_ticks"), int) or
                receipt["actor_start_ticks"] <= 0):
            raise ValueError("actor launch receipt binding differs")
        actor_cgroup = (f"/user.slice/user-{os.getuid()}.slice/"
                        f"user@{os.getuid()}.service/app.slice/{ACTOR_UNIT}")
        if receipt.get("actor_cgroup") != actor_cgroup:
            raise ValueError("actor launch cgroup differs")
        if props.get("InvocationID") not in ("", receipt["actor_invocation_id"]):
            raise ValueError("actor unit invocation changed")
        if props.get("ActiveState") == "active":
            if (props.get("InvocationID") != receipt["actor_invocation_id"] or
                    int(props.get("MainPID", "0")) != receipt["actor_pid"] or
                    props.get("ControlGroup") != actor_cgroup or
                    self.system.identity(receipt["actor_pid"], receipt["actor_cgroup"])
                    != receipt["actor_start_ticks"]):
                raise ValueError("actor launch live PID/cgroup changed")
            return
        if props.get("ActiveState") not in ("inactive", "failed", "not-found"):
            raise ValueError("actor unit is not safely terminal")
        if (props.get("ControlGroup") not in ("", actor_cgroup) or
                int(props.get("MainPID", "0")) != 0 or
                (props.get("ActiveState") == "inactive" and props.get("Result") != "success") or
                (props.get("ActiveState") == "not-found" and props.get("Result") not in ("", None)) or
                props.get("ActiveState") == "failed"):
            raise ValueError("actor terminal unit identity or result differs")
        start_path = OUT / "actor_start.json"
        join_path = OUT / "natural_join.json"
        terminal_path = self.receipts / "actor_launch_terminal.json"
        attempt_path = self.receipts / "actor_launch_attempt.json"
        for path in (receipt_path, start_path, join_path, terminal_path, attempt_path):
            info = path.lstat()
            if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or
                    stat.S_IMODE(info.st_mode) != 0o600):
                raise ValueError("actor terminal evidence is not private")
        started = json.loads(start_path.read_text())
        joined = json.loads(join_path.read_text())
        terminal = json.loads(terminal_path.read_text())
        attempt = json.loads(attempt_path.read_text())
        returned = INVOCATION.findall(terminal.get("stderr", ""))
        action = joined.get("result") or {}
        if (started.get("actor_invocation_id") != receipt["actor_invocation_id"] or
                started.get("actor_pid") != receipt["actor_pid"] or
                started.get("actor_admission_sha256") != receipt["actor_admission_sha256"] or
                started.get("server_invocation_id") != invocation or
                started.get("unit") != ACTOR_UNIT or
                started.get("event") != "actor_started_before_500s" or
                terminal.get("invocation_id") != invocation or
                terminal.get("returncode") != 0 or returned != [receipt["actor_invocation_id"]] or
                attempt.get("server_invocation_id") != invocation or
                attempt.get("actor_admission_sha256") != receipt["actor_admission_sha256"] or
                attempt.get("server_main_pid") != started.get("server_main_pid") or
                attempt.get("server_main_start_ticks") != started.get("server_main_start_ticks") or
                action.get("status") != "complete_neutral_density" or
                not isinstance(action.get("generated_token_ids"), list) or
                not 1 <= len(action["generated_token_ids"]) <= 1024):
            raise ValueError("terminal actor is not bound to a completed join")
        if not actor_cgroup_empty(actor_cgroup):
            raise ValueError("terminal actor cgroup still has processes")
        if actor_pid_start_ticks(receipt["actor_pid"]) == receipt["actor_start_ticks"]:
            raise ValueError("original actor PID still alive")

    def promote_if_ready(self, *, elapsed: float, invocation: str, pid: int,
                         start: int, workers: dict[str, list[dict]]) -> bool:
        if list((OUT / "resident").glob("guard-failure-*.json")):
            self.stop("resident_guard_failure")
            return False
        if (OUT / "resident_promotion.json").exists():
            verify_promotion(invocation=invocation, main_pid=pid,
                             main_start_ticks=start, workers=workers)
            return True
        if elapsed > CUTOFF_SECONDS:
            self.stop("resident_readiness_300s_timeout")
            return False
        if len(list((OUT / "resident").glob("resident-*.json"))) != 3:
            return True
        if not (OUT / "pre_request_attestation.json").exists():
            gates = require_gate_sources()
            expected = [
                str(LAB.parent / "benchmarks/.venv/bin/python"),
                str(LAB / "adapters/vllm30_v2_natural17_live_witness_v1.py"),
                "--phase", "pre", "--output",
                str(OUT / "pre_request_attestation.json"),
            ]
            if gates.get("pre_command") != expected or gates.get("id") != "VLLM30V2NATURAL17":
                raise ValueError("NATURAL17 frozen pre-attestor command differs")
            result = subprocess.run(expected, capture_output=True, text=True, timeout=20)
            if result.returncode != 0:
                first = self.receipts / "promotion_probe_first.json"
                if not first.exists():
                    self.record("promotion_probe_first.json", elapsed_seconds=elapsed,
                                returncode=result.returncode, stderr=result.stderr[-2048:])
                return True  # Listener/model may still be starting; retry until cutoff.
        current_elapsed = time.monotonic() - start / os.sysconf("SC_CLK_TCK")
        row = eligible(invocation=invocation, main_pid=pid,
                       main_start_ticks=start, elapsed_seconds=current_elapsed,
                       workers=workers)
        write_promotion(row)
        self.record("promotion.json", resident_promotion_sha256=sha(OUT / "resident_promotion.json"),
                    elapsed_seconds=current_elapsed, worker_count=3)
        return True

    def actor_start_state(self, *, elapsed: float, invocation: str,
                          pid: int, start: int) -> bool:
        """Bound the parent admission-to-actor gap after resident promotion."""
        admission_path = OUT / "actor_admission.json"
        if not admission_path.exists():
            require_gate_sources()
            if (OUT / "actor_start.json").exists():
                raise ValueError("actor start exists without admission")
            if elapsed > 500:
                self.stop("actor_admission_500s_timeout")
                return False
            return True
        if not (OUT / "resident_promotion.json").is_file():
            raise ValueError("actor admission exists without resident promotion")
        info = admission_path.lstat()
        if not stat.S_ISREG(info.st_mode) or stat.S_IMODE(info.st_mode) != 0o600 or info.st_uid != os.getuid():
            raise ValueError("actor admission receipt is not private")
        admission_raw = admission_path.read_bytes()
        admission = json.loads(admission_raw)
        admitted = admission.get("elapsed_server_seconds", -1)
        if (admission.get("status") != "pre_actor_admitted" or
                admission.get("server_invocation_id") != invocation or
                admission.get("server_main_pid") != pid or
                admission.get("server_main_start_ticks") != start or
                not isinstance(admitted, (int, float)) or not 0 <= admitted <= 500):
            raise ValueError("actor admission binding differs")
        start_path = OUT / "actor_start.json"
        if not start_path.exists():
            if elapsed > min(admitted + 30, 500):
                self.stop("actor_start_grace_or_500s_timeout")
                return False
            return True
        info = start_path.lstat()
        if not stat.S_ISREG(info.st_mode) or stat.S_IMODE(info.st_mode) != 0o600 or info.st_uid != os.getuid():
            raise ValueError("actor start receipt is not private")
        started = json.loads(start_path.read_bytes())
        if (started.get("event") != "actor_started_before_500s" or
                started.get("experiment_id") != "VLLM30V2NATURAL17" or
                started.get("unit") != "grpo-lab-vllm30v2natural17-actor.service" or
                not isinstance(started.get("actor_invocation_id"), str) or
                not started["actor_invocation_id"] or
                started.get("server_unit") != UNIT or
                started.get("server_invocation_id") != invocation or
                started.get("server_main_pid") != pid or
                started.get("server_main_start_ticks") != start or
                started.get("actor_admission_sha256") != hashlib.sha256(admission_raw).hexdigest() or
                not isinstance(started.get("elapsed_server_seconds"), (int, float)) or
                not admitted <= started["elapsed_server_seconds"] <= 500 or
                not isinstance(started.get("actor_pid"), int) or
                started["actor_pid"] <= 1):
            raise ValueError("actor start receipt binding differs")
        return True

    def actor_terminal_state(self) -> bool:
        """Stop the server after an actor exits without its joined receipt."""
        start_path = OUT / "actor_start.json"
        if not start_path.exists() or (OUT / "natural_join.json").exists():
            return True
        start = json.loads(start_path.read_bytes())
        raw = subprocess.check_output([
            "systemctl", "--user", "show", "grpo-lab-vllm30v2natural17-actor.service",
            "-p", "ActiveState", "-p", "InvocationID"], text=True, timeout=5)
        state = dict(line.split("=", 1) for line in raw.splitlines() if "=" in line)
        if state.get("InvocationID") != start.get("actor_invocation_id"):
            self.stop("actor_unit_invocation_changed")
            return False
        if state.get("ActiveState") != "active":
            self.stop("actor_terminated_without_join")
            return False
        return True

    def post_join_state(self, *, invocation: str, cgroup: str) -> bool:
        """Run one pinned post witness while sampling owned-service health."""
        join_path = OUT / "natural_join.json"
        if not join_path.exists():
            return True
        join_info = join_path.lstat()
        if (not stat.S_ISREG(join_info.st_mode) or
                stat.S_IMODE(join_info.st_mode) != 0o600 or
                join_info.st_uid != os.getuid()):
            raise ValueError("natural join receipt is not private")
        join_sha = sha(join_path)
        seen_path = self.receipts / "join_seen.json"
        if seen_path.exists():
            seen = json.loads(seen_path.read_text())
            if seen.get("invocation_id") != invocation or seen.get("join_sha256") != join_sha:
                raise ValueError("natural join monitor binding changed")
        else:
            self.record("join_seen.json", join_sha256=join_sha,
                        monotonic_ns=time.monotonic_ns())
            seen = json.loads(seen_path.read_text())
        post_path = OUT / "post_request_attestation.json"
        started_path = self.receipts / "post_probe_started.json"
        if not post_path.exists():
            if started_path.exists():
                self.stop("post_probe_interrupted_without_receipt")
                return False  # A restarted monitor never issues a second probe.
            gates = require_gate_sources()
            expected = [
                str(LAB.parent / "benchmarks/.venv/bin/python"),
                str(LAB / "adapters/vllm30_v2_natural17_live_witness_v1.py"),
                "--phase", "post", "--before",
                str(OUT / "pre_request_attestation.json"),
                "--output", str(post_path),
            ]
            if gates.get("id") != "VLLM30V2NATURAL17" or gates.get("post_command") != expected:
                raise ValueError("NATURAL17 frozen post-attestor command differs")
            self.record("post_probe_started.json", join_sha256=join_sha,
                        command_sha256=hashlib.sha256(json.dumps(expected).encode()).hexdigest(),
                        monotonic_ns=time.monotonic_ns())
            process = subprocess.Popen(expected, stdout=subprocess.PIPE,
                                       stderr=subprocess.PIPE, text=True,
                                       start_new_session=True)
            try:
                while process.poll() is None:
                    if (time.monotonic_ns() - seen["monotonic_ns"] >
                            POST_ATTESTATION_GRACE_SECONDS * 1_000_000_000):
                        self.stop("all_pp_post_attestation_30s_timeout")
                        return False
                    reason = self.system.health(cgroup)
                    free, _ = self.system.free_and_processes(cgroup)
                    if reason or any(value < 2048 for value in free.values()) or list(
                            (OUT / "resident").glob("guard-failure-*.json")):
                        self.stop(reason or "post_probe_resource_or_resident_failure")
                        return False
                    time.sleep(1)
                stdout, stderr = process.communicate(timeout=2)
                self.record("post_probe_terminal.json", returncode=process.returncode,
                            stdout=stdout[-2048:], stderr=stderr[-2048:])
                if process.returncode != 0 or not post_path.exists():
                    self.stop("all_pp_post_attestation_failed")
                    return False
            finally:
                if process.poll() is None:
                    try:
                        os.killpg(process.pid, signal.SIGTERM)
                    except ProcessLookupError:
                        pass
                    try:
                        process.wait(timeout=2)
                    except subprocess.TimeoutExpired:
                        try:
                            os.killpg(process.pid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                        process.wait(timeout=2)
        if post_path.exists():
            if not started_path.exists():
                raise ValueError("post receipt exists without monitor-owned probe")
            info = post_path.lstat()
            if (not stat.S_ISREG(info.st_mode) or stat.S_IMODE(info.st_mode) != 0o600 or
                    info.st_uid != os.getuid()):
                raise ValueError("post-request attestation is not private")
            post = json.loads(post_path.read_bytes())
            rows = post.get("post_request_receipts")
            if (post.get("status") != "all_pp_zero_adapter_join_pass" or
                    post.get("invocation_id") != invocation or
                    post.get("natural_join_sha256") != join_sha or
                    post.get("all_pp_post_request_unchanged") is not True or
                    not isinstance(rows, list) or len(rows) != 3 or
                    [row.get("pp_rank") for row in rows] != [0, 1, 2]):
                raise ValueError("all-PP post-request attestation differs")
            self.stop("all_pp_post_attestation_complete")
            return False
        raise ValueError("post-request attestation vanished")

    def tick(self) -> bool:
        lease_pid, manifest_sha = bound_launch()
        props = self.system.properties()
        if props.get("ActiveState") != "active":
            return False
        cgroup = f"/user.slice/user-{os.getuid()}.slice/user@{os.getuid()}.service/app.slice/{UNIT}"
        invocation = props.get("InvocationID")
        pid = int(props.get("MainPID", "0"))
        start = self.system.identity(pid, cgroup)
        if (props.get("ControlGroup") != cgroup or not invocation or
                pid != lease_pid or start is None):
            raise RuntimeError("live unit identity differs")
        binding = (invocation, cgroup, pid, start)
        unit_path = self.receipts / "unit.json"
        if self.binding is None:
            if unit_path.exists():
                prior = json.loads(unit_path.read_text())
                if any(prior.get(key) != expected for key, expected in (
                        ("unit", UNIT), ("invocation_id", invocation),
                        ("main_pid", pid), ("main_start_ticks", start),
                        ("cgroup", cgroup), ("manifest_sha256", manifest_sha))):
                    raise RuntimeError("persisted unit binding differs")
            self.binding = binding
            if not unit_path.exists():
                self.record("unit.json", main_pid=pid, main_start_ticks=start,
                            cgroup=cgroup, manifest_sha256=manifest_sha)
        elif self.binding != binding:
            raise RuntimeError("unit invocation/PID changed")
        stop_path = self.receipts / "stop.json"
        if stop_path.exists():
            pending = json.loads(stop_path.read_text())
            if pending.get("unit") != UNIT or pending.get("invocation_id") != invocation:
                raise RuntimeError("persisted stop belongs to another invocation")
            if pending.get("status") == "intent":
                self.stop(pending["reason"])
                return False
            if pending.get("status") == "stopped":
                return False
            raise RuntimeError("persisted stop status differs")
        reason = self.system.health(cgroup)
        if reason:
            self.stop(reason)
            return False
        free, workers = self.system.free_and_processes(cgroup)
        self.record("latest.json", monotonic_ns=time.monotonic_ns(),
                    selected_gpu_free_mib=free, selected_gpu_workers=workers)
        if any(value < 2048 for value in free.values()):
            self.stop("selected_gpu_free_below_2gib")
            return False
        elapsed = time.monotonic() - start / os.sysconf("SC_CLK_TCK")
        if not self.promote_if_ready(elapsed=elapsed, invocation=invocation, pid=pid,
                                     start=start, workers=workers):
            return False
        if not self.actor_launch_state(elapsed=elapsed, invocation=invocation,
                                       pid=pid, start=start):
            return False
        if not self.actor_terminal_state():
            return False
        if not self.post_join_state(invocation=invocation, cgroup=cgroup):
            return False
        if elapsed > 30:
            heartbeat = OUT / "heartbeat.json"
            if not heartbeat.is_file() or time.time() - heartbeat.stat().st_mtime > 20:
                self.stop("telemetry_heartbeat_missing")
                return False
        if elapsed > 895:
            self.stop("wall_cap_895s")
            return False
        return True

    def run(self) -> None:
        try:
            while self.tick():
                time.sleep(5)
        except BaseException as error:
            if self.binding is not None:
                self.stop(f"monitor_exception_{type(error).__name__}")
            raise


if __name__ == "__main__":
    Monitor().run()
