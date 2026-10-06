"""Version 6 evaluation parent support for the frozen QATSERVICEV91 service."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import stat
import subprocess
import time

from lease_run import systemd_command

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "grpo_workstation_lab/experiments/QATSERVICEV91"
PLAN = ROOT / "grpo_workstation_lab/configs/qatservicev91_eval_parent_support_plan_v1.json"
MANIFEST = OUT / "manifest.json"
SERVICE = "grpo-lab-qatservicev91.service"
TELEMETRY = "grpo-lab-qatservicev91-telemetry.service"
PROMOTION = "grpo-lab-qatservicev91-promote.service"
INVOCATION = re.compile(r"[0-9a-f]{32}")
RETURNED_UNIT = re.compile(r"Running as unit: ([A-Za-z0-9_.-]+); invocation ID: ([0-9a-f]{32})")


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def create(path: Path, record: dict) -> None:
    raw = (json.dumps(record, sort_keys=True, indent=2) + "\n").encode()
    fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "wb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())


def command_line(pid: int) -> list[str]:
    return [chunk.decode() for chunk in (Path("/proc") / str(pid) / "cmdline").read_bytes().split(b"\0")
            if chunk]


class Ops:
    def run(self, command: list[str], *, timeout: int) -> subprocess.CompletedProcess:
        return subprocess.run(command, cwd=ROOT, capture_output=True, text=True,
                              timeout=timeout, check=False)

    def show(self, unit: str) -> dict:
        result = self.run(["systemctl", "--user", "show", unit, "-p", "ActiveState",
                           "-p", "InvocationID", "-p", "MainPID", "-p", "ControlGroup"],
                          timeout=8)
        if result.returncode:
            raise RuntimeError(f"Cannot inspect unit {unit}: {result.stderr[-300:]}")
        return dict(line.split("=", 1) for line in result.stdout.splitlines() if "=" in line)

    def cmdline(self, pid: int) -> list[str]:
        return command_line(pid)

    def start_ticks(self, pid: int) -> int | None:
        try:
            return int((Path("/proc") / str(pid) / "stat").read_text().rpartition(")")[-1].split()[19])
        except (FileNotFoundError, ProcessLookupError):
            return None

    def cgroup_pids(self, cgroup: str) -> set[int]:
        root = Path("/sys/fs/cgroup") / cgroup.lstrip("/")
        if not root.exists():
            return set()
        members = set()
        for directory in (root, *(p for p in root.rglob("*") if p.is_dir())):
            members.update(int(value) for value in (directory / "cgroup.procs").read_text().split())
        return members

    def terminate_exact_pid(self, pid: int, start_ticks: int) -> None:
        """Signal the inspected process, never a reused same-name systemd unit."""
        descriptor = os.pidfd_open(pid)
        try:
            if self.start_ticks(pid) != start_ticks:
                raise RuntimeError("Exact owned process changed before pidfd signal")
            signal.pidfd_send_signal(descriptor, signal.SIGTERM)
        finally:
            os.close(descriptor)


def supports(plan: dict) -> dict[str, list[str]]:
    py = str(ROOT / "benchmarks/.venv/bin/python")
    return {
        TELEMETRY: [py, str(ROOT / "grpo_workstation_lab/orchestration/qatservicev91_telemetry.py"), "--execute"],
        PROMOTION: [py, str(ROOT / "grpo_workstation_lab/orchestration/qatservicev91_promote.py"), "--execute"],
    }


def launch_argv(unit: str, command: list[str], cap: int, log: Path) -> list[str]:
    return ["systemd-run", "--user", f"--unit={unit}",
            f"--property=RuntimeMaxSec={cap}", "--property=TimeoutStopSec=20",
            "--property=KillMode=control-group", "--property=Restart=no",
            "--property=CPUQuota=100%", "--property=MemoryMax=2147483648",
            "--property=MemorySwapMax=0", f"--property=StandardOutput=append:{log}",
            f"--property=StandardError=append:{log}", *command]


def preflight(ops: Ops) -> dict:
    info = OUT.lstat()
    if (not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid()
            or stat.S_IMODE(info.st_mode) != 0o700):
        raise RuntimeError("QATSERVICEV91 artifact root is not private")
    plan = json.loads(PLAN.read_text())
    manifest = json.loads(MANIFEST.read_text())
    if (plan.get("schema_version") != 1 or plan.get("service_unit") != SERVICE
            or plan.get("manifest_sha256") != sha(MANIFEST)
            or manifest.get("id") != "QATSERVICEV91"
            or manifest.get("resource_request", {}).get("timeout_seconds") != 14400
            or manifest["resource_request"].get("artifact_root") != str(OUT)
            or plan.get("service_command") != manifest.get("command")
            or plan.get("support_commands") != supports(plan)):
        raise RuntimeError("Frozen QAT parent support plan differs")
    for relative, expected in plan["source_sha256"].items():
        if sha(ROOT / relative) != expected:
            raise RuntimeError(f"QAT support source changed: {relative}")
    for name in ("parent_service_attempt.json", "parent_service_owned.json",
                 "parent_service_returned.json",
                 "parent_support_telemetry_attempt.json", "parent_support_telemetry_owned.json",
                 "parent_support_telemetry_returned.json",
                 "parent_support_promotion_attempt.json", "parent_support_promotion_owned.json",
                 "parent_support_promotion_returned.json",
                 "parent_support_unresolved.json", "parent_support_stop_v90_eval_v1.json"):
        if (OUT / name).exists():
            raise RuntimeError(f"QAT service already has parent launch state: {name}")
    for unit in (SERVICE, TELEMETRY, PROMOTION):
        row = ops.show(unit)
        if row.get("ActiveState") in {"active", "activating"} or row.get("InvocationID"):
            raise RuntimeError(f"QAT unit was already invoked: {unit}")
    return plan


def identity(ops: Ops, unit: str, allowed_cmdlines: list[list[str]],
             *, invocation: str | None = None) -> dict:
    row = ops.show(unit)
    pid = int(row.get("MainPID", "0"))
    current_invocation = row.get("InvocationID", "")
    cgroup = row.get("ControlGroup", "")
    if (row.get("ActiveState") not in {"active", "activating"}
            or not INVOCATION.fullmatch(current_invocation)
            or (invocation is not None and current_invocation != invocation)
            or pid <= 1 or unit not in Path(cgroup).parts
            or ops.cmdline(pid) not in allowed_cmdlines
            or not (start_ticks := ops.start_ticks(pid))):
        raise RuntimeError(f"QAT unit identity ambiguous: {unit}")
    return {"unit": unit, "invocation_id": current_invocation,
            "main_pid": pid, "control_group": cgroup,
            "cmdline": ops.cmdline(pid), "main_start_ticks": start_ticks}


def stop_owned(ops: Ops, owner: dict) -> str:
    unit = owner["unit"]
    row = ops.show(unit)
    if row.get("ActiveState") not in {"active", "activating"}:
        terminal_owned(ops, owner, row)
        return "already_terminal"
    now = identity(ops, unit, owner["allowed_cmdlines"], invocation=owner["invocation_id"])
    if (now["main_pid"] != owner["main_pid"] or
            now["main_start_ticks"] != owner["main_start_ticks"] or
            now["control_group"] != owner["control_group"]):
        raise RuntimeError(f"Exact owned PID, start, or cgroup changed: {unit}")
    ops.terminate_exact_pid(owner["main_pid"], owner["main_start_ticks"])
    deadline = time.monotonic() + 90
    while time.monotonic() < deadline:
        try:
            terminal_owned(ops, owner)
            return "signaled_exact_pid_terminal"
        except RuntimeError:
            time.sleep(0.25)
    terminal_owned(ops, owner)
    return "signaled_exact_pid_terminal"


def terminal_owned(ops: Ops, owner: dict, row: dict | None = None) -> dict:
    """Prove the saved invocation ended; never certify a reused or unknown unit."""
    row = ops.show(owner["unit"]) if row is None else row
    if (row.get("ActiveState") not in {"inactive", "failed"}
            or row.get("InvocationID") not in {"", owner["invocation_id"]}
            or row.get("MainPID") != "0"
            or row.get("ControlGroup", "") not in {"", owner["control_group"]}
            or ops.start_ticks(owner["main_pid"]) == owner["main_start_ticks"]
            or ops.cgroup_pids(owner["control_group"])):
        raise RuntimeError(f"Exact owned terminal proof absent: {owner['unit']}")
    return {"unit": owner["unit"], "state": row["ActiveState"],
            "invocation_id": row["InvocationID"], "main_pid": 0}


def _receipt_names(unit: str) -> tuple[Path, Path]:
    if unit == SERVICE:
        return OUT / "parent_service_attempt.json", OUT / "parent_service_owned.json"
    label = "telemetry" if unit == TELEMETRY else "promotion"
    return OUT / f"parent_support_{label}_attempt.json", OUT / f"parent_support_{label}_owned.json"


def _returned_path(unit: str) -> Path:
    if unit == SERVICE:
        return OUT / "parent_service_returned.json"
    label = "telemetry" if unit == TELEMETRY else "promotion"
    return OUT / f"parent_support_{label}_returned.json"


def _returned_invocation(unit: str, stderr: str) -> str:
    matches = RETURNED_UNIT.findall(stderr)
    if len(matches) != 1 or matches[0][0] != unit or len(re.findall(r"invocation ID:", stderr)) != 1:
        raise RuntimeError(f"QAT launch did not return one exact invocation: {unit}")
    return matches[0][1]


def _service_launch_return(result: subprocess.CompletedProcess, attempt: Path) -> dict:
    """Bind lease stdout to its durable inner systemd launch and manifest."""
    launch_path = OUT / "launch.json"
    info = launch_path.lstat()
    if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or
            info.st_size > 1_048_576):
        raise RuntimeError("QAT lease inner launch receipt invalid")
    launch = json.loads(launch_path.read_text())
    manifest = json.loads(MANIFEST.read_text())
    lease = json.loads(result.stdout.strip())
    req = manifest["resource_request"]
    if (launch.get("returncode") != 0 or
            launch.get("argv") != systemd_command(manifest) or
            launch.get("source_sha256", {}).get(str(MANIFEST.relative_to(ROOT))) != sha(MANIFEST) or
            lease.get("id") != "QATSERVICEV91" or lease.get("unit") != SERVICE or
            lease.get("artifact_root") != str(OUT) or
            lease.get("gpu_uuids") != req["gpu_uuids"] or
            lease.get("ports") != req["ports"] or
            lease.get("timeout_seconds") != req["timeout_seconds"] or
            not str(lease.get("main_pid_at_launch", "")).isdigit() or
            int(lease["main_pid_at_launch"]) <= 1):
        raise RuntimeError("QAT lease and inner launch receipts differ")
    return {"unit": SERVICE, "invocation_id": _returned_invocation(SERVICE, launch["stderr"]),
            "attempt_sha256": sha(attempt), "inner_launch_sha256": sha(launch_path),
            "lease_stdout_sha256": hashlib.sha256(result.stdout.encode()).hexdigest(),
            "main_pid_at_launch": int(lease["main_pid_at_launch"])}


def launch_one(ops: Ops, unit: str, launch: list[str],
               allowed_cmdlines: list[list[str]], timeout: int) -> dict:
    attempt_path, owned_path = _receipt_names(unit)
    returned_path = _returned_path(unit)
    create(attempt_path, {"unit": unit, "command": launch,
                          "started_utc": datetime.now(timezone.utc).isoformat()})
    try:
        result = ops.run(launch, timeout=timeout)
    except (subprocess.TimeoutExpired, OSError) as exc:
        create(OUT / "parent_support_unresolved.json", {
            "unit": unit, "attempt_sha256": sha(attempt_path),
            "reason": "launch command did not return an exact invocation",
            "launch_error": repr(exc)})
        raise RuntimeError(f"QAT launch ownership unresolved: {unit}") from exc
    if result.returncode:
        create(OUT / "parent_support_unresolved.json", {
            "unit": unit, "attempt_sha256": sha(attempt_path),
            "reason": "launch returned nonzero; no owner claimed",
            "returncode": result.returncode,
            "stderr": result.stderr[-300:]})
        raise RuntimeError(f"QAT launch ownership unresolved: {unit}")
    try:
        if unit == SERVICE:
            returned = _service_launch_return(result, attempt_path)
        else:
            returned = {"unit": unit,
                        "invocation_id": _returned_invocation(unit, result.stderr),
                        "attempt_sha256": sha(attempt_path),
                        "launch_stderr_sha256": hashlib.sha256(result.stderr.encode()).hexdigest()}
        create(returned_path, returned)
        owner = identity(ops, unit, allowed_cmdlines,
                         invocation=returned["invocation_id"])
        if (unit == SERVICE and
                owner["main_pid"] != returned["main_pid_at_launch"]):
            raise RuntimeError("QAT lease and live service MainPID differ")
        owner["allowed_cmdlines"] = allowed_cmdlines
        owner["returned_sha256"] = sha(returned_path)
        owner["attempt_sha256"] = sha(attempt_path)
        create(owned_path, owner)
    except BaseException as identity_error:
        create(OUT / "parent_support_unresolved.json", {
            "unit": unit, "attempt_sha256": sha(attempt_path),
            "reason": repr(identity_error)})
        raise RuntimeError(f"QAT launch ownership unresolved: {unit}") from identity_error
    return owner


def launch(ops: Ops) -> dict:
    plan = preflight(ops)
    owners: list[dict] = []
    try:
        service_cmd = ["/usr/bin/python3", str(ROOT / "grpo_workstation_lab/orchestration/lease_run.py"),
                       str(MANIFEST)]
        service = launch_one(ops, SERVICE, service_cmd,
            [plan["service_command"], plan["server_exec_argv"],
             [str(ROOT / "benchmarks/.venv/bin/python"), *plan["server_exec_argv"]]], timeout=45)
        owners.append(service)
        for unit, cap in ((TELEMETRY, 14400), (PROMOTION, 360)):
            command = plan["support_commands"][unit]
            helper = launch_argv(unit, command, cap,
                                 OUT / ("telemetry_unit.log" if unit == TELEMETRY else "promotion_unit.log"))
            owner = launch_one(ops, unit, helper, [command], timeout=15)
            owners.append(owner)
        return {"status": "started", "owners": owners,
                "promotion_is_separate_and_does_not_start_task": True}
    except BaseException:
        failures = []
        for owner in reversed(owners):
            try:
                stop_owned(ops, owner)
            except BaseException as exc:
                failures.append({"unit": owner["unit"], "error": repr(exc)})
        if failures and not (OUT / "parent_support_unresolved.json").exists():
            create(OUT / "parent_support_unresolved.json", {"cleanup_failures": failures})
        raise


def stop(ops: Ops) -> dict:
    receipt = OUT / "parent_support_stop_v90_eval_v1.json"
    results = {}
    blockers = []
    proofs = []
    for unit in (PROMOTION, TELEMETRY, SERVICE):
        attempt, path = _receipt_names(unit)
        returned_path = _returned_path(unit)
        if not attempt.is_file():
            if path.exists() or returned_path.exists():
                blockers.append(f"Owner or launch return without attempt: {unit}")
            continue
        if not path.is_file():
            # A terminal-looking unowned unit is still not a proven cleanup.
            blockers.append(f"Attempt without exact owner: {unit}; state={ops.show(unit).get('ActiveState')}")
            continue
        owner = json.loads(path.read_text())
        if owner.get("unit") != unit:
            blockers.append(f"Owned receipt names another unit: {unit}")
            continue
        if not returned_path.is_file():
            blockers.append(f"Owned unit lacks launch return: {unit}")
            continue
        returned = json.loads(returned_path.read_text())
        if (returned.get("unit") != unit or
                returned.get("attempt_sha256") != sha(attempt) or
                returned.get("invocation_id") != owner.get("invocation_id") or
                owner.get("attempt_sha256") != sha(attempt) or
                owner.get("returned_sha256") != sha(returned_path)):
            blockers.append(f"Owned unit differs from returned invocation: {unit}")
            continue
        try:
            results[unit] = stop_owned(ops, owner)
            proofs.append({**terminal_owned(ops, owner), "attempt_sha256": sha(attempt),
                           "returned_sha256": sha(returned_path),
                           "owner_sha256": sha(path)})
        except (RuntimeError, OSError, ValueError, KeyError) as exc:
            blockers.append(f"{unit}: {exc}")
    if (OUT / "parent_support_unresolved.json").exists():
        blockers.append("Unresolved ownership marker requires parent reconciliation")
    if not proofs:
        blockers.append("No attempted and exactly owned units have terminal proof")
    if blockers:
        raise RuntimeError("QAT support cleanup unresolved: " + "; ".join(blockers))
    if receipt.exists():
        saved = json.loads(receipt.read_text())
        if saved.get("terminal_proofs") != proofs:
            raise RuntimeError("Existing QAT stop receipt differs from current terminal proof")
        return saved["results"]
    create(receipt, {"results": results, "terminal_proofs": proofs,
                     "finished_utc": datetime.now(timezone.utc).isoformat()})
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--execute", action="store_true")
    mode.add_argument("--stop", action="store_true")
    args = parser.parse_args()
    ops = Ops()
    if args.dry_run:
        plan = json.loads(PLAN.read_text())
        print(json.dumps({"dry_run": True, "service": SERVICE,
                          "manifest_sha256_matches": plan.get("manifest_sha256") == sha(MANIFEST),
                          "support_units": [TELEMETRY, PROMOTION]}))
    elif args.execute:
        print(json.dumps(launch(ops)))
    else:
        print(json.dumps(stop(ops)))


if __name__ == "__main__":
    main()
