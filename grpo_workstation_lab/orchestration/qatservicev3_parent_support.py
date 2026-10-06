"""Version 3 parent support for the frozen QATSERVICEV2 service."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import subprocess

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "grpo_workstation_lab/experiments/QATSERVICEV2"
PLAN = ROOT / "grpo_workstation_lab/configs/qatservicev3_parent_support_plan.json"
MANIFEST = OUT / "manifest.json"
SERVICE = "grpo-lab-qatservicev2.service"
TELEMETRY = "grpo-lab-qatservicev2-telemetry.service"
PROMOTION = "grpo-lab-qatservicev2-promote.service"
INVOCATION = re.compile(r"[0-9a-f]{32}")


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


def supports(plan: dict) -> dict[str, list[str]]:
    py = str(ROOT / "benchmarks/.venv/bin/python")
    return {
        TELEMETRY: [py, str(ROOT / "grpo_workstation_lab/orchestration/qatservicev2_telemetry.py"), "--execute"],
        PROMOTION: [py, str(ROOT / "grpo_workstation_lab/orchestration/qatservicev2_promote.py"), "--execute"],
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
        raise RuntimeError("QATSERVICEV2 artifact root is not private")
    plan = json.loads(PLAN.read_text())
    manifest = json.loads(MANIFEST.read_text())
    if (plan.get("schema_version") != 1 or plan.get("service_unit") != SERVICE
            or plan.get("manifest_sha256") != sha(MANIFEST)
            or manifest.get("id") != "QATSERVICEV2"
            or manifest.get("resource_request", {}).get("timeout_seconds") != 7200
            or manifest["resource_request"].get("artifact_root") != str(OUT)
            or plan.get("service_command") != manifest.get("command")
            or plan.get("support_commands") != supports(plan)):
        raise RuntimeError("Frozen QAT parent support plan differs")
    for relative, expected in plan["source_sha256"].items():
        if sha(ROOT / relative) != expected:
            raise RuntimeError(f"QAT support source changed: {relative}")
    for name in ("parent_service_attempt.json", "parent_service_owned.json",
                 "parent_support_telemetry_attempt.json", "parent_support_telemetry_owned.json",
                 "parent_support_promotion_attempt.json", "parent_support_promotion_owned.json",
                 "parent_support_unresolved.json", "parent_support_stop_v3.json"):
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
            or ops.cmdline(pid) not in allowed_cmdlines):
        raise RuntimeError(f"QAT unit identity ambiguous: {unit}")
    return {"unit": unit, "invocation_id": current_invocation,
            "main_pid": pid, "control_group": cgroup,
            "cmdline": ops.cmdline(pid)}


def stop_owned(ops: Ops, owner: dict) -> str:
    unit = owner["unit"]
    row = ops.show(unit)
    if row.get("ActiveState") not in {"active", "activating"}:
        terminal_owned(ops, owner, row)
        return "already_terminal"
    now = identity(ops, unit, owner["allowed_cmdlines"], invocation=owner["invocation_id"])
    if now["main_pid"] != owner["main_pid"] or now["control_group"] != owner["control_group"]:
        raise RuntimeError(f"Exact owned PID or cgroup changed: {unit}")
    result = ops.run(["systemctl", "--user", "stop", unit], timeout=90)
    if result.returncode:
        raise RuntimeError(f"Exact owned stop failed: {unit}")
    terminal_owned(ops, owner)
    return "stopped_exact"


def terminal_owned(ops: Ops, owner: dict, row: dict | None = None) -> dict:
    """Prove the saved invocation ended; never certify a reused or unknown unit."""
    row = ops.show(owner["unit"]) if row is None else row
    if (row.get("ActiveState") not in {"inactive", "failed"}
            or row.get("InvocationID") != owner["invocation_id"]
            or row.get("MainPID") != "0"
            or row.get("ControlGroup", "") not in {"", owner["control_group"]}):
        raise RuntimeError(f"Exact owned terminal proof absent: {owner['unit']}")
    return {"unit": owner["unit"], "state": row["ActiveState"],
            "invocation_id": row["InvocationID"], "main_pid": 0}


def _receipt_names(unit: str) -> tuple[Path, Path]:
    if unit == SERVICE:
        return OUT / "parent_service_attempt.json", OUT / "parent_service_owned.json"
    label = "telemetry" if unit == TELEMETRY else "promotion"
    return OUT / f"parent_support_{label}_attempt.json", OUT / f"parent_support_{label}_owned.json"


def launch_one(ops: Ops, unit: str, launch: list[str],
               allowed_cmdlines: list[list[str]], timeout: int) -> dict:
    attempt_path, owned_path = _receipt_names(unit)
    create(attempt_path, {"unit": unit, "command": launch,
                          "started_utc": datetime.now(timezone.utc).isoformat()})
    error = None
    try:
        result = ops.run(launch, timeout=timeout)
        if result.returncode:
            error = RuntimeError(f"QAT launch command failed: {unit}: {result.stderr[-300:]}")
    except (subprocess.TimeoutExpired, OSError) as exc:
        error = exc
    try:
        owner = identity(ops, unit, allowed_cmdlines)
        owner["allowed_cmdlines"] = allowed_cmdlines
        create(owned_path, owner)
    except BaseException as identity_error:
        create(OUT / "parent_support_unresolved.json", {
            "unit": unit, "attempt_sha256": sha(attempt_path),
            "reason": repr(identity_error), "launch_error": repr(error)})
        raise RuntimeError(f"QAT launch ownership unresolved: {unit}") from identity_error
    if error is not None:
        # A timed-out systemd-run may have created the exact unit. Stop only
        # after the durable attempt and live process/cgroup proof above.
        stop_owned(ops, owner)
        raise RuntimeError(f"QAT launch returned an error after exact unit creation: {unit}") from error
    return owner


def launch(ops: Ops) -> dict:
    plan = preflight(ops)
    owners: list[dict] = []
    try:
        service_cmd = ["/usr/bin/python3", str(ROOT / "grpo_workstation_lab/orchestration/lease_run.py"),
                       str(MANIFEST)]
        service = launch_one(ops, SERVICE, service_cmd,
            [plan["service_command"], plan["server_exec_argv"]], timeout=45)
        owners.append(service)
        for unit, cap in ((TELEMETRY, 7200), (PROMOTION, 360)):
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
    receipt = OUT / "parent_support_stop_v3.json"
    results = {}
    blockers = []
    proofs = []
    for unit in (PROMOTION, TELEMETRY, SERVICE):
        attempt, path = _receipt_names(unit)
        if not attempt.is_file():
            if path.exists():
                blockers.append(f"Owned receipt without attempt: {unit}")
            continue
        if not path.is_file():
            # A terminal-looking unowned unit is still not a proven cleanup.
            blockers.append(f"Attempt without exact owner: {unit}; state={ops.show(unit).get('ActiveState')}")
            continue
        owner = json.loads(path.read_text())
        if owner.get("unit") != unit:
            blockers.append(f"Owned receipt names another unit: {unit}")
            continue
        try:
            results[unit] = stop_owned(ops, owner)
            proofs.append({**terminal_owned(ops, owner), "attempt_sha256": sha(attempt),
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
