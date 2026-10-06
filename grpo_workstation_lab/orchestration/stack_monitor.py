#!/usr/bin/python3
"""External, CPU-only safety monitor for one Q0A1025MATH_STACK unit."""

import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import time


RANKS = range(6)
UNIT = "grpo-lab-q0a1025math_stack.service"
ARTIFACT_ROOT = Path(__file__).resolve().parents[1] / "experiments/Q0A1025MATH_STACK"
BOUNDARIES = {"layer_prepend", "layer_after_registered_hooks", "layer_post_prepend",
              "layer_post_after_registered_hooks", "attention", "q_proj", "v_proj",
              "sdpa_call"}


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w") as output:
        json.dump(value, output, sort_keys=True)
        output.write("\n")
        output.flush()
        os.fsync(output.fileno())
    os.replace(temporary, path)
    directory = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def trace_state(path, rank):
    ready = None
    first_layer = None
    latest = None
    complete = False
    try:
        with path.open() as source:
            for line in source:
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue  # A concurrent append may leave an incomplete final row.
                if row.get("rank") != rank or not isinstance(row.get("monotonic_ns"), int):
                    continue
                timestamp = row["monotonic_ns"]
                if row.get("event") == "stack_signal_ready":
                    ready = row
                if row.get("event") == "trace_complete":
                    complete = True
                if row.get("layer") == 0 and row.get("boundary") in BOUNDARIES:
                    first_layer = timestamp if first_layer is None else first_layer
                if first_layer is not None and row.get("boundary") in BOUNDARIES:
                    latest = timestamp if latest is None else max(latest, timestamp)
    except FileNotFoundError:
        pass
    return ready, latest, complete


class System:
    def __init__(self, cgroup_root=Path("/sys/fs/cgroup"), proc_root=Path("/proc")):
        self.unit = UNIT
        self.cgroup_root = Path(cgroup_root)
        self.proc_root = Path(proc_root)

    def properties(self):
        output = subprocess.check_output(["systemctl", "--user", "show", self.unit,
                                          "-p", "ActiveState", "-p", "ControlGroup",
                                          "-p", "InvocationID"], text=True)
        return dict(line.split("=", 1) for line in output.splitlines() if "=" in line)

    def identity(self, pid, cgroup):
        try:
            stat = (self.proc_root / str(pid) / "stat").read_text()
            # comm can contain spaces or closing parentheses; split after its last ')'.
            fields = stat.rsplit(")", 1)[1].split()
            start_ticks = int(fields[19])  # /proc stat field 22.
            groups = (self.proc_root / str(pid) / "cgroup").read_text().splitlines()
        except (FileNotFoundError, ProcessLookupError, ValueError, IndexError):
            return None
        if f"0::{cgroup}" not in groups:
            return None
        return start_ticks

    def health(self, cgroup):
        root = self.cgroup_root / cgroup.lstrip("/")
        swap = int((root / "memory.swap.current").read_text())
        events = dict(line.split() for line in (root / "memory.events").read_text().splitlines())
        meminfo = dict(line.split(":", 1) for line in (self.proc_root / "meminfo").read_text().splitlines())
        available_kib = int(meminfo["MemAvailable"].split()[0])
        pressure = (root / "memory.pressure").read_text().splitlines()
        full = next((line for line in pressure if line.startswith("full ")), "")
        full_avg10 = float(next((field[6:] for field in full.split() if field.startswith("avg10=")), "0"))
        if swap:
            return "cgroup_swap"
        if int(events.get("oom", 0)) or int(events.get("oom_kill", 0)):
            return "cgroup_oom"
        if available_kib < 40 * 1024 * 1024:
            return "host_memory_reserve"
        if full_avg10 >= 1.0:
            return "cgroup_memory_pressure"
        return None

    def signal(self, pid, start_ticks, cgroup):
        # pidfd pins the process through identity recheck and signal delivery.
        if not hasattr(os, "pidfd_open") or not hasattr(signal, "pidfd_send_signal"):
            raise RuntimeError("This monitor requires Python with pidfd signaling")
        fd = os.pidfd_open(pid)
        try:
            if self.identity(pid, cgroup) != start_ticks:
                raise ProcessLookupError("Rank identity changed before signal")
            signal.pidfd_send_signal(fd, signal.SIGUSR1)
        finally:
            os.close(fd)

    def stop(self, invocation, cgroup):
        # A stale stop intent must never stop a replacement invocation.
        current = self.properties()
        if (current.get("InvocationID") != invocation or
                current.get("ControlGroup") != cgroup):
            raise RuntimeError("Unit changed before stop; refusing to stop replacement")
        if current.get("ActiveState") != "active":
            raise RuntimeError("Unit became inactive before stop")
        subprocess.run(["systemctl", "--user", "stop", self.unit], check=True)


class Monitor:
    def __init__(self, output_dir, system, now_ns=time.monotonic_ns):
        self.unit = UNIT
        self.output_dir = Path(output_dir)
        self.system = system
        self.now_ns = now_ns
        self.receipts = self.output_dir / "monitor_receipts"
        self.invocation = None
        self.cgroup = None

    def receipt(self, name):
        path = self.receipts / name
        return json.loads(path.read_text()) if path.exists() else None

    def record(self, name, **fields):
        atomic_json(self.receipts / name, {"unit": self.unit,
                                           "invocation_id": self.invocation, **fields})

    def tick(self):
        now = self.now_ns()
        props = self.system.properties()
        if props.get("ActiveState") != "active":
            return False
        cgroup = props.get("ControlGroup", "")
        invocation = props.get("InvocationID", "")
        uid = os.getuid()
        expected_cgroup = (f"/user.slice/user-{uid}.slice/user@{uid}.service/"
                           f"app.slice/{self.unit}")
        if cgroup != expected_cgroup or not invocation:
            raise RuntimeError("Unit has no trustworthy cgroup/invocation identity")
        if self.invocation is None:
            self.invocation = invocation
            self.cgroup = cgroup
        if invocation != self.invocation:
            raise RuntimeError("Monitored unit invocation changed")
        prior = self.receipt("unit.json")
        if prior and (prior["unit"] != self.unit or prior["invocation_id"] != invocation):
            raise RuntimeError("Monitor receipts belong to another unit invocation")
        if not prior:
            self.record("unit.json", cgroup=cgroup)
        elif prior["cgroup"] != cgroup:
            raise RuntimeError("Monitored unit cgroup changed")
        pending_stop = self.receipt("stop.json")
        if pending_stop:
            if pending_stop["status"] == "intent":
                self.stop(pending_stop["reason"], now)
            return False

        reason = self.system.health(cgroup)
        if reason:
            self.stop(reason, now)
            return False
        for rank in RANKS:
            ready, latest, complete = trace_state(self.output_dir / f"trace_rank_{rank}.jsonl", rank)
            if complete:
                continue
            if ready:
                pid = ready.get("pid")
                if type(pid) is not int or pid <= 1 or ready.get("signal") != "SIGUSR1":
                    self.stop(f"invalid_ready_rank_{rank}", now)
                    return False
                start = self.system.identity(pid, cgroup)
                # The process must have existed when it emitted the ready row.
                if start is None or start * 1_000_000_000 // os.sysconf("SC_CLK_TCK") > ready["monotonic_ns"]:
                    self.stop(f"rank_{rank}_dead_or_recycled", now)
                    return False
                identity = self.receipt(f"identity_rank_{rank}.json")
                if identity and (identity["pid"] != pid or identity["start_ticks"] != start):
                    self.stop(f"rank_{rank}_identity_changed", now)
                    return False
                if not identity:
                    self.record(f"identity_rank_{rank}.json", rank=rank, pid=pid, start_ticks=start)
            if latest is None:
                continue
            elapsed = now - latest
            if elapsed >= 120_000_000_000:
                self.stop(f"rank_{rank}_no_progress_120s", now)
                return False
            if elapsed >= 30_000_000_000 and ready:
                name = f"signal_rank_{rank}.json"
                if not self.receipt(name):
                    # Durable intent precedes kill: a crash can lose the dump but cannot send twice.
                    self.record(name, rank=rank, pid=pid, start_ticks=start,
                                monotonic_ns=now, status="intent")
                    try:
                        self.system.signal(pid, start, cgroup)
                    except ProcessLookupError:
                        self.stop(f"rank_{rank}_dead_before_signal", now)
                        return False
                    self.record(name, rank=rank, pid=pid, start_ticks=start,
                                monotonic_ns=now, status="sent")
            receipt = self.receipt(f"signal_rank_{rank}.json")
            if receipt:
                stack = self.output_dir / f"stack_rank_{rank}.txt"
                if stack.exists() and stack.stat().st_size > 0 and not self.receipt(f"dump_rank_{rank}.json"):
                    self.record(f"dump_rank_{rank}.json", rank=rank, bytes=stack.stat().st_size)
        return True

    def stop(self, reason, now):
        receipt = self.receipt("stop.json")
        if receipt and receipt["status"] == "stopped":
            return
        if not receipt:
            self.record("stop.json", reason=reason, monotonic_ns=now, status="intent")
        self.system.stop(self.invocation, self.cgroup)
        self.record("stop.json", reason=reason if not receipt else receipt["reason"],
                    monotonic_ns=now, status="stopped")

    def run(self):
        while self.tick():
            time.sleep(5)


def preflight():
    if not hasattr(os, "pidfd_open") or not hasattr(signal, "pidfd_send_signal"):
        raise RuntimeError("Use /usr/bin/python3: pidfd signaling is unavailable")
    fd = os.pidfd_open(os.getpid())
    os.close(fd)
    subprocess.run(["systemctl", "--user", "show-environment"],
                   check=True, stdout=subprocess.DEVNULL)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    preflight()
    if args.preflight:
        print(f"ready: {UNIT}")
        return
    Monitor(ARTIFACT_ROOT, System()).run()


if __name__ == "__main__":
    main()
