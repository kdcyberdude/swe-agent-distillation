#!/usr/bin/python3
"""Exact-unit external stall monitor for Q0A1025CKPTUPDATE0 only."""

import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

import stack_monitor as inherited_monitor
from stack_monitor import Monitor as BaseMonitor, System as BaseSystem, atomic_json

# CKPTBACK0 completed without any runtime LoRA-B parameter-hook markers. Count
# inherited layer/recompute boundaries plus actual backward and update phases.
inherited_monitor.BOUNDARIES = inherited_monitor.BOUNDARIES | {"backward_progress"}


LAB = Path(__file__).resolve().parents[1]
UNIT = "grpo-lab-q0a1025ckptupdate0.service"
ARTIFACT_ROOT = LAB / "experiments/Q0A1025CKPTUPDATE0"
ENTRY = str(LAB / "adapters/qat_attention_1025_ckpt_update_probe_v1.py")
TORCHRUN = str(LAB.parent / "benchmarks/.venv/bin/torchrun")
BASE = str(LAB.parent / "models/gemma-4-31b-it-qat-w4a16-ct")
COMMAND = ["/usr/bin/env", "QAT_LAB_GPU_LEASE=1", "CUDA_DEVICE_ORDER=PCI_BUS_ID",
           "CUDA_VISIBLE_DEVICES=0,1,2,3,4,5", TORCHRUN, "--standalone",
           "--nproc-per-node=6", "--max-restarts=0", ENTRY, "--base", BASE,
           "--phase", "backward", "--forward-receipt",
           str(LAB / "experiments/Q0A1025CKPT1"), "--max-seconds", "900", "--output-dir",
           str(ARTIFACT_ROOT)]
EXCEPTION_NAMES = ("forward_exception", "backward_exception",
                   "teardown_exception", "post_teardown_exception", "update_exception")


def assert_launch(root=ARTIFACT_ROOT):
    """Bind the monitor to the exact immutable command and output location."""
    if Path(root).resolve() != ARTIFACT_ROOT.resolve():
        raise RuntimeError("Wrong checkpointed-update artifact root")
    manifest = json.loads((ARTIFACT_ROOT / "manifest.json").read_text())
    if (manifest.get("id") != "Q0A1025CKPTUPDATE0" or manifest.get("command") != COMMAND
            or manifest.get("resource_request", {}).get("artifact_root") != str(ARTIFACT_ROOT)
            or manifest.get("external_controls_required", {}).get("expected_unit") != UNIT):
        raise RuntimeError("Checkpointed-update manifest command, unit or artifact root changed")
    launch = json.loads((ARTIFACT_ROOT / "launch.json").read_text())
    argv = launch.get("argv")
    if (launch.get("returncode") != 0 or not isinstance(argv, list)
            or argv[-len(COMMAND):] != COMMAND
            or f"--unit={UNIT}" not in argv
            or f"--property=StandardOutput=append:{ARTIFACT_ROOT / 'unit.log'}" not in argv
            or "--property=Restart=no" not in argv
            or "--property=KillMode=control-group" not in argv
            or "--property=MemorySwapMax=0" not in argv
            or "--property=RuntimeMaxSec=900" not in argv):
        raise RuntimeError("Checkpointed-update launch command or safeguards differ")
    return hashlib.sha256(json.dumps(COMMAND, separators=(",", ":")).encode()).hexdigest()


class System(BaseSystem):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.unit = UNIT
        self.main_binding = None

    def properties(self):
        output = subprocess.check_output(["systemctl", "--user", "show", UNIT,
                                          "-p", "ActiveState", "-p", "ControlGroup",
                                          "-p", "InvocationID", "-p", "MainPID"], text=True)
        return dict(line.split("=", 1) for line in output.splitlines() if "=" in line)

    def main_identity(self, pid, cgroup):
        start = self.identity(pid, cgroup)
        if start is None:
            raise RuntimeError("Main PID is not in the owned cgroup")
        try:
            raw = (self.proc_root / str(pid) / "cmdline").read_bytes()
            argv = [part.decode() for part in raw.rstrip(b"\0").split(b"\0")]
            executable = (self.proc_root / str(pid) / "exe").resolve(strict=True)
            environ = (self.proc_root / str(pid) / "environ").read_bytes().split(b"\0")
        except (OSError, UnicodeError) as exc:
            raise RuntimeError("Cannot attest main PID command") from exc
        interpreter = Path(TORCHRUN).open().readline().strip().removeprefix("#!")
        if (argv[1:] != COMMAND[4:] or executable != Path(interpreter).resolve()
                or not {part.encode() for part in COMMAND[1:4]}.issubset(set(environ))):
            raise RuntimeError("Main PID command or environment differs")
        return (pid, start)

    def health(self, cgroup):
        reason = super().health(cgroup)
        if reason:
            return reason
        try:
            output = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"],
                text=True)
            free_mib = {}
            for line in output.splitlines():
                index, free = (item.strip() for item in line.split(",", 1))
                free_mib[int(index)] = float(free)
            if any(index not in free_mib or not math.isfinite(free_mib[index])
                   for index in range(6)):
                return "gpu_free_memory_unavailable"
        except (OSError, ValueError, IndexError, subprocess.CalledProcessError):
            return "gpu_free_memory_unavailable"
        if any(free_mib[index] < 2048 for index in range(6)):
            return "gpu_physical_reserve_below_2gib"
        return None

    def stop(self, invocation, cgroup):
        current = self.properties()
        if (current.get("ActiveState") != "active"
                or current.get("InvocationID") != invocation
                or current.get("ControlGroup") != cgroup
                or self.main_binding is None
                or self.main_identity(int(current.get("MainPID", "0")), cgroup) != self.main_binding):
            raise RuntimeError("Owned unit or main PID changed before stop")
        # Base stop makes an additional invocation/cgroup check immediately before stop.
        super().stop(invocation, cgroup)


class Monitor(BaseMonitor):
    def __init__(self, system=None, now_ns=time.monotonic_ns):
        super().__init__(ARTIFACT_ROOT, system or System(), now_ns)
        self.unit = UNIT
        self.command_sha256 = None

    def bind(self):
        digest = assert_launch(self.output_dir)
        props = self.system.properties()
        if props.get("ActiveState") != "active":
            return False
        pid = int(props.get("MainPID", "0"))
        cgroup = props.get("ControlGroup", "")
        binding = self.system.main_identity(pid, cgroup)
        if self.system.main_binding is None:
            self.system.main_binding = binding
        if binding != self.system.main_binding:
            raise RuntimeError("Monitored main PID changed")
        prior = self.receipt("unit.json")
        if prior and (prior.get("main_pid") != pid or prior.get("main_start_ticks") != binding[1]
                      or prior.get("command_sha256") != digest):
            raise RuntimeError("Monitor receipt belongs to another command or main PID")
        self.command_sha256 = digest
        return True

    def record(self, name, **fields):
        # Preserve base monitor's receipts while binding the command and main PID.
        binding = self.system.main_binding
        atomic_json(self.receipts / name, {"unit": UNIT, "invocation_id": self.invocation,
                                           "command_sha256": self.command_sha256,
                                           "main_pid": binding[0] if binding else None,
                                           "main_start_ticks": binding[1] if binding else None,
                                           **fields})

    def exception_receipts(self):
        found = False
        for rank in range(6):
            for stem in EXCEPTION_NAMES:
                path = self.output_dir / f"{stem}_rank_{rank}.json"
                if not path.exists():
                    continue
                raw = path.read_bytes()
                row = json.loads(raw)
                if row.get("rank") != rank or not row.get("phase"):
                    raise RuntimeError("Malformed exception receipt")
                receipt_name = f"exception_{stem}_rank_{rank}.json"
                if not self.receipt(receipt_name):
                    self.record(receipt_name, rank=rank, phase=row["phase"],
                                source=path.name, source_sha256=hashlib.sha256(raw).hexdigest())
                found = True
        return found

    def tick(self):
        if not self.bind():
            return False
        active = super().tick()
        if self.exception_receipts() and active:
            self.stop("rank_exception_receipt", self.now_ns())
            return False
        return active


def preflight():
    if Path(sys.executable).resolve() != Path("/usr/bin/python3").resolve():
        raise RuntimeError("This monitor must run under /usr/bin/python3")
    from stack_monitor import preflight as base_preflight
    base_preflight()
    manifest = json.loads((ARTIFACT_ROOT / "manifest.json").read_text())
    if manifest.get("command") != COMMAND:
        raise RuntimeError("Checkpointed-update manifest command differs")


def main():
    if sys.argv[1:] not in ([], ["--preflight"]):
        raise SystemExit("Only --preflight is accepted")
    preflight()
    if sys.argv[1:] == ["--preflight"]:
        print(f"ready: {UNIT}")
        return
    Monitor().run()


if __name__ == "__main__":
    main()
