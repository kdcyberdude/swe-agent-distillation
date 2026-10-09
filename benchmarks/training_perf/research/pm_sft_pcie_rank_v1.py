"""Pinned SFT boundary adapter; invoked only by pm_sft_pcie_controller_v1.py."""
from __future__ import annotations
import argparse
import ast
import ctypes
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import signal
import sys
import time

WORKER = Path(__file__).resolve().parents[1] / "sft.py"


def write(path, value):
    temporary = path.with_suffix(".tmp")
    with temporary.open("x") as out:
        json.dump(value, out)
    os.replace(temporary, path)


def boundary_lines(source):
    main = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == "main")
    anchors = {}
    for n in ast.walk(main):
        if isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name) and n.targets[0].id in ("start", "stop") and ast.unparse(n.value) == "energy.snapshot()":
            if n.targets[0].id in anchors:
                raise ValueError("SFT boundary is ambiguous")
            anchors[n.targets[0].id] = n.lineno
    if set(anchors) != {"start", "stop"}:
        raise ValueError("Pinned SFT update boundaries changed")
    return anchors


def phase_lines(source):
    main = next(node for node in ast.parse(source).body if isinstance(node, ast.FunctionDef) and node.name == "main")
    starts = [node.lineno for node in ast.walk(main) if isinstance(node, ast.Assign)
              and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)
              and node.targets[0].id == "phase_start" and ast.unparse(node.value) == "energy.snapshot()"]
    ends = {}
    for node in ast.walk(main):
        if not isinstance(node, ast.Expr) or not isinstance(node.value, ast.Call):
            continue
        text = ast.unparse(node.value)
        for phase in ("forward", "backward"):
            if text == f"phase_energy['{phase}'].append(energy.interval(phase_start, energy.snapshot()))":
                if phase in ends:
                    raise ValueError("Ambiguous existing energy phase endpoint")
                ends[phase] = node.lineno
    if len(starts) != 2 or set(ends) != {"forward", "backward"}:
        raise ValueError("Existing FW/BW energy phase boundaries changed")
    starts.sort()
    return {starts[0]: "forward_start", ends["forward"]: "forward_end",
            starts[1]: "backward_start", ends["backward"]: "backward_end"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker-sha256", required=True)
    parser.add_argument("worker_args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    arguments = args.worker_args[1:] if args.worker_args[:1] == ["--"] else args.worker_args
    control = Path(os.environ["PM_SFT_CONTROL_DIR"])
    config = json.loads((control / "config.json").read_text())
    source = WORKER.read_text()
    if hashlib.sha256(WORKER.read_bytes()).hexdigest() != args.worker_sha256 or args.worker_sha256 != config["worker_sha256"]:
        raise ValueError("Worker source changed before rank admission")
    rank, world = int(os.environ["LOCAL_RANK"]), int(os.environ["WORLD_SIZE"])
    uuids = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
    if world != 6 or len(uuids) != world or uuids != config["uuids"] or not 0 <= rank < world:
        raise ValueError("Rank/UUID scope differs from controlling lease")
    parent = os.getppid()
    if parent <= 1 or ctypes.CDLL(None).prctl(1, signal.SIGTERM, 0, 0, 0) != 0 or os.getppid() != parent:
        raise RuntimeError("Rank parent-death guard failed")
    fields = Path("/proc/self/stat").read_text().rsplit(")", 1)[1].split()
    write(control / f"rank{rank}.boot.json", {"token": config["token"], "rank": rank,
        "pid": os.getpid(), "pgid": os.getpgrp(), "proc_start_ticks": int(fields[19])})
    anchors = boundary_lines(source)
    phases = phase_lines(source)
    spec = importlib.util.spec_from_file_location("pm_pinned_sft_worker", WORKER)
    worker = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(WORKER.parent))
    spec.loader.exec_module(worker)
    original = worker.BoardEnergy.snapshot
    active = completed = False

    def snapshot(self):
        nonlocal active, completed
        frame = sys._getframe(1)
        chosen = frame.f_code is worker.main.__code__ and frame.f_locals.get("repetition") == config["repetition"]
        if chosen and frame.f_lineno == anchors["start"]:
            if active or completed or len(frame.f_locals["rows"]) != config["repetition"]:
                raise RuntimeError("Unexpected warmup/update boundary")
            # Existing worker has already synchronized all ranks and CUDA here.
            torch, dist = frame.f_locals["torch"], frame.f_locals["dist"]
            write(control / f"rank{rank}.ready.json", {"token": config["token"], "rank": rank, "world": world,
                "pid": os.getpid(), "pgid": os.getpgrp(), "uuid": uuids[rank], "repetition": config["repetition"],
                "worker_sha256": args.worker_sha256, "monotonic_ns": time.monotonic_ns(),
                "native_training_allocated_bytes": torch.cuda.memory_allocated(),
                "native_training_reserved_bytes": torch.cuda.memory_reserved(), "boundary_lines": anchors})
            deadline = time.monotonic() + 60
            while not (control / "release.json").exists():
                if time.monotonic() >= deadline:
                    raise TimeoutError("Collector ready barrier exceeded60 seconds")
                time.sleep(.05)
            release = json.loads((control / "release.json").read_text())
            if release.get("token") != config["token"] or release.get("status") != "ready":
                raise RuntimeError("Controller aborted the selected update")
            dist.barrier()
            torch.cuda.synchronize()
            before = time.monotonic_ns()
            value = original(self)
            after = time.monotonic_ns()
            write(control / f"rank{rank}.start.json", {"token": config["token"], "rank": rank,
                "monotonic_before_ns": before, "monotonic_after_ns": after,
                "energy_monotonic_seconds": value["monotonic_seconds"]})
            active = True
            return value
        if chosen and frame.f_lineno == anchors["stop"]:
            if not active:
                raise RuntimeError("Selected update never began")
            before = time.monotonic_ns()
            value = original(self)
            after = time.monotonic_ns()
            write(control / f"rank{rank}.stop.json", {"token": config["token"], "rank": rank,
                "monotonic_before_ns": before, "monotonic_after_ns": after,
                "energy_monotonic_seconds": value["monotonic_seconds"],
                "native_training_allocated_bytes": frame.f_locals["torch"].cuda.memory_allocated(),
                "native_training_reserved_bytes": frame.f_locals["torch"].cuda.memory_reserved()})
            active, completed = False, True
            return value
        if chosen and active and frame.f_lineno in phases:
            before = time.monotonic_ns()
            value = original(self)
            after = time.monotonic_ns()
            with (control / f"rank{rank}.phases.jsonl").open("a") as out:
                out.write(json.dumps({"token": config["token"], "rank": rank,
                    "event": phases[frame.f_lineno], "source_line": frame.f_lineno,
                    "monotonic_before_ns": before, "monotonic_after_ns": after,
                    "energy_monotonic_seconds": value["monotonic_seconds"],
                    "scope": "Bracket of an existing synchronized energy snapshot; no added CUDA synchronization or profiler tracing"}) + "\n")
            return value
        return original(self)

    worker.BoardEnergy.snapshot = snapshot
    sys.argv = [str(WORKER), *arguments]
    try:
        worker.main()
        if not completed:
            raise RuntimeError("Selected measured update not completed")
        if rank == 0:
            output = Path(arguments[arguments.index("--output") + 1]) / "result.json"
            result = json.loads(output.read_text())
            result.update(diagnostic_timing=True, pm_capture="pm/receipt.json",
                pm_capture_scope="One selected GPU bounded PM capture; complete contained intervals only, all timing excluded from performance curves")
            output.write_text(json.dumps(result, indent=2) + "\n")
    finally:
        worker.BoardEnergy.snapshot = original


if __name__ == "__main__":
    main()
