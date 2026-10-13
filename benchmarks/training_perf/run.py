"""Lease-aware, bounded benchmark launch with append-only run directories."""
from __future__ import annotations

import argparse
from contextlib import ExitStack, contextmanager
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "benchmarks/gpu_setup"))
from run import UUIDS  # This file is __main__; the imported run is the original calibration module.
from telemetry import Sampler


@contextmanager
def gpu_leases(directory, uuids):
    """Keep legacy lab admission excluded while allowing disjoint benchmarks.

    Lab launchers take lease.lock exclusively for admission, register jobs in
    state.json, then release it. This shared lock must last for the whole
    benchmark, and callers must still reject registered active_lab_jobs.
    """
    with ExitStack() as stack:
        lab_path = directory / "lease.lock"
        lab_lock = stack.enter_context(lab_path.open("a"))
        try:
            fcntl.flock(lab_lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("Lab admission or maintenance holds the resource lease") from error
        gpu_directory = directory / "gpu-leases"
        gpu_directory.mkdir(exist_ok=True)
        paths = [gpu_directory / f"{uuid}.lock" for uuid in sorted(uuids)]
        for path in paths:
            lock = stack.enter_context(path.open("a"))
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise RuntimeError(f"Selected GPU already has a benchmark lease: {path.stem}") from error
        yield {"lab_lock": str(lab_path), "lab_lock_mode": "shared",
               "exclusive_gpu_locks": [str(path) for path in paths]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label", required=True)
    parser.add_argument("--gpus", default="0,1,2,3,4,5")
    parser.add_argument("--timeout", type=int, default=2400)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if not args.label.replace("_", "").replace("-", "").isalnum():
        parser.error("Use a simple unique label")
    indices = [int(x) for x in args.gpus.split(",")]
    if len(indices) != len(set(indices)) or any(x not in range(6) for x in indices):
        parser.error("Select distinct physical training GPUs 0–5")
    uuids = [UUIDS[x] for x in indices]
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        parser.error("Supply the benchmark command after --")
    output = ROOT / "benchmarks/results/training_perf" / args.label
    output.mkdir(parents=True, exist_ok=False)
    with gpu_leases(ROOT / "grpo_workstation_lab/orchestration", uuids) as leases:
        state = json.loads((ROOT / "grpo_workstation_lab/orchestration/state.json").read_text())
        if state.get("active_lab_jobs"):
            raise RuntimeError("A lab job is registered active; reconcile before benchmarking")
        owners = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid,gpu_uuid,process_name", "--format=csv"], text=True)
        if any(u in owners for u in uuids):
            raise RuntimeError("A selected GPU already has a compute owner")
        env = {**os.environ, "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": ",".join(uuids),
               "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4", "PYTHONDONTWRITEBYTECODE": "1",
               "NCCL_P2P_LEVEL": "SYS", "NCCL_DEBUG": "INFO", "NCCL_DEBUG_SUBSYS": "INIT,GRAPH,P2P,SHM"}
        # Explicit settings keep inherited shell configuration out of the comparison.
        for key in ("NCCL_P2P_DISABLE", "CUBLAS_WORKSPACE_CONFIG", "PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_ALLOC_CONF"):
            env.pop(key, None)
        for key, relative in (("TMPDIR", "tmp"), ("TORCHINDUCTOR_CACHE_DIR", "cache/torchinductor"),
                              ("TRITON_CACHE_DIR", "cache/triton"), ("CUDA_CACHE_PATH", "cache/cuda")):
            cache = output / relative
            cache.mkdir(parents=True, exist_ok=True)
            env.setdefault(key, str(cache))
        command = [x.replace("{output}", str(output)) for x in command]
        sources = [p for p in Path(__file__).parent.iterdir() if p.suffix in (".py", ".cu")]
        record = {"label": args.label, "started_utc": datetime.now(timezone.utc).isoformat(),
                  "physical_indices": indices, "uuids": uuids, "command": command,
                  "resource_lease": leases,
                  "boot_id": Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
                  "loaded_driver": Path("/proc/driver/nvidia/version").read_text(), "owners_before": owners,
                  "source_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                    for p in sources},
                  "environment": {k: v for k, v in env.items() if k in ("TMPDIR", "TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR") or k.startswith(("CUDA_", "NCCL_", "OMP_", "MKL_", "PYTORCH_"))}}
        snapshot = output / "code"
        snapshot.mkdir()
        for path in sources:
            (snapshot / path.name).write_bytes(path.read_bytes())
        (output / "launch.json").write_text(json.dumps(record, indent=2) + "\n")
        began = time.perf_counter()
        sampler = Sampler(output / "telemetry.csv", uuids)
        try:
            with (output / "log.txt").open("w") as log:
                process = subprocess.Popen(command, env=env, cwd=ROOT, stdout=log,
                                           stderr=subprocess.STDOUT, start_new_session=True)
                try:
                    code = process.wait(timeout=args.timeout)
                    timed_out = False
                except subprocess.TimeoutExpired:
                    timed_out = True
                    os.killpg(process.pid, signal.SIGTERM)
                    try:
                        code = process.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        os.killpg(process.pid, signal.SIGKILL)
                        code = process.wait()
        finally:
            sampler.close()
        record.update(finished_utc=datetime.now(timezone.utc).isoformat(), exit_code=code,
                      timed_out=timed_out, wall_seconds=time.perf_counter() - began)
        (output / "receipt.json").write_text(json.dumps(record, indent=2) + "\n")
        print(json.dumps({"output": str(output), "exit_code": code, "timed_out": timed_out}))
        return code


if __name__ == "__main__":
    raise SystemExit(main())
