"""Bound and record a six-GPU real-model fixed-call training replay."""
import argparse
import fcntl
import hashlib
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess

from run import ROOT, UUIDS, TELEMETRY, PYTHON, case, write


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label", required=True)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if not args.label.replace("-", "").replace("_", "").isalnum() or args.repeats < 1:
        parser.error("Use a simple label and a positive repetition count")
    guard = (ROOT / "benchmarks/results/gpu_setup/benchmark.lock").open("a")
    fcntl.flock(guard.fileno(), fcntl.LOCK_EX)
    owners = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid,gpu_uuid,process_name",
                                      "--format=csv,noheader"], text=True)
    if any(uuid in owners for uuid in UUIDS):
        raise RuntimeError("Selected GPU has another compute owner")
    output = ROOT / "benchmarks/results/gpu_setup" / args.label
    output.mkdir(parents=True, exist_ok=False)
    env = os.environ.copy()
    env.pop("CUBLAS_WORKSPACE_CONFIG", None)
    for name in list(env):
        if name.startswith("NCCL_"):
            del env[name]
    env.update(CUDA_VISIBLE_DEVICES=",".join(UUIDS), CUDA_DEVICE_ORDER="PCI_BUS_ID",
               QAT_LAB_GPU_LEASE="1", OMP_NUM_THREADS="4", MKL_NUM_THREADS="4",
               PYTHONDONTWRITEBYTECODE="1", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
               NCCL_DEBUG="INFO", NCCL_DEBUG_SUBSYS="INIT,GRAPH,P2P,SHM")
    started = datetime.now(timezone.utc).isoformat()
    with (output / "telemetry.csv").open("w") as log:
        monitor = subprocess.Popen(["nvidia-smi", f"--query-gpu={TELEMETRY}", "--format=csv",
                                    "--loop-ms=500"], stdout=log, stderr=subprocess.STDOUT)
        try:
            receipt = case(output, "training", [str(PYTHON), "-m", "torch.distributed.run",
                "--standalone", "--nproc-per-node=6", "--max-restarts=0",
                str(Path(__file__).with_name("replay_worker.py")), "training", "--output", str(output),
                "--repeats", str(args.repeats)], env, 3600)
        finally:
            monitor.terminate()
            monitor.wait(timeout=10)
    write(output / "run.json", {"started_utc": started, "receipt": receipt,
                               "replay_bootstrap_sha256": {name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                                                           for name in ("replay_worker.py", "boot_evidence.py")},
                               "driver": Path("/proc/driver/nvidia/version").read_text(),
                               "boot_arguments": Path("/proc/cmdline").read_text()})
    return receipt["exit_code"]


if __name__ == "__main__":
    raise SystemExit(main())
