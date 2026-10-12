"""Compare process-scoped NCCL SYS peer transport with P2P disabled."""
import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import os
from pathlib import Path
import subprocess

from run import ROOT, UUIDS, PYTHON, REPORTS, TELEMETRY, case, write


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label", required=True)
    args = parser.parse_args()
    if not args.label.replace("_", "").replace("-", "").isalnum():
        parser.error("Use a simple create-only label")
    worker = REPORTS / "p2p_driver_isolated_NCCL_control_worker_v1.py"
    with (ROOT / "benchmarks/results/gpu_setup/benchmark.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX)
        owners = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid,gpu_uuid",
                                          "--format=csv,noheader"], text=True)
        if any(uuid in owners for uuid in UUIDS):
            raise RuntimeError("Selected GPU has another compute owner")
        output = ROOT / "benchmarks/results/gpu_setup" / args.label
        output.mkdir(exist_ok=False)
        env = {key: value for key, value in os.environ.items() if not key.startswith("NCCL_")}
        env.update(CUDA_VISIBLE_DEVICES=",".join(UUIDS), CUDA_DEVICE_ORDER="PCI_BUS_ID",
                   OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", CUBLAS_WORKSPACE_CONFIG=":4096:8",
                   PYTHONDONTWRITEBYTECODE="1", NCCL_DEBUG="INFO", NCCL_DEBUG_SUBSYS="INIT,GRAPH,P2P,SHM",
                   NCCL_P2P_LEVEL="SYS")
        record = {"scope": "Synthetic NCCL SYS topology override and disabled control; not training",
                  "started_utc": datetime.now(timezone.utc).isoformat(), "repeats": 3,
                  "boot_id": Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
                  "driver": Path("/proc/driver/nvidia/version").read_text(),
                  "source_sha256": {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
                                    for path in (worker, Path(__file__))},
                  "cases": []}
        with (output / "telemetry.csv").open("w") as log:
            monitor = subprocess.Popen(["nvidia-smi", "--query-gpu=" + TELEMETRY,
                                        "--format=csv", "--loop-ms=500"], stdout=log, stderr=subprocess.STDOUT)
            try:
                for repeat in range(3):
                    controls = ("default", "disabled") if repeat % 2 == 0 else ("disabled", "default")
                    for control in controls:
                        child = dict(env)
                        if control == "disabled":
                            child["NCCL_P2P_DISABLE"] = "1"
                        result = case(output, f"nccl_{control}_r{repeat}",
                            [str(PYTHON), "-m", "torch.distributed.run", "--standalone", "--nproc-per-node=6",
                             str(worker), "--execute", "--expected-uuids", ",".join(UUIDS),
                             "--p2p-control", control], child, 90)
                        record["cases"].append(result)
                        write(output / "run.json", record)
                        if result["exit_code"]:
                            raise RuntimeError("Configured NCCL control failed: " + result["name"])
            finally:
                monitor.terminate()
                monitor.wait(timeout=10)
        record["finished_utc"] = datetime.now(timezone.utc).isoformat()
        write(output / "run.json", record)


if __name__ == "__main__":
    main()
