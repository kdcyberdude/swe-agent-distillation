"""Capture reproducible hardware/communication baselines without changing drivers."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import time

ROOT = Path(__file__).resolve().parents[2]
LAB = ROOT / "grpo_workstation_lab"
REPORTS = LAB / "reports"
PYTHON = ROOT / "benchmarks/.venv/bin/python"
UUIDS = [
    "GPU-c919cc4d-df44-8633-7870-f4f1ac6b21e4",
    "GPU-5e863c21-e0f3-44d3-5f6e-806a9e1efb67",
    "GPU-ef79a5da-b848-4f9d-0757-fef2c475b445",
    "GPU-7e8e4db9-0d09-83aa-6c18-5107564e3dc7",
    "GPU-7cd4029c-4d25-a4fb-f511-553261bcb77c",
    "GPU-1738707b-dfa6-96df-839a-a291d4272011",
]
TELEMETRY = "timestamp,index,uuid,pstate,utilization.gpu,utilization.memory,memory.used,temperature.gpu,power.draw,power.limit,clocks.sm,clocks.mem,pcie.link.gen.current,pcie.link.width.current"


def write(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def case(output, name, command, env, timeout):
    started = time.perf_counter()
    with (output / f"{name}.log").open("w") as log:
        process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log,
                                   stderr=subprocess.STDOUT, start_new_session=True)
        timed_out = False
        try:
            code = process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            os.killpg(process.pid, signal.SIGTERM)
            try:
                code = process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                code = process.wait()
    record = {"name": name, "command": [str(x) for x in command],
              "environment": {k: v for k, v in env.items()
                              if k.startswith(("CUDA_", "NCCL_", "CUBLAS_", "OMP_", "MKL_"))},
              "exit_code": code, "timed_out": timed_out,
              "wall_seconds": time.perf_counter() - started}
    write(output / f"{name}.receipt.json", record)
    print(f"{name}: exit={code}, {record['wall_seconds']:.2f}s", flush=True)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label", required=True)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.repeats < 1 or not args.label.replace("-", "").replace("_", "").isalnum():
        parser.error("Use a simple label and at least one repetition")
    output = ROOT / "benchmarks/results/gpu_setup" / args.label
    output.mkdir(parents=True, exist_ok=False)
    env = os.environ.copy()
    env.update(CUDA_DEVICE_ORDER="PCI_BUS_ID", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
               CUBLAS_WORKSPACE_CONFIG=":4096:8", PYTHONDONTWRITEBYTECODE="1")
    for key in list(env):
        if key.startswith("NCCL_"):
            del env[key]
    inventory = {}
    for name, command in {
        "gpu": ["nvidia-smi", "-q"], "topology": ["nvidia-smi", "topo", "-m"],
        "peer_read": ["nvidia-smi", "topo", "-p2p", "r"],
        "peer_write": ["nvidia-smi", "topo", "-p2p", "w"],
        "kernel": ["uname", "-a"], "pci_tree": ["lspci", "-t"],
        "processes": ["nvidia-smi", "--query-compute-apps=pid,gpu_uuid,process_name,used_memory",
                      "--format=csv,noheader"],
    }.items():
        result = subprocess.run(command, capture_output=True, text=True, check=False)
        inventory[name] = {"command": command, "exit_code": result.returncode,
                           "stdout": result.stdout, "stderr": result.stderr}
    for line in inventory["processes"]["stdout"].splitlines():
        if any(uuid in line for uuid in UUIDS):
            raise RuntimeError(f"Selected GPU has another compute owner: {line}")
    inventory["boot_arguments"] = Path("/proc/cmdline").read_text().strip()
    inventory["loaded_driver"] = Path("/proc/driver/nvidia/version").read_text()
    inventory["boot_id"] = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    inventory["iommu_domains"] = {
        str(p.parent.name): p.read_text().strip()
        for p in Path("/sys/kernel/iommu_groups").glob("*/type")}
    write(output / "inventory.json", inventory)
    samples = REPORTS / "p2p_driver_isolated_offline_cuda13_samples_v1/bin"
    compute = Path(__file__).with_name("compute.py")
    nccl = REPORTS / "p2p_driver_isolated_NCCL_control_worker_v1.py"
    sources = [Path(__file__), compute, nccl,
               samples / "p2pBandwidthLatencyTest", samples / "simpleP2P"]
    run = {"label": args.label, "started_utc": datetime.now(timezone.utc).isoformat(),
           "selected_uuids": UUIDS, "repeats": args.repeats,
           "source_sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                             for p in sources},
           "scope": "hardware and synthetic communication; real Gemma training is separate",
           "units": "decimal GB/s and TFLOP/s; raw seconds; device copies count read plus write",
           "cases": []}
    write(output / "run.json", run)
    with (output / "telemetry.csv").open("w") as telemetry_log:
        telemetry = subprocess.Popen(["nvidia-smi", f"--query-gpu={TELEMETRY}",
                                      "--format=csv", "--loop-ms=500"],
                                     stdout=telemetry_log, stderr=subprocess.STDOUT)
        try:
            for repeat in range(args.repeats):
                # Rotate the order between repetitions to reduce order/thermal bias.
                for gpu in list(range(6))[repeat % 6:] + list(range(6))[:repeat % 6]:
                    child = {**env, "CUDA_VISIBLE_DEVICES": UUIDS[gpu]}
                    name = f"compute_gpu{gpu}_r{repeat}"
                    run["cases"].append(case(output, name,
                        [str(PYTHON), str(compute), "--output", str(output / f"{name}.json")],
                        child, 120))
                name = f"compute_concurrent_r{repeat}"
                run["cases"].append(case(output, name,
                    [str(PYTHON), "-m", "torch.distributed.run", "--standalone", "--nproc-per-node=6",
                     str(compute), "--concurrent", "--output", str(output / f"{name}.json")],
                    {**env, "CUDA_VISIBLE_DEVICES": ",".join(UUIDS)}, 120))
                for pair_name, first, second in (("5090", 0, 1), ("4090", 3, 4), ("mixed", 0, 3)):
                    child = {**env, "CUDA_VISIBLE_DEVICES": f"{UUIDS[first]},{UUIDS[second]}"}
                    for tool, flags in (("p2pBandwidthLatencyTest", ["--numElems=16777216", "--p2p_read"]),
                                        ("simpleP2P", [])):
                        run["cases"].append(case(output, f"{pair_name}_{tool}_r{repeat}",
                            [str(samples / tool), *flags], child, 30))
                controls = ("default", "disabled") if repeat % 2 == 0 else ("disabled", "default")
                for control in controls:
                    child = {**env, "CUDA_VISIBLE_DEVICES": ",".join(UUIDS),
                             "NCCL_DEBUG": "INFO", "NCCL_DEBUG_SUBSYS": "INIT,GRAPH,P2P,SHM"}
                    if control == "disabled":
                        child["NCCL_P2P_DISABLE"] = "1"
                    run["cases"].append(case(output, f"nccl_{control}_r{repeat}",
                        [str(PYTHON), "-m", "torch.distributed.run", "--standalone", "--nproc-per-node=6",
                         str(nccl), "--execute", "--expected-uuids", ",".join(UUIDS),
                         "--p2p-control", control], child, 90))
                write(output / "run.json", run)
        finally:
            telemetry.terminate()
            telemetry.wait(timeout=10)
    run["finished_utc"] = datetime.now(timezone.utc).isoformat()
    run["failures"] = [c["name"] for c in run["cases"] if c["exit_code"]
                       and not ("simpleP2P" in c["name"] and c["exit_code"] == 2)]
    run["waived_peer_correctness"] = [c["name"] for c in run["cases"]
                                     if "simpleP2P" in c["name"] and c["exit_code"] == 2]
    write(output / "run.json", run)
    print(json.dumps({"output": str(output), "failures": run["failures"],
                      "waived_peer_correctness": run["waived_peer_correctness"]}), flush=True)
    return bool(run["failures"])


if __name__ == "__main__":
    raise SystemExit(main())
