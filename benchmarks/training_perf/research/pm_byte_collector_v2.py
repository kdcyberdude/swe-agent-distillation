"""Explicit root-scheduled pilot; --plan is CPU-only, --run uses one reserved GPU.

Reuse existing reservation FDs; never change the queue, services, or SFT worker.
Copy payload is recorded separately and is never substituted for DRAM counters.
"""
from __future__ import annotations
import argparse
import ctypes
import hashlib
import json
import math
import os
import resource
from pathlib import Path
import signal
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from gpu_queue import LAB, UUIDS, reservation, sample

BUILD = HERE / "pm_byte_collector_v2_build"
COLLECTOR = BUILD / "pm_byte_collector_v2"
WORKLOAD = BUILD / "pm_byte_collector_v2_copy"
LIBRARIES = str(BUILD) + ":/home/kd/.local/opt/nvidia/nsight-compute/2026.3.1/host/target-linux-x64"

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def rows(path):
    result = []
    for line in path.read_text().splitlines():
        try:
            result.append(json.loads(line))
        except json.JSONDecodeError:
            pass  # A concurrently written final line is read on the next poll.
    return result

def rss(pid):
    try:
        return int(Path(f"/proc/{pid}/statm").read_text().split()[1]) * os.sysconf("SC_PAGE_SIZE")
    except FileNotFoundError:
        return 0

def cpu_usage(pid, allocation):
    try:
        text = Path(f"/proc/{pid}/stat").read_text()
        values = text[text.rfind(")") + 2:].split()
        seconds = (int(values[11]) + int(values[12])) / os.sysconf("SC_CLK_TCK")
        for thread in Path(f"/proc/{pid}/task").iterdir():
            try:
                if not os.sched_getaffinity(int(thread.name)).issubset(allocation):
                    raise RuntimeError("Pilot SDK thread escaped the two-core CPU allocation")
            except ProcessLookupError:
                pass
        return seconds
    except FileNotFoundError:
        return 0.

def graphics_baseline(telemetry, index):
    gpu = telemetry["gpus"][index]
    if telemetry["active_lab_jobs"] or gpu["utilization"] > 5 or any(o["type"] != "G" for o in gpu["owners"]):
        raise RuntimeError("Lab, selected compute owner, or existing GPU activity prevents pilot admission")
    return {owner["pid"] for owner in gpu["owners"]}

def check_current_owners(gpu, graphics, workload_pid, collector_pid):
    for owner in gpu["owners"]:
        if owner["pid"] in graphics:
            if owner["type"] != "G":
                raise RuntimeError("Recorded graphics owner acquired unexpected compute scope")
        elif owner["pid"] not in (workload_pid, collector_pid):
            raise RuntimeError("Unexpected new GPU context owner during pilot")

def child_caps():
    # Parent is single threaded. Kill bounded children if their controller dies.
    if ctypes.CDLL(None).prctl(1, signal.SIGTERM, 0, 0, 0) != 0:
        raise OSError("PR_SET_PDEATHSIG failed")

def stop(process):
    if process is None or process.poll() is not None:
        return
    os.killpg(process.pid, signal.SIGTERM)
    try:
        process.wait(timeout=2)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait(timeout=2)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--gpu", type=int, choices=range(6), required=True)
    parser.add_argument("--mode", choices=("idle", "copy"), default="copy")
    parser.add_argument("--seconds", type=float, default=10)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not math.isfinite(args.seconds) or not 0 < args.seconds <= 10:
        parser.error("Use at most ten useful GPU seconds per pilot")
    if args.mode == "idle" and args.seconds > 2:
        parser.error("Idle proof is bounded to two seconds")
    cores = sorted(os.sched_getaffinity(0))[:2]
    os.sched_setaffinity(0, cores)
    manifest = json.loads((HERE / "pm_byte_collector_v2.json").read_text())
    for path, expected in manifest["runtime_required_sha256"].items():
        if sha(path) != expected:
            raise RuntimeError(f"Sealed source/library evidence changed: {path}")
    plan = {"physical_index": args.gpu, "uuid": UUIDS[args.gpu], "mode": args.mode,
            "resource_protocol_version": 2, "sdk_thread_ceiling_per_collector": 32,
            "aggregate_cpu_seconds_max": 120,
            "useful_seconds_max": args.seconds, "collector_seconds_max": args.seconds + 4,
            "outer_timeout_seconds": 60, "collector_extra_gpu_bytes_max": 32 * 1024**2,
            "workload_buffer_bytes": 256 * 1024**2 if args.mode == "copy" else 0,
            "host_rss_bytes_max": 1024**3, "cpu_affinity": cores,
            "six_gpu_training_dram_gb_s": None}
    if not args.run:
        print(json.dumps({"status": "prepared_only", "gpu_calls": 0, **plan}, indent=2))
        return
    if args.output is None:
        parser.error("--run requires a fresh --output directory")
    args.output.mkdir(parents=True, exist_ok=False)
    record = {"status": "started", **plan, "source_sha256": manifest["evidence_sha256"],
              "boot_id": Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
              "loaded_driver": Path("/proc/driver/nvidia/version").read_text(),
              "collector_environment": {"LD_LIBRARY_PATH": LIBRARIES, "CUDA_VISIBLE_DEVICES": UUIDS[args.gpu]},
              "whole_update_dram_gb_s": None}
    workload = collector = None
    deadline = time.monotonic() + 60
    def check():
        if time.monotonic() >= deadline:
            raise TimeoutError("Pilot reached sixty-second process-group deadline")
        total = sum(rss(p) for p in (os.getpid(), *(x.pid for x in (workload, collector) if x)))
        record["peak_summed_rss_bytes"] = max(total, record.get("peak_summed_rss_bytes", 0))
        if total > 1024**3:
            raise RuntimeError("Pilot controller/workload/collector exceed one GiB summed RSS")
        own = resource.getrusage(resource.RUSAGE_SELF)
        reaped = resource.getrusage(resource.RUSAGE_CHILDREN)
        cpu_total = own.ru_utime + own.ru_stime + reaped.ru_utime + reaped.ru_stime
        cpu_usage(os.getpid(), set(cores))  # Verify the controller's own thread affinities.
        cpu_total += sum(cpu_usage(x.pid, set(cores)) for x in (workload, collector) if x and x.returncode is None)
        record["peak_observed_aggregate_cpu_seconds"] = max(cpu_total, record.get("peak_observed_aggregate_cpu_seconds", 0.))
        if cpu_total > 120:
            raise RuntimeError("Pilot exceeds120 aggregate CPU seconds")
    def wait_record(process, path, kind):
        while True:
            check()
            matches = [r for r in rows(path) if r.get("type") == kind]
            if matches:
                return matches[-1]
            if process.poll() is not None:
                raise RuntimeError(f"Process exited before {kind}: {process.returncode}")
            time.sleep(.05)
    try:
        with reservation(LAB, [args.gpu]) as fds:
            record["inherited_lease_fds"] = list(fds)
            before = sample(LAB)
            graphics = graphics_baseline(before, args.gpu)
            record["baseline_graphics_pids"] = sorted(graphics)
            record["device_counter_scope"] = "Device-wide bytes include retained baseline GUI contexts and the declared workload/collector; no pure-payload attribution."
            record["owners_before"] = before
            name = subprocess.check_output(["nvidia-smi", "--id=" + UUIDS[args.gpu], "--query-gpu=name", "--format=csv,noheader"], text=True, timeout=10).strip()
            chip = "ad102" if "4090" in name else "gb202" if "5090" in name else None
            if chip is None:
                raise RuntimeError("Selected board is not an RTX4090/5090")
            record["device_name"] = name
            env = {**os.environ, "LD_LIBRARY_PATH": LIBRARIES, "CUDA_VISIBLE_DEVICES": UUIDS[args.gpu],
                   "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2"}
            with (args.output / "workload.jsonl").open("x") as wo, (args.output / "workload.stderr").open("x") as we, (args.output / "capture.jsonl").open("x") as co, (args.output / "capture.stderr").open("x") as ce:
                record["workload_command"] = [str(WORKLOAD), args.mode, str(args.seconds)]
                workload = subprocess.Popen(record["workload_command"], env=env, stdin=subprocess.PIPE, stdout=wo, stderr=we,
                                            pass_fds=fds, start_new_session=True, preexec_fn=child_caps, text=True)
                record["workload_ready"] = wait_record(workload, args.output / "workload.jsonl", "workload_ready")
                baseline = sample(LAB)
                check_current_owners(baseline["gpus"][args.gpu], graphics, workload.pid, None)
                record["paused_preallocated_baseline"] = baseline
                record["collector_command"] = [str(COLLECTOR), "--collect", chip, str(args.gpu), *(str(x) for x in fds),
                                               ",".join(str(pid) for pid in sorted(graphics | {workload.pid})), str(args.seconds + 4), str(args.output)]
                collector = subprocess.Popen(record["collector_command"], env=env, stdout=co, stderr=ce,
                                             pass_fds=fds, start_new_session=True, preexec_fn=child_caps)
                record["collector_ready"] = wait_record(collector, args.output / "capture.jsonl", "ready")
                peak_memory = baseline["gpus"][args.gpu]["memory_mib"]
                last_memory_poll = 0.
                workload.stdin.write("go\n")
                workload.stdin.flush()
                while workload.poll() is None:
                    check()
                    if collector.poll() is not None:
                        raise RuntimeError("Collector exited during known workload")
                    if time.monotonic() - last_memory_poll >= 1:
                        telemetry = sample(LAB)
                        check_current_owners(telemetry["gpus"][args.gpu], graphics, workload.pid, collector.pid)
                        current_memory = telemetry["gpus"][args.gpu]["memory_mib"]
                        peak_memory = max(peak_memory, current_memory)
                        record["sampling_peak_gpu_memory_mib"] = peak_memory
                        record["sampling_peak_delta_mib"] = peak_memory - baseline["gpus"][args.gpu]["memory_mib"]
                        if record["sampling_peak_delta_mib"] > 32:
                            raise RuntimeError("Sampler/fixed-buffer pilot exceeds32MiB memory delta")
                        last_memory_poll = time.monotonic()
                    time.sleep(.1)
                if workload.returncode:
                    raise RuntimeError("Known workload failed")
                record["workload_done"] = wait_record(workload, args.output / "workload.jsonl", "workload_done")
                if collector.poll() is None:
                    os.killpg(collector.pid, signal.SIGINT)
                while collector.poll() is None:
                    check()
                    time.sleep(.05)
                if collector.returncode:
                    raise RuntimeError("PM collection rejected; inspect retained raw evidence")
                record["counter_summary"] = wait_record(collector, args.output / "capture.jsonl", "summary")
                record["owners_after"] = sample(LAB)
                check_current_owners(record["owners_after"]["gpus"][args.gpu], graphics, workload.pid, collector.pid)
                record["status"] = "device_component_pilot_complete"
    except BaseException as error:
        record["status"] = "failed"
        record["error"] = str(error)
        raise
    finally:
        stop(collector)
        stop(workload)
        record["collector_exit_code"] = collector.poll() if collector else None
        record["workload_exit_code"] = workload.poll() if workload else None
        own = resource.getrusage(resource.RUSAGE_SELF)
        children = resource.getrusage(resource.RUSAGE_CHILDREN)
        record["final_aggregate_cpu_seconds"] = own.ru_utime + own.ru_stime + children.ru_utime + children.ru_stime
        record["cpu_accounting_scope"] = "Controller plus all its reaped children, including SDK threads and telemetry subprocesses; no activity derived from thread count."
        record["finished_monotonic_seconds"] = time.monotonic()
        record["output_sha256"] = {str(p): sha(p) for p in args.output.iterdir() if p.is_file()}
        (args.output / "pilot-receipt.json").write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps({"status": record["status"], "receipt": str(args.output / "pilot-receipt.json"),
                      "six_gpu_training_dram_gb_s": None}))

if __name__ == "__main__":
    main()
