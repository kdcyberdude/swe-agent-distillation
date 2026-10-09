"""Default-off, same-lease single-rank PM SFT diagnostic. No CUDA context here."""
from __future__ import annotations
import argparse
import ctypes
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import secrets
import signal
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE.parent))
from gpu_queue import LAB, UUIDS, sample
from pm_sft_pcie_nvml_v1 import RateObserver

WORKER = HERE.parent / "sft.py"
RANK_WRAPPER = HERE / "pm_sft_pcie_rank_v1.py"
BUILD = HERE / "pm_pcie_collector_v3_build"
COLLECTOR = BUILD / "pm_pcie_collector_v3"
LIBRARIES = str(BUILD) + ":/home/kd/.local/opt/nvidia/nsight-compute/2026.3.1/host/target-linux-x64"


def sha(path):
    with Path(path).open("rb") as file:
        digest = hashlib.sha256()
        for block in iter(lambda: file.read(1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


def write(path, value):
    temporary = path.with_suffix(".tmp")
    with temporary.open("x") as out:
        json.dump(value, out, indent=2)
        out.write("\n")
    os.replace(temporary, path)


def read_rows(path):
    if not path.exists():
        return []
    result = []
    for line in path.read_text().splitlines():
        try:
            result.append(json.loads(line))
        except json.JSONDecodeError:
            pass  # An unfinished concurrently written last line is not evidence.
    return result


def inherited_leases(lab, uuids):
    """Validate held OFDs without acquiring/upgrading a lease or nesting flock."""
    wanted = {str(lab / "lease.lock"): "READ", **{str(lab / "gpu-leases" / f"{u}.lock"): "WRITE" for u in uuids}}
    found = {}
    for entry in Path("/proc/self/fd").iterdir():
        try:
            path = os.readlink(entry)
            if path in wanted and path not in found:
                locks = Path(f"/proc/self/fdinfo/{entry.name}").read_text()
                if any("FLOCK" in line and wanted[path] in line.split() for line in locks.splitlines() if line.startswith("lock:")):
                    found[path] = int(entry.name)
        except FileNotFoundError:
            pass
    if set(found) != set(wanted):
        raise ValueError("Missing already-held inherited LAB SH / training UUID EX descriptors; run.py paths are insufficient")
    for path in found:
        with Path(path).open("r") as probe:
            try:
                fcntl.flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            raise ValueError("Inherited descriptor does not exclude a conflicting lease")
    return found


def owner_gate(snapshot, index, graphics, training_pids, collector_pid=None):
    gpu = snapshot["gpus"][index]
    if snapshot["active_lab_jobs"] or gpu["uuid"] != UUIDS[index]:
        raise ValueError("Lab admission or selected UUID changed")
    allowed = set(training_pids) | ({collector_pid} if collector_pid else set())
    for owner in gpu["owners"]:
        if owner["pid"] in graphics and owner["type"] == "G":
            continue
        if owner["pid"] not in allowed or owner["type"] not in ("C", "C+G", "G"):
            raise ValueError("Unexpected new GPU owner/type during selected-rank capture")


def collector_gate(records):
    configs = [r for r in records if r.get("type") == "config"]
    summaries = [r for r in records if r.get("type") == "summary"]
    decodes = [r for r in records if r.get("type") == "decode"]
    if (len(configs) != 1 or configs[0]["num_passes"] != 1 or not configs[0]["availability_verified_on_device"]
            or len(summaries) != 1 or summaries[0]["incomplete_trailing_samples"] != 0
            or not decodes or any(r["overflow"] or r["return_code"] or r["stop_reason"] not in (0, 2) for r in decodes)
            or any(r.get("type") == "error" for r in records)
            or not any(r.get("type") == "sampling_disabled" and r["success"] for r in records)):
        raise ValueError("Collector pass/overflow/drain/accounting evidence rejected")
    summary = summaries[0]
    begins = [r for r in records if r.get("type") == "finalization_begin"]
    ends = [r for r in records if r.get("type") == "finalization_end"]
    stability = [r for r in records if r.get("type") == "final_timestamp_stability"]
    if (summary.get("discarded_guard_samples") != 1 or decodes[-1]["stop_reason"] != 2
            or len(begins) != 1 or not begins[0]["sampling_stopped"] or not begins[0]["complete_drain"]
            or begins[0]["further_decode_calls"] != 0 or len(ends) != 1
            or not all(ends[0][key] for key in ("counter_image_unchanged", "all_metric_values_match_online", "strict_final_intervals_valid"))
            or [r["stage"] for r in stability] != ["before_metrics", "after_metrics"]
            or any(not r["all_bit_exact"] or r["samples_requeried"] != begins[0]["completed_samples"] for r in stability)):
        raise ValueError("V5 stopped-image/whole-guard0 protocol rejected")
    first, last = records.index(begins[0]), records.index(ends[0])
    if any(r.get("type") in ("decode", "clock_anchor") for r in records[first + 1:last]):
        raise ValueError("Decode/clock anchoring inside immutable finalization rejected")
    return summary


def process_usage(pid, allocation=None):
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        rss = int(Path(f"/proc/{pid}/statm").read_text().split()[1]) * os.sysconf("SC_PAGE_SIZE")
        cpu = (int(fields[11]) + int(fields[12])) / os.sysconf("SC_CLK_TCK")
        if allocation is not None:
            for task in Path(f"/proc/{pid}/task").iterdir():
                try:
                    if not os.sched_getaffinity(int(task.name)).issubset(allocation):
                        raise ValueError("Collection thread escaped its CPU allocation")
                except ProcessLookupError:
                    pass
        return rss, cpu
    except (FileNotFoundError, ProcessLookupError):
        return 0, 0.


def reap(process):
    if process is None or process.returncode is not None:
        return
    pid, status, usage = os.wait4(process.pid, os.WNOHANG)
    if pid:
        process.returncode = os.waitstatus_to_exitcode(status)
        process.measured_cpu_seconds = usage.ru_utime + usage.ru_stime


def stop(process):
    if process is None:
        return
    reap(process)
    if process.returncode is not None:
        return
    os.killpg(process.pid, signal.SIGTERM)
    deadline = time.monotonic() + 2
    while process.returncode is None and time.monotonic() < deadline:
        reap(process)
        time.sleep(.02)
    if process.returncode is None:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait(timeout=2)


def child_caps(cores, parent):
    if ctypes.CDLL(None).prctl(1, signal.SIGTERM, 0, 0, 0) != 0 or os.getppid() != parent:
        raise OSError("Parent-death signal setup failed")
    os.sched_setaffinity(0, cores)


def resource_gate(controller, collector, cores, native_reaped_cpu=0., rss_cap=1024**3, cpu_cap=120):
    own_rss, _ = process_usage(controller, set(cores))
    child_rss, child_cpu = process_usage(collector.pid, set(cores)) if collector and collector.returncode is None else (0, 0.)
    usage, children = resource.getrusage(resource.RUSAGE_SELF), resource.getrusage(resource.RUSAGE_CHILDREN)
    cpu = usage.ru_utime + usage.ru_stime + children.ru_utime + children.ru_stime - native_reaped_cpu + child_cpu
    if own_rss + child_rss > rss_cap or cpu > cpu_cap:
        raise ValueError("Controller+collector aggregate RSS/CPU budget exceeded")
    return {"rss_bytes": own_rss + child_rss, "cpu_seconds": cpu}


def rank_records(control, kind, config):
    paths = [control / f"rank{r}.{kind}.json" for r in range(6)]
    if not all(p.exists() for p in paths):
        return None
    rows = [json.loads(p.read_text()) for p in paths]
    if any(row["token"] != config["token"] or row["rank"] != r for r, row in enumerate(rows)):
        raise ValueError("Rank rendezvous token/order changed")
    return rows


def descendant(pid, ancestor):
    for _ in range(16):
        if pid == ancestor:
            return True
        try:
            fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
            pid = int(fields[1])
        except (FileNotFoundError, ProcessLookupError):
            return False
        if pid <= 1:
            return False
    return False


def stop_rank_groups(control, config, ancestor):
    # Torchrun gives each rank its own session. Its parent may need longer than
    # the two-second controller cleanup, so terminate verified rank groups too.
    groups = []
    for path in control.glob("rank*.boot.json"):
        row = json.loads(path.read_text())
        try:
            fields = Path(f"/proc/{row['pid']}/stat").read_text().rsplit(")", 1)[1].split()
            if (row["token"] == config["token"] and int(fields[19]) == row["proc_start_ticks"]
                    and descendant(row["pid"], ancestor) and os.getpgid(row["pid"]) == row["pgid"]
                    and row["pgid"] != os.getpgrp()):
                os.killpg(row["pgid"], signal.SIGTERM)
                groups.append(row)
        except (FileNotFoundError, ProcessLookupError):
            pass
    if groups:
        time.sleep(.1)
    for row in groups:
        try:
            fields = Path(f"/proc/{row['pid']}/stat").read_text().rsplit(")", 1)[1].split()
            if int(fields[19]) == row["proc_start_ticks"] and os.getpgid(row["pid"]) == row["pgid"]:
                os.killpg(row["pgid"], signal.SIGKILL)
        except (FileNotFoundError, ProcessLookupError):
            pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--enable-pm", action="store_true")
    parser.add_argument("--selected-gpu", type=int, choices=range(6), required=True)
    parser.add_argument("--repetition", type=int, default=1)
    parser.add_argument("--sampling-seconds", type=float, default=60)
    parser.add_argument("--trainer-timeout", type=int, default=1200)
    parser.add_argument("--native-rss-gib", type=float, default=200)
    parser.add_argument("--worker-sha256", required=True)
    parser.add_argument("--collector-cores", default="30,31")
    parser.add_argument("--trainer-cores", default=",".join(map(str, range(24))))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("worker_args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    arguments = args.worker_args[1:] if args.worker_args[:1] == ["--"] else args.worker_args
    if (not math.isfinite(args.sampling_seconds) or not 0 < args.sampling_seconds <= 60 or not 1 <= args.repetition <= 12
            or not 0 < args.trainer_timeout <= 2400 or not math.isfinite(args.native_rss_gib) or not 0 < args.native_rss_gib <= 255):
        parser.error("Use bounded sampling<=60s, update1–12 and trainer<=2400s")
    if sha(WORKER) != args.worker_sha256 or arguments[arguments.index("--model") + 1] != "31b" or "--output" in arguments:
        parser.error("Pin the current31B worker and let this controller set its fresh output")
    repeats = int(arguments[arguments.index("--repeats") + 1]) if "--repeats" in arguments else 3
    if args.repetition > repeats:
        parser.error("Selected update must exist")
    collection_cores = set(map(int, args.collector_cores.split(",")))
    trainer_cores = set(map(int, args.trainer_cores.split(",")))
    if not 0 < len(collection_cores) <= 2 or not trainer_cores or collection_cores & trainer_cores:
        parser.error("Separate at most two collection cores from declared training cores")
    plan = {"status": "prepared_only", "gpu_calls": 0, "enabled": args.enable_pm, "diagnostic_timing": True,
        "selected_physical_gpu": args.selected_gpu, "selected_uuid": UUIDS[args.selected_gpu], "repetition": args.repetition,
        "sampling_seconds_max": args.sampling_seconds, "collection_timeout_seconds": 120, "trainer_timeout_seconds": args.trainer_timeout,
        "collection_cpu_cores": sorted(collection_cores), "trainer_cpu_cores": sorted(trainer_cores), "collection_rss_bytes_max": 1024**3,
        "collection_cpu_seconds_max": 120, "profiler_extra_gpu_bytes_max": 32 * 1024**2,
        "native_training_rss_bytes_max": int(args.native_rss_gib * 1024**3),
        "scope": "One selected GPU device-wide covered PM update intervals during synchronized six-rank measured31B update; recorded GUI/other native context traffic included; timing excluded",
        "whole_update_dram_gb_s": None, "six_gpu_training_dram_gb_s": None}
    if not args.run:
        print(json.dumps(plan, indent=2))
        return
    original_affinity = os.sched_getaffinity(0)
    if not (collection_cores | trainer_cores).issubset(original_affinity):
        raise ValueError("Queue/controller admission must allocate both declared CPU masks")
    uuids = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
    if len(uuids) != 6 or set(uuids) != set(UUIDS):
        raise ValueError("Require the six existing training UUIDs; GPU6 excluded")
    descriptors = inherited_leases(LAB, uuids)
    manifest = json.loads((HERE / "pm-sft-pcie-collector-v3-attachment-v1.json").read_text())
    for path, expected in manifest["runtime_required_sha256"].items():
        if sha(path) != expected:
            raise ValueError("Sealed collector runtime/source changed: " + path)
    args.output.mkdir(parents=True, exist_ok=False)
    control, capture = args.output / "pm_sync", args.output / "pm"
    control.mkdir(mode=0o700); capture.mkdir(mode=0o700)
    token = secrets.token_hex(24)
    config = {"token": token, "uuids": uuids, "repetition": args.repetition, "worker_sha256": args.worker_sha256}
    write(control / "config.json", config)
    record = {**plan, "status": "started", "inherited_lease_paths_fds": descriptors,
        "boot_id": Path("/proc/sys/kernel/random/boot_id").read_text().strip(), "loaded_driver": Path("/proc/driver/nvidia/version").read_text(),
        "source_sha256": {str(p): sha(p) for p in (Path(__file__), RANK_WRAPPER, WORKER, HERE.parent / "energy.py", HERE / "pm_sft_pcie_nvml_v1.py")},
        "collector_manifest_sha256": sha(HERE / "pm-sft-pcie-collector-v3-attachment-v1.json"),
        "collector_runtime_sha256": manifest["runtime_required_sha256"],
        "collection_resource_scope": "Controller+collector+reaped telemetry children; native trainer/ranks are admitted separately and their reaped CPU is excluded. RSS is observed, not a cgroup hard cap."}
    snapshot = capture / "code"; snapshot.mkdir()
    for path in record["source_sha256"]:
        (snapshot / Path(path).name).write_bytes(Path(path).read_bytes())
    os.sched_setaffinity(0, collection_cores)
    trainer = collector = None
    rate_observer = RateObserver(capture / "nvml-pcie.jsonl", UUIDS[args.selected_gpu])
    collector_started = None
    native_reaped_cpu = 0.
    deadline = time.monotonic() + args.trainer_timeout
    command = [str(ROOT / "benchmarks/.venv/bin/python"), "-m", "torch.distributed.run", "--standalone", "--nnodes=1", "--nproc-per-node=6",
        str(RANK_WRAPPER), "--worker-sha256", args.worker_sha256, "--", *arguments, "--output", str(args.output)]
    record["trainer_command"] = command
    ready_rows = None
    last_owner_poll = 0.
    controller_pid = os.getpid()
    def interrupted(signum, frame):
        raise InterruptedError(f"Controller received signal{signum}")
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    try:
        before_training = sample(LAB)
        graphics = {o["pid"] for o in before_training["gpus"][args.selected_gpu]["owners"] if o["type"] == "G"}
        owner_gate(before_training, args.selected_gpu, graphics, set())
        record["baseline_graphics_pids"] = sorted(graphics)
        record["owners_before_training"] = before_training
        with (args.output / "trainer.log").open("x") as log, (capture / "capture.jsonl").open("x") as co, (capture / "capture.stderr").open("x") as ce:
            trainer = subprocess.Popen(command, cwd=ROOT, env={**os.environ, "PM_SFT_CONTROL_DIR": str(control)}, stdout=log,
                stderr=subprocess.STDOUT, pass_fds=tuple(descriptors.values()), start_new_session=True, preexec_fn=lambda: child_caps(trainer_cores, controller_pid))
            while True:
                reap(trainer); reap(collector)
                if rate_observer.error:
                    raise RuntimeError("Independent NVML observer failed: " + rate_observer.error)
                native_reaped_cpu = getattr(trainer, "measured_cpu_seconds", 0.)
                budget = resource_gate(os.getpid(), collector, collection_cores, native_reaped_cpu)
                record["peak_collection_rss_bytes"] = max(record.get("peak_collection_rss_bytes", 0), budget["rss_bytes"])
                record["peak_collection_cpu_seconds"] = max(record.get("peak_collection_cpu_seconds", 0.), budget["cpu_seconds"])
                native_pids = {trainer.pid} if trainer.returncode is None else set()
                for path in control.glob("rank*.boot.json"):
                    boot = json.loads(path.read_text())
                    try:
                        fields = Path(f"/proc/{boot['pid']}/stat").read_text().rsplit(")", 1)[1].split()
                        if boot["token"] == token and int(fields[19]) == boot["proc_start_ticks"] and descendant(boot["pid"], trainer.pid):
                            native_pids.add(boot["pid"])
                    except (FileNotFoundError, ProcessLookupError):
                        pass
                native_usage = [process_usage(pid, trainer_cores) for pid in native_pids]
                native_rss = sum(value[0] for value in native_usage)
                record["peak_summed_native_training_rss_bytes"] = max(record.get("peak_summed_native_training_rss_bytes", 0), native_rss)
                if native_rss > args.native_rss_gib * 1024**3:
                    raise ValueError("Declared aggregate native trainer/rank RSS exceeded")
                if time.monotonic() >= deadline:
                    raise TimeoutError("SFT controller trainer deadline exceeded")
                rows = rank_records(control, "ready", config)
                if rows and ready_rows is None:
                    if (len({row["pid"] for row in rows}) != 6 or any(row["world"] != 6 or not descendant(row["pid"], trainer.pid)
                            or row["pgid"] != os.getpgid(row["pid"]) or row["uuid"] != uuids[row["rank"]]
                            or row["worker_sha256"] != args.worker_sha256 or row["repetition"] != args.repetition for row in rows)):
                        raise ValueError("Warmed rank admission differs")
                    ready_rows = rows
                    record["native_training_ready"] = rows
                    selected = rows[uuids.index(UUIDS[args.selected_gpu])]
                    before = sample(LAB)
                    training_pids = {row["pid"] for row in rows}
                    record["native_training_pids"] = sorted(training_pids)
                    record["selected_rank"] = selected["rank"]
                    owner_gate(before, args.selected_gpu, graphics, training_pids)
                    record["paused_native_training_baseline"] = before
                    record["baseline_graphics_pids"] = sorted(graphics)
                    if args.enable_pm:
                        chip = "ad102" if args.selected_gpu in (2, 3, 4) else "gb202"
                        fds = (descriptors[str(LAB / "lease.lock")], descriptors[str(LAB / "gpu-leases" / f"{UUIDS[args.selected_gpu]}.lock")])
                        command = [str(COLLECTOR), "--collect", chip, str(args.selected_gpu), *map(str, fds),
                            ",".join(map(str, sorted(graphics | training_pids))), str(args.sampling_seconds), str(capture)]
                        record["collector_command"] = command
                        collector = subprocess.Popen(command, env={**os.environ, "LD_LIBRARY_PATH": LIBRARIES, "CUDA_VISIBLE_DEVICES": UUIDS[args.selected_gpu],
                            "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2"}, stdout=co, stderr=ce,
                            pass_fds=fds, start_new_session=True, preexec_fn=lambda: child_caps(collection_cores, controller_pid))
                        collector_started = time.monotonic()
                    else:
                        write(control / "release.json", {"token": token, "status": "ready", "pm_enabled": False})
                if collector:
                    records = read_rows(capture / "capture.jsonl") if not (control / "release.json").exists() or (collector.returncode is not None and "counter_summary" not in record) else []
                    ready = next((r for r in records if r.get("type") == "ready"), None)
                    if ready and not (control / "release.json").exists():
                        if collector.returncode is not None:
                            raise RuntimeError("Collector ended before the warmed ranks were released")
                        targets = [r for r in records if r.get("type") == "target"]
                        if len(targets) != 1 or ready["device_used_after_guard"] - targets[0]["setup_device_used_before"] > 32 * 1024**2:
                            raise ValueError("Profiler-extra allocation exceeded paused native baseline")
                        owner_gate(sample(LAB), args.selected_gpu, graphics, training_pids, collector.pid)
                        rate_observer.start()
                        record["collector_ready"] = ready
                        record["profiler_memory_accounting"] = targets[0]
                        write(control / "release.json", {"token": token, "status": "ready", "pm_enabled": True})
                    if collector.returncode is not None and "counter_summary" not in record:
                        if collector.returncode:
                            raise RuntimeError("Collector failed; inspect retained raw files")
                        record["counter_summary"] = collector_gate(records)
                    elif time.monotonic() - collector_started > 120:
                        if collector.returncode is None:
                            raise TimeoutError("Collector exceeded120-second setup/sample/drain limit")
                    if collector.returncode is None and time.monotonic() - last_owner_poll >= 1:
                        current = sample(LAB)
                        owner_gate(current, args.selected_gpu, graphics, training_pids, collector.pid)
                        # Native SFT allocations may change after release: record them,
                        # never call total training growth a profiler-only32MiB delta.
                        memory = current["gpus"][args.selected_gpu]["memory_mib"]
                        record["peak_observed_native_plus_profiler_memory_mib"] = max(memory, record.get("peak_observed_native_plus_profiler_memory_mib", 0))
                        last_owner_poll = time.monotonic()
                    if rank_records(control, "stop", config) and collector.returncode is None and not record.get("stop_sent"):
                        os.killpg(collector.pid, signal.SIGINT)
                        record["stop_sent"] = True
                if trainer.returncode is not None:
                    if trainer.returncode or ready_rows is None or rank_records(control, "stop", config) is None:
                        raise RuntimeError("Trainer exited before complete selected-update boundaries")
                    if not collector or collector.returncode is not None:
                        break
                time.sleep(.1)
            rate_observer.stop()
            record.update(status="selected_rank_diagnostic_completed", rank_starts=rank_records(control, "start", config), rank_stops=rank_records(control, "stop", config))
    except BaseException as error:
        record.update(status="failed", error=f"{type(error).__name__}: {error}")
        if not (control / "release.json").exists():
            write(control / "release.json", {"token": token, "status": "abort"})
        raise
    finally:
        stop(collector)
        if trainer and trainer.returncode is None:
            stop_rank_groups(control, config, trainer.pid)
        stop(trainer)
        if rate_observer.thread is not None and rate_observer.thread.is_alive():
            try:
                rate_observer.stop()
            except BaseException as error:
                record.update(status="failed", nvml_observer_error=str(error))
        record.update(collector_exit_code=collector.returncode if collector else None, trainer_exit_code=trainer.returncode if trainer else None)
        record["output_sha256"] = {str(p): sha(p) for p in args.output.rglob("*") if p.is_file()}
        write(capture / "receipt.json", record)
    print(json.dumps({"status": record["status"], "receipt": str(capture / "receipt.json"), "whole_update_dram_gb_s": None}))


if __name__ == "__main__":
    main()
