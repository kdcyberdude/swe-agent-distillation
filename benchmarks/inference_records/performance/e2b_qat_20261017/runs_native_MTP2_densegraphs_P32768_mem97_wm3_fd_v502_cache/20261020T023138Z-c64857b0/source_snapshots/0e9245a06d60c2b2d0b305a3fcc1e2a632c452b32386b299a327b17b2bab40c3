"""Local bounded queue; ownership/leases, not low utilization, determine availability.

enqueue MANIFEST (or enqueue --smoke LABEL); run [--once]; status; watch --timeout 30.
Ready manifests declare label, kind (cpu/diagnostic/performance), command argv,
gpus (physical 0–5), cpu_threads, max_ram_gib, timeout_seconds, decision and
source_sha256 (absolute file paths). Workers run directly, not inside run.py.
Optional worker_threads caps each rank's math threads within the CPU allocation.
{output} expands to the immutable job directory's worker subdirectory.
RAM enforcement samples total process-group RSS; it is conservative for shared
pages and is not a hard cgroup limit. CPU affinity/thread caps and group timeouts
are enforced. No sudo, driver changes, network requests or CUDA contexts here.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack, contextmanager
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import xml.etree.ElementTree as XML

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "benchmarks/gpu_setup"))
from run import UUIDS  # Canonical installed physical training-GPU mapping.

SCRIPTS = ROOT / "benchmarks/training_perf"
LAB = ROOT / "grpo_workstation_lab/orchestration"
DEFAULT_QUEUE = ROOT / "benchmarks/results/training_perf/gpu_queue"
EXCLUDED_UUID = "GPU-de4ab831-1ea8-9d1b-1077-336952bb134c"


def utc():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value, *, exclusive=False):
    data = json.dumps(value, indent=2) + "\n"
    if exclusive:
        with path.open("x") as file:
            file.write(data)
    else:
        temporary = path.with_suffix(".tmp")
        temporary.write_text(data)
        os.replace(temporary, path)


@contextmanager
def reservation(lab, indices):
    # Same protocol as run.gpu_leases: legacy admission takes lab EX, registers
    # active_lab_jobs, then unlocks. Keep SH + sorted UUID EX for worker lifetime.
    # Inherit these FDs into the worker so daemon death cannot release its lease.
    with ExitStack() as stack:
        paths = [lab / "lease.lock"] + [lab / "gpu-leases" / f"{UUIDS[i]}.lock" for i in sorted(indices, key=lambda i: UUIDS[i])]
        (lab / "gpu-leases").mkdir(exist_ok=True)
        handles = [stack.enter_context(path.open("a")) for path in paths]
        for index, handle in enumerate(handles):
            fcntl.flock(handle, (fcntl.LOCK_SH if index == 0 else fcntl.LOCK_EX) | fcntl.LOCK_NB)
        yield tuple(handle.fileno() for handle in handles)


def sample(lab):
    document = XML.fromstring(subprocess.check_output(["nvidia-smi", "-q", "-x"], text=True, timeout=10))
    gpus = {}
    for index, gpu in enumerate(document.findall("gpu")):
        uuid = gpu.findtext("uuid")
        if index == 6 or uuid == EXCLUDED_UUID:
            continue
        if index >= 6 or uuid != UUIDS[index]:
            raise ValueError("Installed GPU indices do not match the canonical UUID mapping")
        owners = [{"pid": int(p.findtext("pid")), "type": p.findtext("type"),
                   "name": p.findtext("process_name")} for p in gpu.findall("processes/process_info")]
        if any(not owner["type"] for owner in owners):
            raise ValueError("GPU owner type is unavailable")
        gpus[index] = {"uuid": uuid, "utilization": int(gpu.findtext("utilization/gpu_util").split()[0]),
            "memory_mib": int(gpu.findtext("fb_memory_usage/used").split()[0]), "owners": owners}
    if set(gpus) != set(range(6)):
        raise ValueError("Missing training GPU telemetry")
    state = json.loads((lab / "state.json").read_text())
    if not isinstance(state.get("active_lab_jobs"), list):
        raise ValueError("Lab ownership state is unavailable")
    # Historical leases are retained evidence; only registered active jobs block.
    return {"gpus": gpus, "active_lab_jobs": state["active_lab_jobs"]}


def group_processes(pgid):
    found = {}
    for path in Path("/proc").glob("[0-9]*/stat"):
        try:
            text = path.read_text()
            fields = text[text.rfind(")") + 2:].split()
            if int(fields[2]) == pgid and fields[0] != "Z":
                found[int(path.parent.name)] = int(fields[21]) * os.sysconf("SC_PAGE_SIZE")
        except (FileNotFoundError, ProcessLookupError):
            pass
    return found


def terminate(process):
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(process.pid, sig)
        except ProcessLookupError:
            break
        deadline = time.monotonic() + 1
        while group_processes(process.pid) and time.monotonic() < deadline:
            process.poll()
            time.sleep(.02)
    return process.wait(timeout=5)


def validate(job, *, verify_sources=True):
    label = job["label"]
    if not isinstance(label, str) or not label.replace("_", "").replace("-", "").isalnum():
        raise ValueError("Use a simple unique job label")
    indices, kind = job["gpus"], job["kind"]
    if (not isinstance(indices, list) or any(type(i) is not int or i not in range(6) for i in indices)
            or len(set(indices)) != len(indices) or kind not in ("cpu", "diagnostic", "performance")
            or kind == "cpu" and indices or kind == "diagnostic" and not indices
            or kind == "performance" and indices != list(range(6))):
        raise ValueError("CPU jobs use no GPUs; diagnostics use distinct GPUs0–5; performance reserves all six")
    for key, maximum in (("cpu_threads", 32), ("timeout_seconds", 7200)):
        if type(job[key]) is not int or not 1 <= job[key] <= maximum:
            raise ValueError(f"Invalid {key}")
    threads = job.get("worker_threads", job["cpu_threads"])
    if type(threads) is not int or not 1 <= threads <= job["cpu_threads"]:
        raise ValueError("worker_threads must fit the declared CPU allocation")
    if type(job["max_ram_gib"]) not in (int, float) or not math.isfinite(job["max_ram_gib"]) or not 0 < job["max_ram_gib"] <= 256:
        raise ValueError("Declare a bounded positive RAM maximum")
    if not isinstance(job["decision"], str) or not job["decision"].strip():
        raise ValueError("A recorded experiment decision is required")
    argv = job["command"]
    interpreters = {Path(sys.executable).resolve(), Path("/usr/bin/python3").resolve(),
        (ROOT / "benchmarks/.venv/bin/python").resolve(), (ROOT / "benchmarks/.venv/bin/torchrun").resolve()}
    if not isinstance(argv, list) or not argv or any(not isinstance(arg, str) for arg in argv) or Path(argv[0]).resolve() not in interpreters:
        raise ValueError("Only direct Python/torchrun benchmark argv is supported; no shell")
    entries = [Path(arg).resolve() for arg in argv[1:] if arg.endswith(".py")]
    if not entries or not entries[0].is_relative_to(SCRIPTS) or entries[0].name == "run.py":
        raise ValueError("Declare a local training_perf worker, not a second lease launcher")
    torchrun = (ROOT / "benchmarks/.venv/bin/torchrun").resolve()
    if (Path(argv[0]).resolve() != torchrun and Path(argv[1]).resolve() != entries[0]
            or Path(argv[0]).resolve() == torchrun and any(arg in ("--module", "-m", "--no-python") for arg in argv)):
        raise ValueError("Inline/module execution is outside the declared benchmark entry script")
    sources = job["source_sha256"]
    if not isinstance(sources, dict) or str(entries[0]) not in sources:
        raise ValueError("Pin the worker and its declared local dependencies")
    for name, digest in sources.items():
        path = Path(name)
        if not path.is_absolute() or not path.is_relative_to(ROOT) or verify_sources and sha(path) != digest:
            raise ValueError(f"Source changed or is not local: {name}")
    cap = job.get("max_gpu_memory_mib", {})
    if cap and (set(cap) != {str(i) for i in indices} or any(type(v) is not int or v <= 0 for v in cap.values())):
        raise ValueError("Optional GPU memory caps must cover the selected physical indices")
    environment = job.get("environment", {})
    if not isinstance(environment, dict) or any(not key.startswith(("NCCL_", "CUBLAS_", "PYTORCH_")) or not isinstance(value, str) for key, value in environment.items()):
        raise ValueError("Optional pinned environment only supports NCCL/CUBLAS/PYTORCH variables")
    return job


def enqueue(queue, job):
    validate(job)
    directory = queue / "jobs" / job["label"]
    directory.mkdir(parents=True, exist_ok=False)
    write(directory / "job.json", job, exclusive=True)
    snapshots = directory / "sources"
    snapshots.mkdir()
    for name, digest in job["source_sha256"].items():
        target = snapshots / digest
        if not target.exists():
            target.write_bytes(Path(name).read_bytes())
    ready = queue / "ready"
    ready.mkdir(exist_ok=True)
    write(ready / f"{time.time_ns()}-{job['label']}.json", job, exclusive=True)
    return directory


class Dispatcher:
    def __init__(self, queue, lab=LAB, *, sensor=sample, debounce=10, underutilized=45, slots=2, cpu=8, ram=32):
        self.queue, self.lab, self.sensor = queue, lab, sensor
        self.debounce, self.underutilized, self.slots, self.cpu, self.ram = debounce, underutilized, slots, cpu, ram
        self.running, self.free_since, self.low_since, self.previous, self.blocked = {}, {}, {}, None, {}
        queue.mkdir(parents=True, exist_ok=True)
        (queue / "ready").mkdir(exist_ok=True)

    def event(self, kind, **fields):
        with (self.queue / "events.jsonl").open("a") as file:
            file.write(json.dumps({"utc": utc(), "event": kind, **fields}) + "\n")

    def finish(self, label, reason, *, violation=None):
        active = self.running.pop(label)
        process, job = active["process"], active["job"]
        code = terminate(process) if process.poll() is None or group_processes(process.pid) else process.returncode
        active["log"].close()
        active["leases"].close()
        receipt = {"label": label, "finished_utc": utc(), "exit_code": code, "reason": reason,
            "timed_out": reason == "timeout", "wall_seconds": time.monotonic() - active["began"],
            "command": active["command"], "gpus": job["gpus"], "decision": job["decision"]}
        if violation is not None:
            receipt["resource_violation"] = violation
        write(self.queue / "jobs" / label / "receipt.json", receipt, exclusive=True)
        self.event("job_finished", **receipt)

    def tick(self, *, dispatch=True):
        now = time.monotonic()
        for label, active in list(self.running.items()):
            process, job = active["process"], active["job"]
            reason = "completed" if process.poll() is not None else "timeout" if now - active["began"] >= job["timeout_seconds"] else None
            if reason is None and sum(group_processes(process.pid).values()) > job["max_ram_gib"] * 2**30:
                reason = "ram_limit"
            if reason:
                self.finish(label, reason)
        ready = []
        for path in sorted((self.queue / "ready").glob("*.json")):
            try:
                job = json.loads(path.read_text())
                if not isinstance(job, dict) or not isinstance(job.get("label"), str) or not job["label"].replace("_", "").replace("-", "").isalnum():
                    raise ValueError("Malformed ready job label")
                if (self.queue / "jobs" / job["label"] / "receipt.json").exists():
                    raise ValueError("A terminal historical job cannot be relaunched")
                ready.append((path, job))
            except (ValueError, OSError) as exception:
                rejected = self.queue / "rejected"
                rejected.mkdir(exist_ok=True)
                path.rename(rejected / path.name)
                self.event("job_rejected", label=path.stem, detail=str(exception))
        snapshot, error, states = None, None, {}
        try:
            snapshot = self.sensor(self.lab)
            for index, gpu in snapshot["gpus"].items():
                reason = "lab_active" if snapshot["active_lab_jobs"] else "compute_owned" if any(p["type"] != "G" for p in gpu["owners"]) else "activity" if gpu["utilization"] > 5 else "free"
                try:
                    with reservation(self.lab, [index]):
                        pass
                except BlockingIOError:
                    reason = "lease_reserved"
                if reason == "free":
                    self.free_since.setdefault(index, now)
                    if now - self.free_since[index] < self.debounce:
                        reason = "debouncing"
                else:
                    self.free_since.pop(index, None)
                reserved_idle = reason in ("lab_active", "compute_owned", "lease_reserved") and gpu["utilization"] <= 5
                if reserved_idle:
                    self.low_since.setdefault(index, now)
                else:
                    self.low_since.pop(index, None)
                states[str(index)] = {**gpu, "reason": reason,
                    "underutilized_reserved": reserved_idle and now - self.low_since[index] >= self.underutilized,
                    "reserved_idle_seconds": now - self.low_since[index] if reserved_idle else 0}
            for label, active in list(self.running.items()):
                caps = active["job"].get("max_gpu_memory_mib", {})
                exceeded = {i: {"observed_memory_mib": snapshot["gpus"][int(i)]["memory_mib"],
                    "baseline_memory_mib": active["baseline_memory"][int(i)], "maximum_added_memory_mib": cap}
                    for i, cap in caps.items()
                    if snapshot["gpus"][int(i)]["memory_mib"] - active["baseline_memory"][int(i)] > cap}
                if exceeded:
                    self.finish(label, "gpu_memory_limit", violation={"gpus": exceeded})
        except Exception as exception:
            error = f"{type(exception).__name__}: {exception}"
            self.free_since.clear()
        orphans = [path.parent.name for path in (self.queue / "jobs").glob("*/launch.json")
            if not (path.parent / "receipt.json").exists() and path.parent.name not in self.running]
        paused = (self.queue / "PAUSED").exists() or (self.queue / "GOAL_INACTIVE").exists()
        if dispatch and not error and not paused and not orphans:
            for path, job in ready:
                if any(active["job"]["kind"] == "performance" for active in self.running.values()):
                    break
                try:
                    if job != json.loads((self.queue / "jobs" / job["label"] / "job.json").read_text()):
                        raise ValueError("Ready recipe differs from its immutable archived job")
                    validate(job, verify_sources=False)
                    if job["cpu_threads"] > self.cpu or job["max_ram_gib"] > self.ram:
                        raise ValueError("Job exceeds dispatcher CPU/RAM budget")
                    performance = job["kind"] == "performance"
                    busy = performance and bool(self.running)
                    fits = len(self.running) < self.slots and sum(a["job"]["cpu_threads"] for a in self.running.values()) + job["cpu_threads"] <= self.cpu and sum(a["job"]["max_ram_gib"] for a in self.running.values()) + job["max_ram_gib"] <= self.ram
                    free = all(states[str(i)]["reason"] == "free" for i in job["gpus"])
                    admit = not busy and fits and free and not snapshot["active_lab_jobs"]
                    if admit:
                        validate(job)  # Hash pinned inputs only when resources admit the job.
                except (ValueError, OSError, KeyError, TypeError) as exception:
                    directory = self.queue / "jobs" / job["label"]
                    directory.mkdir(parents=True, exist_ok=True)
                    write(directory / "receipt.json", {"label": job["label"], "reason": "rejected", "detail": str(exception), "finished_utc": utc()}, exclusive=True)
                    path.unlink()
                    self.event("job_rejected", label=job["label"], detail=str(exception))
                    continue
                if admit:
                    try:
                        self.launch(job, path)
                        for index in job["gpus"]:
                            states[str(index)]["reason"] = "lease_reserved"
                            self.free_since.pop(index, None)
                    except BlockingIOError:
                        pass
                    except (ValueError, OSError) as exception:
                        detail = str(exception)
                        if self.blocked.get(job["label"]) != detail:
                            self.event("launch_paused", label=job["label"], detail=detail)
                            self.blocked[job["label"]] = detail
                if performance:  # FIFO barrier prevents later probes starving a controlled comparison.
                    break
        pending = [job["label"] for path, job in ready if path.exists()]
        transition = {"availability": {i: [s["reason"], s["underutilized_reserved"]] for i, s in states.items()},
            "sensing_error": error, "paused": paused, "running": sorted(self.running), "pending": pending, "orphaned_jobs": orphans,
            "idle_reason": "no-ready-work" if not pending and not self.running else "waiting-for-resources" if pending and not self.running else None}
        if transition != self.previous:
            self.event("state_changed", **transition)
            self.previous = transition
        write(self.queue / "status.json", {"utc": utc(), "daemon_pid": os.getpid(), **transition, "gpus": states,
            "excluded_indices": [6], "excluded_uuid": EXCLUDED_UUID, "budgets": {"slots": self.slots, "cpu_threads": self.cpu, "max_ram_gib": self.ram}})

    def launch(self, job, ready):
        stack = ExitStack()
        try:
            descriptors = stack.enter_context(reservation(self.lab, job["gpus"]))
            current = self.sensor(self.lab)  # Fresh ownership check while admission is excluded.
            if current["active_lab_jobs"] or any(any(p["type"] != "G" for p in current["gpus"][i]["owners"]) or current["gpus"][i]["utilization"] > 5 for i in job["gpus"]):
                raise ValueError("Fresh owner/activity check no longer admits the job")
            validate(job)
            available = int(next(line.split()[1] for line in Path("/proc/meminfo").read_text().splitlines() if line.startswith("MemAvailable:"))) * 1024
            if available < (job["max_ram_gib"] + 1) * 2**30:
                raise ValueError("Insufficient available host RAM")
            used_cores = {core for active in self.running.values() for core in active["cores"]}
            cores = sorted(os.sched_getaffinity(0) - used_cores)[:job["cpu_threads"]]
            if len(cores) != job["cpu_threads"]:
                raise ValueError("Insufficient available CPU affinity slots")
            directory = self.queue / "jobs" / job["label"]
            command = [arg.replace("{output}", str(directory / "worker")) for arg in job["command"]]
            env = {**os.environ, "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": ",".join(UUIDS[i] for i in job["gpus"]), "PYTHONDONTWRITEBYTECODE": "1"}
            for key in ("NCCL_P2P_DISABLE", "CUBLAS_WORKSPACE_CONFIG", "PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_ALLOC_CONF"):
                env.pop(key, None)
            env.update(NCCL_P2P_LEVEL="SYS", NCCL_DEBUG="INFO", NCCL_DEBUG_SUBSYS="INIT,GRAPH,P2P,SHM")
            env.update(job.get("environment", {}))
            env.update({key: str(job.get("worker_threads", job["cpu_threads"])) for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")})
            for key, relative in (("TMPDIR", "tmp"), ("TORCHINDUCTOR_CACHE_DIR", "cache/torchinductor"),
                                  ("TRITON_CACHE_DIR", "cache/triton"), ("CUDA_CACHE_PATH", "cache/cuda")):
                cache = directory / relative
                cache.mkdir(parents=True, exist_ok=True)
                env.setdefault(key, str(cache))
            log = (directory / "log.txt").open("x")
            stack.callback(log.close)
            process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
                start_new_session=True, pass_fds=descriptors, preexec_fn=lambda: os.sched_setaffinity(0, cores))
            self.running[job["label"]] = {"job": job, "process": process, "log": log, "leases": stack,
                "began": time.monotonic(), "command": command, "cores": cores,
                "baseline_memory": {i: current["gpus"][i]["memory_mib"] for i in job["gpus"]}}
            write(directory / "launch.json", {"started_utc": utc(), "pid": process.pid, "command": command,
                "cores": cores, "gpus": job["gpus"], "uuids": [UUIDS[i] for i in job["gpus"]],
                "job_sha256": sha(directory / "job.json"),
                "boot_id": Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
                "loaded_driver": Path("/proc/driver/nvidia/version").read_text() if Path("/proc/driver/nvidia/version").exists() else None,
                "environment": {key: value for key, value in env.items() if key in ("TMPDIR", "TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR") or key.startswith(("CUDA_", "NCCL_", "CUBLAS_", "PYTORCH_", "OMP_", "MKL_", "OPENBLAS_"))},
                "source_sha256": job["source_sha256"], "decision": job["decision"]}, exclusive=True)
            ready.unlink()
            self.event("job_started", label=job["label"], pid=process.pid, gpus=job["gpus"])
        except Exception:
            if job["label"] not in self.running:
                stack.close()
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queue", type=Path, default=DEFAULT_QUEUE)
    sub = parser.add_subparsers(dest="action", required=True)
    entry = sub.add_parser("enqueue")
    entry.add_argument("manifest", type=Path, nargs="?")
    entry.add_argument("--smoke")
    for action in ("status", "pause", "resume"):
        sub.add_parser(action)
    watch = sub.add_parser("watch")
    watch.add_argument("--timeout", type=float, default=30)
    run = sub.add_parser("run")
    run.add_argument("--once", action="store_true")
    for name, default in (("poll", 2), ("debounce", 10), ("underutilized", 45), ("slots", 2), ("cpu", 8), ("ram", 32)):
        run.add_argument(f"--{name}", type=int, default=default)
    smoke = sub.add_parser("_smoke", help=argparse.SUPPRESS)
    smoke.add_argument("--seconds", type=float, default=.05)
    args = parser.parse_args()
    queue = args.queue
    if args.action == "_smoke":
        time.sleep(min(max(args.seconds, 0), 5))
        print(json.dumps({"cpu_smoke": "passed", "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES")}))
    elif args.action == "enqueue":
        job = json.loads(args.manifest.read_text()) if args.manifest else {"label": args.smoke, "kind": "cpu", "gpus": [],
            "command": [sys.executable, str(Path(__file__).resolve()), "_smoke"], "cpu_threads": 1,
            "max_ram_gib": .25, "timeout_seconds": 10, "decision": "Verify owned CPU-only queue dispatch without loading GPUs",
            "source_sha256": {str(Path(__file__).resolve()): sha(__file__)}}
        print(enqueue(queue, job))
    elif args.action == "status":
        print((queue / "status.json").read_text() if (queue / "status.json").exists() else '{"state":"not-running"}')
    elif args.action in ("pause", "resume"):
        queue.mkdir(parents=True, exist_ok=True)
        (queue / "PAUSED").touch() if args.action == "pause" else (queue / "PAUSED").unlink(missing_ok=True)
    elif args.action == "watch":
        deadline = time.monotonic() + min(max(args.timeout, 0), 60)
        path = queue / "events.jsonl"
        cursor = path.stat().st_size if path.exists() else 0
        while time.monotonic() < deadline:
            if path.exists():
                with path.open() as file:
                    file.seek(cursor)
                    events = file.read()
                if events:
                    print(events, end="")
                    return
            time.sleep(.2)
    else:
        if min(args.poll, args.slots, args.cpu, args.ram) <= 0 or min(args.debounce, args.underutilized) < 0:
            parser.error("Polling and budgets must be positive; debounce thresholds nonnegative")
        queue.mkdir(parents=True, exist_ok=True)
        with (queue / "daemon.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            dispatcher = Dispatcher(queue, debounce=args.debounce, underutilized=args.underutilized, slots=args.slots, cpu=args.cpu, ram=args.ram)
            stopping = False
            def stop(*_):
                nonlocal stopping
                stopping = True
            signal.signal(signal.SIGTERM, stop)
            signal.signal(signal.SIGINT, stop)
            try:
                dispatcher.tick()
                while not stopping and (not args.once or dispatcher.running):
                    time.sleep(args.poll)
                    dispatcher.tick(dispatch=not args.once)
            finally:
                for label in list(dispatcher.running):
                    dispatcher.finish(label, "daemon_stopped")


if __name__ == "__main__":
    main()
