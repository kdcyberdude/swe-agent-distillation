"""Exclusive600s SFT observation: useful-work bounds, PM bytes and board energy."""
from contextlib import nullcontext
from datetime import datetime, timedelta, timezone
import argparse
import ctypes
import inspect
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import uuid

HERE = Path(__file__).resolve().parent / "sft_mfu_20261013"
sys.path.insert(0, str(HERE))
from train_v3 import ROOT, RESEARCH, PERF, TOKENS, load, write, sha
from energy_windows import Sampler, readout as energy_readout

BUILD = Path("/alex/gemma_swe_artifacts/small_sft20_20261013/pm-collector-build-v4")
OUTPUT_LIMIT = 4 * 2**30


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text())


class Bridge:
    """Use the existing observer after an actual shared post-warmup host clock."""
    def __init__(self, query, output, rank, uuids, *, fine_observer=False):
        self.query, self.output, self.rank, self.uuids = query, output, rank, uuids
        self.inner = self.torch = self.policy = self.phase = None
        self.update, self.closed = 0, False
        self.ingress_record = None
        self.fine_observer = fine_observer

    def attach(self, torch):
        self.torch = torch

    def small_guard(self, args, rank, world, uuids):
        require(rank == self.rank and world == 6 and uuids == self.uuids and args.model == "e2b"
                and args.attention == "sdpa" and args.softmax == "torch" and args.trajectory
                and args.activation_storage == "gpu" and args.checkpoint_cache == "none"
                and args.minimum_training_seconds == 600., "Original small SFT objective and all-six observer")

    def install_small(self, torch, policy, phase):
        self.policy, self.phase = policy, phase

    def set_update(self, update):
        self.update = update
        if self.inner:
            self.inner.set_update(update)

    def ingress(self, dist, start):
        require(self.inner is None and self.update == 1 and self.policy is not None, "One post-warmup ingress")
        token = read(self.output / "pm_sync/config.json")["token"]
        store = dist.PrefixStore("sft_mfu_20261013/" + token + "/", dist.distributed_c10d._get_default_store())
        began = time.monotonic_ns()
        if self.rank == 0:
            store.set("clock", json.dumps(dict(start_ns=time.monotonic_ns(), utc_ns=time.time_ns(), token=token)))
        store.wait(["clock"], timedelta(seconds=10))
        clock = json.loads(store.get("clock"))
        require(clock["token"] == token and type(clock["start_ns"]) is int, "Actual common clock identity")
        store.set(str(self.rank), str(clock["start_ns"]))
        store.wait([str(rank) for rank in range(6)], timedelta(seconds=10))
        require(all(int(store.get(str(rank))) == clock["start_ns"] for rank in range(6)), "All ranks acknowledged common clock")
        observer = (load(HERE.parent / "small_sft20_fine_observer_v2.py", "sft_mfu_fine_observer").Observer
                    if self.fine_observer else self.query.Observer)
        self.inner = observer(self.torch, rank=self.rank, gpu_UUIDs=self.uuids,
                                        common_start_ns=clock["start_ns"], enabled=True, event_cap=512, record_cap=4096)
        self.inner.install_small(self.torch, self.policy, self.phase)
        self.inner.set_update(1)
        self.ingress_record = dict(**clock, before_ns=began, after_ns=time.monotonic_ns(),
                                   local_energy_start_seconds=start["monotonic_seconds"], waits_included=True)

    def small_forward(self, *args):
        return self.inner.small_forward(*args) if self.inner else nullcontext()

    def small_backward(self):
        return self.inner.small_backward() if self.inner else nullcontext()

    def synchronize(self, original):
        return self.inner.synchronize(original) if self.inner else original()

    def close(self, *, failed=False):
        if self.closed:
            return
        self.closed = True
        if self.inner:
            self.inner.close(failed=failed)
            receipt = self.inner.receipt()
        else:
            receipt = dict(capture_complete=False, records=[], run_failed=failed)
        receipt.update(ingress=self.ingress_record, native_measured_updates=self.update,
                       source_inverse_verified=True, additional_CUDA_fences=0)
        write(self.output / f"rank{self.rank}.observer.json", receipt)


def bind_main(original, output, rank, uuids, *, snapshot_update17=False, fine_observer=False, screen_updates=None):
    query = load(RESEARCH / "small_sft20_query_binding.py", "sft_mfu_query")
    bridge = Bridge(query, output, rank, uuids, fine_observer=fine_observer)
    # These are the existing small observer's seams plus one common-clock seam.
    # The helper verifies exact match counts and a complete source inverse.
    edits = [
        ("    import torch\n", "    import torch\n    _sft600.attach(torch)\n", 1),
        ("    torch.set_num_threads(4)\n", "    _sft600.small_guard(args, rank, world, uuids)\n    torch.set_num_threads(4)\n", 1),
        ("    for repetition in range(args.repeats + 1):\n", "    for repetition in range(args.repeats + 1):\n        _sft600.set_update(repetition)\n", 1),
        ('             if isinstance(m, torch.nn.Linear)] if args.model == "e2b" or varying else []\n',
         '             if isinstance(m, torch.nn.Linear)] if args.model == "e2b" or varying else []\n    _sft600.install_small(torch, policy, lambda: arithmetic.phase)\n', 1),
        ('with storage, torch.profiler.record_function("SFT/forward"):',
         'with storage, torch.profiler.record_function("SFT/forward"), _sft600.small_forward(len(ids), config, [layer.self_attn.head_dim for layer in text.layers]):', 1),
        ('with torch.profiler.record_function("SFT/backward"):',
         'with torch.profiler.record_function("SFT/backward"), _sft600.small_backward():', 1),
        ("        if repetition == 1:\n            measured_loop_start = start\n",
         "        if repetition == 1:\n            measured_loop_start = start\n            _sft600.ingress(dist, start)\n", 1),
    ]
    count = inspect.getsource(original).count("torch.cuda.synchronize()")
    require(count > 0, "Existing device fences required")
    edits.append(("torch.cuda.synchronize()", "_sft600.synchronize(torch.cuda.synchronize)", count))
    extra = {}
    if screen_updates is not None:
        require(screen_updates == 2 and fine_observer and not snapshot_update17, "Explicit two-update fine-observer diagnostic")
        edits.append(("    if not measured_loop_start or stop['monotonic_seconds'] - measured_loop_start['monotonic_seconds'] < 600:\n        raise RuntimeError('Baseline ended before600 productive seconds')\n",
                      "    if not measured_loop_start or len(rows) != 3:\n        raise RuntimeError('Diagnostic ended withouttwo measured updates')\n", 1))
    if snapshot_update17:
        snapshot = load(HERE / "checkpoint_snapshot.py", "sft_mfu_checkpoint_snapshot").snapshot
        edits.append(("            optimizer.step()\n", "            optimizer.step()\n            _snapshot_update(parameters, parameter_names, optimizer, args.output, rank, repetition)\n", 1))
        extra["_snapshot_update"] = snapshot
    instrumented = query.frozen.private(original, bridge, edits, globals_override=extra)
    return query.frozen._close_after(instrumented, bridge)


def analyze(output, uuids):
    native = read(output / "result.json")
    values = [read(output / f"rank{rank}.observer.json") for rank in range(6)]
    require(native["uuids"] == uuids and native["model"] == "e2b" and native["trajectory"]
            and not native["diagnostic_timing"], "Complete unprofiled native six-GPU trajectory")
    clocks = [(value["ingress"]["start_ns"], value["ingress"]["utc_ns"]) for value in values]
    require(len(set(clocks)) == 1, "One actual shared measurement clock")
    start, utc = clocks[0]
    reader = load(RESEARCH / "baseline32k-inference600-observer-v1.py", "sft_mfu_minutes")
    minute = reader.MinuteFlops(t0=start / 1e9, t0_UTC=datetime.fromtimestamp(utc / 1e9, timezone.utc).isoformat(),
                                geometries={}, active_gpus=list(range(6)))
    for rank, value in enumerate(values):
        report = next(row for row in native["per_rank"] if row["rank"] == rank)
        rows = report["rows"]
        updates = len(rows) - 1
        require(value["rank"] == rank and value["gpu_UUIDs"] == uuids and value["capture_complete"]
                and value["actual_event_completion_bounds"] and value["query_thread_stopped"]
                and value["native_measured_updates"] == updates and updates >= 2
                and [row["optimizer_step"] for row in rows[1:]] == list(range(1, updates + 1)),
                "Complete observed native Adam trajectory on each rank")
        events = value["records"]
        records_per_update = 38 if value.get("fine_observer") else 2
        require(len(events) == records_per_update * updates and all(row["completed"] and row["time_bounds_verified"]
                and row["stream_join_verified"] for row in events)
                and sum(row["useful_flops"] for row in events) == updates * report["arithmetic"]["useful_model_training_flops_estimate"],
                "Initial forward and VJP work exactly conserve native useful arithmetic; replay excluded")
        for update in range(1, updates + 1):
            current = [row for row in events if row["update"] == update]
            require(len(current) == records_per_update
                    and sum(row["useful_flops"] for row in current) == report["arithmetic"]["useful_model_training_flops_estimate"],
                    "Every individual update conserves the retained useful-work estimate")
        if value.get("fine_observer"):
            require(value.get("fine_observer_version") == 3 and value.get("grouped_scope_size") == 3,
                    "Version3 groups of two with exact single-layer tails")
            require([row["update"] for row in value["per_update_useful_conservation"]] == list(range(1, updates + 1)),
                    "Fine observer validated every attention and MLP ledger")
        for row in events:
            minute.add_work(dict(row, host_begin=row["start_ns_min"] / 1e9, host_completed=row["end_ns_max"] / 1e9),
                            useful_flops=row["useful_flops"])
    bounds = minute.finish(observed_end=min(value["observed_end_ns"] for value in values) / 1e9,
                           capture_complete=True, threshold_pct=20)
    bounds["scope"] = "Actual initial Linear forward/input/weight VJPs plus original causal/window attention estimate; replay and padding excluded. All waits remain in common600 and minute denominators."
    sys.path.insert(0, str(RESEARCH))
    counter_reader = load(RESEARCH / "small_sft20_counter_windows.py", "sft_mfu_counter_reader")
    counters = [counter_reader.counter_windows(output / "pm" / f"gpu{rank}", rank, gpu, start) for rank, gpu in enumerate(uuids)]
    energy = energy_readout(output / "board-energy.jsonl", uuids, start)
    complete_bytes = all(row["full_window_counter_coverage"] for gpu in counters for row in gpu["windows"])
    complete = bounds["complete600_capture"] and complete_bytes and len(energy["windows"]) == 11
    return dict(common600=dict(start_ns=start, end_ns=start + 600_000_000_000, ingress_waits_included=True),
                useful_FLOPs=bounds, counters=counters, energy=energy, complete_measurement=complete,
                all_windows_over_20_pct=complete and all(row["MFU_lower_pct"] > 20 for row in
                    [bounds["whole"]["full_six_hardware"], *[window["full_six_hardware"] for window in bounds["windows"]]]),
                numerical_qualified=False, training_quality_qualified=False,
                scope="Conservative same-window measured performance; instrumentation overhead and training quality are separate.")


def screen_analyze(output, uuids):
    """Validate actual CUDA/collector composition; never call the600 reader."""
    native = read(output / "result.json")
    require(native["uuids"] == uuids and native["model"] == "e2b" and native["trajectory"]
            and not native["diagnostic_timing"], "Unprofiled original two-update native trajectory")
    values = [read(output / f"rank{rank}.observer.json") for rank in range(6)]
    clocks = [(value["ingress"]["start_ns"], value["ingress"]["utc_ns"]) for value in values]
    require(len(set(clocks)) == 1, "One actual common screen clock")
    start = clocks[0][0]
    end = min(value["observed_end_ns"] for value in values)
    require(start < end < start + 600_000_000_000, "Diagnostic remains shorter than600")
    ranks = []
    for rank, value in enumerate(values):
        report = next(row for row in native["per_rank"] if row["rank"] == rank)
        rows, events = report["rows"], value["records"]
        require(len(rows) == 3 and [row["optimizer_step"] for row in rows[1:]] == [1, 2]
                and all(row["input_tokens"] == TOKENS[rank] and math.isfinite(row["adapter_grad_norm"])
                        and math.isfinite(row["global_loss_contribution"]) and len(row["gradient_sha256"]) == 64
                        for row in rows), "Two original finite native gradient/Adam updates")
        require(value["rank"] == rank and value["gpu_UUIDs"] == uuids and value.get("fine_observer")
                and value.get("fine_observer_version") == 3 and value.get("grouped_scope_size") == 3
                and value["native_measured_updates"] == 2 and not value["run_failed"]
                and not value["capture_disabled"] and not value["capture_complete"]
                and value["actual_event_completion_bounds"] and value["query_thread_stopped"]
                and value["retained_event_count"] == 152 and len(events) == 76
                and all(row["completed"] and row["time_bounds_verified"] and row["stream_join_verified"]
                        and row["start_ns_min"] <= row["start_ns_max"]
                        and row["end_ns_min"] <= row["end_ns_max"]
                        and row["start_ns_min"] < row["end_ns_max"] for row in events),
                "Complete two-update actual query capture without600 qualification")
        require([row["update"] for row in value["per_update_useful_conservation"]] == [1, 2],
                "Both attention and MLP ledgers validated")
        for update in (1, 2):
            current = [row for row in events if row["update"] == update]
            require(len(current) == 38 and sum(row["useful_flops"] for row in current) ==
                    report["arithmetic"]["useful_model_training_flops_estimate"], "Each screen update conserves useful work")
        ranks.append(dict(rank=rank, records=len(events), CUDA_events=value["retained_event_count"],
                          query_count=value["query_count"], completed_useful_flops=sum(row["useful_flops"] for row in events),
                          measured_step_seconds=[row["instrumented_window_seconds"] for row in rows[1:]],
                          gradient_norms=[row["adapter_grad_norm"] for row in rows[1:]]))
    sys.path.insert(0, str(RESEARCH))
    import pm_pcie_calibration_readout_v1 as five
    import small_sft20_pm_strict as strict
    counters = []
    for rank, gpu in enumerate(uuids):
        directory = output / "pm" / f"gpu{rank}"
        path = directory / "capture.jsonl"
        require(path.stat().st_size <= 128 * 2**20, "Bounded retained counter metadata")
        with path.open() as stream:
            records = [json.loads(line) for line in stream if line.strip()]
        samples = five.validate_raw_five(records)
        strict.capture_integrity(five.projected_dram(records))
        strict.clock_alignment(records)
        target = next(row for row in records if row["type"] == "target")
        ready = next(row for row in records if row["type"] == "ready")
        require(target["physical_index"] == rank and target["uuid"] == gpu and target["period_ns"] == 10_000_000
                and ready["first_sample_discard"] and ready["monotonic_ns"] <= start
                and sha(directory / "counter-image-before-final.bin") == sha(directory / "counter-image.bin"),
                "Original ready-before-ingress and immutable stopped PM image")
        counters.append(dict(rank=rank, samples=len(samples), ready_before_ingress=True, integrity_passed=True))
    energy = energy_readout(output / "board-energy.jsonl", uuids, start, end_ns=end)
    return dict(diagnostic_screen=True, screen_updates=2, passed=True,
                fine_observer_version=3, grouped_scope_size=3, records_per_update=38,
                common_screen=dict(start_ns=start, end_ns=end), ranks=ranks, counters=counters, energy=energy,
                complete600=False, complete_measurement=False, all_windows_over_20_pct=False,
                numerical_qualified=False, training_quality_qualified=False, ten_minute_target_qualified=False,
                scope="Actual CUDA/query, cache, native gradient and collector composition screen; no600 or minute readout.")


def controller(output, candidate, *, attention_cache=False, snapshot_update17=False, fine_observer=False, screen_updates=None):
    import shutil
    sys.path[:0] = [str(RESEARCH), str(PERF)]
    import pm_sft_pcie_controller_v1 as base
    uuids = list(base.UUIDS)
    require(not attention_cache or candidate == "hybrid", "Selective attention cache requires hybrid candidate")
    require(screen_updates is None or screen_updates == 2 and fine_observer and not snapshot_update17,
            "Explicit fine-observer two-update diagnostic only")
    require(os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") == uuids, "Exact queue-owned GPUs0–5")
    descriptors = base.inherited_leases(base.LAB, uuids)
    cores = sorted(os.sched_getaffinity(0))
    require(len(cores) == 26, "24 trainer and two controller/collector CPU cores required")
    output.mkdir(parents=True, exist_ok=False)
    require(shutil.disk_usage(output).free >= OUTPUT_LIMIT, "Four GiB output reserve required")
    control = output / "pm_sync"
    control.mkdir()
    write(control / "config.json", dict(token=uuid.uuid4().hex))
    write(output / "cost.json", dict(decision=("Does the fine observer compose with actual native CUDA, SAC, finite gradients and PM/energy capture for two measured updates?"
          if screen_updates else "Does the numerically screened small SFT candidate exceed20% useful MFU for600s and every minute with byte/energy coverage?"),
          cheaper_evidence=("CPU schema, graph and conservation regressions cannot verify actual CUDA query/collector composition."
          if screen_updates else "Short timing and operation numerical screens must pass before admission; they cannot resolve sustained minute consistency."),
          controller_seconds=220 if screen_updates else 930, queue_seconds=260 if screen_updates else 980,
          screen_updates=screen_updates, CPU_threads=26, host_RAM_GiB=128,
          output_limit_bytes=OUTPUT_LIMIT, physical_GPUs=list(range(6)), GPU6_excluded=True))
    initial = base.sample(base.LAB)
    graphics = {rank: {owner["pid"] for owner in initial["gpus"][rank]["owners"] if owner["type"] == "G"} for rank in range(6)}
    for rank in range(6):
        base.owner_gate(initial, rank, graphics[rank], set())
    trainer_cores, collector_cores = cores[:24], cores[24:]
    os.sched_setaffinity(0, collector_cores)
    controller_pid = os.getpid()

    def child(affinity):
        os.sched_setaffinity(0, affinity)
        if ctypes.CDLL(None).prctl(1, signal.SIGKILL, 0, 0, 0) != 0 or os.getppid() != controller_pid:
            os._exit(1)

    def interrupted(signum, frame):
        raise InterruptedError("Sustained controller terminated: " + str(signum))

    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    signal.signal(signal.SIGALRM, interrupted)
    signal.alarm(220 if screen_updates else 930)
    began = time.monotonic()
    sampler = Sampler(output / "board-energy.jsonl", uuids)
    trainer, collectors, logs = None, {}, []
    receipt = dict(candidate=candidate, attention_cache=attention_cache, snapshot_update17=snapshot_update17,
                   fine_observer=fine_observer,
                   screen_updates=screen_updates,
                   started_utc=datetime.now(timezone.utc).isoformat(), passed=False)
    try:
        command = [str(ROOT / "benchmarks/.venv/bin/torchrun"), "--standalone", "--nproc-per-node=6", "--",
                   str(HERE.parent / "small_sft20_sustained_worker_v4.py"), "--output", str(output), "--candidate", candidate, "--seconds", "600", "--observed"]
        if attention_cache:
            command.append("--attention-cache")
        if snapshot_update17:
            command.append("--snapshot-update17")
        if fine_observer:
            command.append("--fine-observer")
        if screen_updates:
            command.extend(("--screen-updates", str(screen_updates)))
        log = (output / "torchrun.log").open("x")
        logs.append(log)
        trainer = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                                   pass_fds=tuple(descriptors.values()), preexec_fn=lambda: child(trainer_cores))
        write(output / "sustained-launch.json", dict(command=command, controller_pid=controller_pid, trainer_pid=trainer.pid,
              trainer_cores=trainer_cores, collector_cores=collector_cores, UUIDs=uuids))
        released, last_poll = False, 0.
        while trainer.poll() is None:
            require(time.monotonic() - began < (170 if screen_updates else 850), "Bounded trainer and collector startup")
            ranks = [read(path) for path in output.glob("rank*.runner.json")]
            pids = {row["pid"] for row in ranks} | {trainer.pid, controller_pid} | {process.pid for process in collectors.values()}
            require(sum(base.process_usage(pid)[0] for pid in pids) <= 128 * 2**30, "128GiB total process RSS bound")
            if len(list(control.glob("rank*.ready.json"))) == 6 and not collectors:
                for rank in range(6):
                    capture = output / "pm" / f"gpu{rank}"
                    capture.mkdir(parents=True)
                    fds = (descriptors[str(base.LAB / "lease.lock")], descriptors[str(base.LAB / "gpu-leases" / (uuids[rank] + ".lock"))])
                    command = [str(BUILD / "small_sft20_pm_collector"), "--collect", "gb202" if rank in (0, 1, 5) else "ad102",
                               str(rank), *map(str, fds), ",".join(map(str, sorted(graphics[rank] | pids))),
                               "170" if screen_updates else "720", str(capture)]
                    stdout, stderr = (capture / "capture.jsonl").open("x"), (capture / "capture.stderr").open("x")
                    logs.extend((stdout, stderr))
                    env = dict(os.environ, CUDA_VISIBLE_DEVICES=uuids[rank],
                               LD_LIBRARY_PATH=str(BUILD) + ":/home/kd/.local/opt/nvidia/nsight-compute/2026.3.1/host/target-linux-x64")
                    collectors[rank] = subprocess.Popen(command, stdout=stdout, stderr=stderr, env=env, pass_fds=fds,
                                                        start_new_session=True, preexec_fn=lambda: child(collector_cores))
            if collectors and not released:
                require(all(process.poll() is None for process in collectors.values()), "Collector failed before release")
                if all(any(row.get("type") == "ready" for row in base.read_rows(output / "pm" / f"gpu{rank}/capture.jsonl")) for rank in range(6)):
                    write(control / "release.json", dict(token=read(control / "config.json")["token"], status="ready"))
                    released = True
            require(all(process.poll() in (None, 0) for process in collectors.values()), "Counter collector failed")
            if time.monotonic() - last_poll >= 1:
                require(sum(path.stat().st_size for path in output.rglob("*") if path.is_file()) <= OUTPUT_LIMIT, "Four GiB output limit")
                snapshot = base.sample(base.LAB)
                for rank in range(6):
                    base.owner_gate(snapshot, rank, graphics[rank], pids)
                last_poll = time.monotonic()
            time.sleep(.2)
        require(trainer.returncode == 0 and released, "Sustained trainer did not complete")
        for process in collectors.values():
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGINT)
        for process in collectors.values():
            process.wait(timeout=45)
            require(process.returncode == 0, "Counter finalization failed")
        sampler.close()
        sampler = None
        report = screen_analyze(output, uuids) if screen_updates else analyze(output, uuids)
        write(output / "measurement.json", report)
        receipt.update(passed=True, complete_measurement=report["complete_measurement"],
                       all_windows_over_20_pct=report["all_windows_over_20_pct"])
    except BaseException as exception:
        receipt["error"] = type(exception).__name__ + ": " + str(exception)
        raise
    finally:
        for process in [*collectors.values(), trainer]:
            if process is not None and process.poll() is None:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait(timeout=10)
        if sampler:
            try:
                sampler.close()
            except Exception as exception:
                receipt["energy_cleanup_error"] = repr(exception)
        for log in logs:
            log.close()
        signal.alarm(0)
        receipt.update(seconds=time.monotonic() - began, trainer_exit_code=trainer.returncode if trainer else None,
                       collector_exit_codes={str(rank): process.returncode for rank, process in collectors.items()})
        write(output / "sustained-receipt.json", receipt)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--candidate", choices=("baseline", "native_window", "hybrid"), default="baseline")
    parser.add_argument("--attention-cache", action="store_true")
    parser.add_argument("--snapshot-update17", action="store_true")
    parser.add_argument("--fine-observer", action="store_true")
    parser.add_argument("--screen-updates", type=int, choices=(2,))
    parser.add_argument("--readout-only", action="store_true")
    args = parser.parse_args()
    if args.readout_only:
        sys.path.insert(0, str(PERF))
        from gpu_queue import UUIDS
        readout = screen_analyze if args.screen_updates else analyze
        print(json.dumps(readout(args.output.resolve(), list(UUIDS)), indent=2))
    else:
        controller(args.output.resolve(), args.candidate, attention_cache=args.attention_cache,
                   snapshot_update17=args.snapshot_update17, fine_observer=args.fine_observer,
                   screen_updates=args.screen_updates)
