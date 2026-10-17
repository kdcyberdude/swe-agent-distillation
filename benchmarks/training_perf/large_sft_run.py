"""Bounded, queued experiments on the retained natural-32K large SFT recipe.

The original model, data, loss, optimizer, sharding and checkpoint schedule are
reused. Only attention and the explicitly requested stopping rule can change.
Run through gpu_queue.py with a source-pinned plan; --rank is internal.
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time
from types import FunctionType
import uuid

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RESEARCH = HERE / "research"
ENTRY = Path(__file__).resolve()
sys.path.insert(0, str(RESEARCH))


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def validate_plan(plan):
    assert plan["attention"] in ("native", "fused", "batched", "hybrid", "fast", "fast512", "batched_fused", "hybrid_fused512", "hybrid_fused1024", "joined", "fp16", "joined_pack", "joined_pack1024", "fused_fp16_forward", "fused_fp16_forward256", "native_pack")
    assert plan["mode"] in ("pilot", "sustained")
    assert plan["operation"]["actual_tokens"] == [32140, 32101, 32212, 32142, 32078, 32157]
    assert plan["operation"]["global_target_tokens"] == 2027
    assert plan["operation"]["learning_rate"] == 1e-5
    assert plan["operation"]["gradient_clip"] == 1.0
    assert plan["minimum_seconds"] == (600 if plan["mode"] == "sustained" else 0)
    assert 1 <= plan["updates"] <= 12
    assert plan["cost"]["worker_seconds"] < plan["cost"]["controller_seconds"] <= 3600
    assert plan["mode"] != "sustained" or plan["cost"]["controller_seconds"] <= 1280, \
        "Counter collector supports at most1280 sampling seconds"
    return plan


def finished(plan, rank, repetition, stop, start):
    return (rank == 0 and repetition >= plan["updates"] and
            stop["monotonic_seconds"] - start["monotonic_seconds"] >= plan["minimum_seconds"])


def capture_local_gradients(namespace):
    """Pilot diagnostics before reduction, clipping and Adam; never change grads."""
    if not namespace["plan"].get("capture_local_gradients") or namespace["repetition"] == 0:
        return
    torch, selected = namespace["torch"], namespace["selected"]
    summaries = []
    with torch.no_grad():
        for parameter in selected:
            gradient = parameter.grad.detach().float()
            summaries.append(torch.stack((gradient.mean(), gradient.square().mean().sqrt(),
                gradient.abs().max(), gradient.ne(0).float().mean())))
        values = torch.stack(summaries).cpu().tolist()
    write(namespace["output"] / f"rank{namespace['rank']}.update{namespace['repetition']}.local_gradients.json",
        dict(rank=namespace["rank"], update=namespace["repetition"],
             stage="Before cross-rank reduction, clipping and Adam",
             parameters=[dict(name=name, mean=row[0], rms=row[1], maximum_absolute=row[2],
                              nonzero_fraction=row[3])
                         for name, row in zip(namespace["parameter_names"], values)]))


def process_rss(pid):
    try:
        status = Path(f"/proc/{pid}/status").read_text()
    except FileNotFoundError:
        return 0
    return next((int(line.split()[1]) * 1024 for line in status.splitlines()
                 if line.startswith("VmRSS:")), 0)


def check_rank_lease(output, plan):
    from gpu_queue import LAB, UUIDS
    outer = Path(plan["queue_directory"])
    job, launch = read(outer / "job.json"), read(outer / "launch.json")
    assert job["label"] == plan["job_label"]
    assert launch["gpus"] == job["gpus"] == list(range(6))
    assert launch["job_sha256"] == sha(outer / "job.json")
    assert launch["source_sha256"] == job["source_sha256"]
    assert plan["GPU_UUIDs"] == [UUIDS[i] for i in range(6)]
    assert all(job["source_sha256"].get(path) == digest for path, digest in plan["source_sha256"].items())
    # Torchrun closes descriptors in ranks; verify its live controller ancestor
    # owns the exact shared lab and exclusive GPU locks instead.
    proof = load(RESEARCH / "grpo-fullcycle-root-default-20261011-controller-lease-v1.py", "large_sft_lease_proof")
    inner = read(output / "launch.json")
    assert inner["plan_sha256"] == job["source_sha256"][plan["plan_path"]] == sha(plan["plan_path"])
    wanted = {str(LAB / "lease.lock"): "READ", **{
        str(LAB / "gpu-leases" / (gpu + ".lock")): "WRITE" for gpu in plan["GPU_UUIDs"]}}
    return proof.witness(launch, inner, inner["command"], wanted)


def make_rank_run(plan, bridge, provider):
    """Apply isolated source seams; never edit modules imported by live jobs."""
    retained = __import__("baseline32k-large-SFT600-observer-query600-worker-v1")
    native, observer = retained.native, retained.observer
    extra = [
        ("    witness = rank_leases(output, plan)\n",
         "    witness = _check_rank_lease(output, plan)\n", 1),
        ("        candidate = load(HERE / 'baseline32k-large-natural-attention-v1.py', 'attention32k_natural_long')\n",
         "        candidate = _attention_provider\n", 1),
        ("                if repetition == 1:\n                    loop_start = start\n",
         "                if repetition == 1:\n                    loop_start = start\n                    _sft600.ingress(dist, store, start)\n", 1),
        ("rank==0 and repetition>=2 and stop['monotonic_seconds']-loop_start['monotonic_seconds']>=600",
         "_finished(plan, rank, repetition, stop, loop_start)", 1),
        ("loop_start and loop_stop and loop_stop['monotonic_seconds']-loop_start['monotonic_seconds']>=600,'600 productive seconds'",
         "loop_start and loop_stop and repetition >= plan['updates'] and loop_stop['monotonic_seconds']-loop_start['monotonic_seconds'] >= plan['minimum_seconds'],'Declared measured duration and updates'", 1),
        ("        export_training_state(selected,parameter_names,optimizer,output,rank,gather_adapters=False)\n",
         "        export_training_state(selected,parameter_names,optimizer,output,rank,gather_adapters=False)\n        _evaluate_quality(locals())\n", 1),
        ("                began_sync = time.monotonic()\n",
         "                _capture_local_gradients(locals())\n                began_sync = time.monotonic()\n", 1),
    ]

    def private(function, receiver, edits, *, globals_override=None):
        if function is native.run:
            edits = edits + extra
            globals_override = dict(globals_override or {}, _finished=finished,
                _attention_provider=provider, _check_rank_lease=check_rank_lease,
                _evaluate_quality=load(HERE / "large_sft_quality.py", "large_sft_quality").evaluate,
                _capture_local_gradients=capture_local_gradients)
        return observer.private(function, receiver, edits, globals_override=globals_override)

    binder = FunctionType(observer.bind_large_run.__code__,
        dict(observer.bind_large_run.__globals__, private=private), "bind_large_run")
    binder.__kwdefaults__ = observer.bind_large_run.__kwdefaults__
    return binder(native.run, bridge, enabled=True)


def rank_main(plan, output):
    retained = __import__("baseline32k-large-SFT600-observer-query600-worker-v1")

    class Bridge(retained.Bridge):
        def close(self, *, failed=False):
            super().close(failed=failed)
            path = self.output / f"rank{self.rank}.SFT600-observer.json"
            value = read(path)
            value.update(stage=plan["mode"], attention=plan["attention"],
                         full600_stage_admitted=plan["mode"] == "sustained")
            write(path, value)

    rank = int(os.environ["LOCAL_RANK"])
    providers = {
        "native": RESEARCH / "baseline32k-large-natural-attention-v1.py",
        "fused": HERE / "large_sft_attention.py",
        "batched": HERE / "large_sft_batched_attention.py",
        "hybrid": HERE / "large_sft_hybrid_attention.py",
        "fast": HERE / "large_sft_fast_attention.py",
        "fast512": HERE / "large_sft_fast512_attention.py",
        "batched_fused": HERE / "large_sft_batched_fused_attention.py",
        "hybrid_fused512": HERE / "large_sft_hybrid_fused512_attention.py",
        "hybrid_fused1024": HERE / "large_sft_hybrid_fused1024_attention.py",
        "joined": HERE / "large_sft_joined_attention.py",
        "fp16": HERE / "large_sft_fp16_attention.py",
        "joined_pack": HERE / "large_sft_joined_pack_attention.py",
        "joined_pack1024": HERE / "large_sft_joined_pack1024_attention.py",
        "fused_fp16_forward": HERE / "large_sft_fused_fp16_forward_attention.py",
        "fused_fp16_forward256": HERE / "large_sft_fused_fp16_forward256_attention.py",
        "native_pack": HERE / "large_sft_native_pack_attention.py",
    }
    provider = load(providers[plan["attention"]], "large_sft_selected_attention")
    bridge = Bridge(plan, output, rank)
    make_rank_run(plan, bridge, provider)(plan, output)


class EnergyTrace:
    """Bracket cumulative NVML readings; exact window energy can then be bounded."""
    def __init__(self, output, uuids):
        import pynvml as nv
        nv.nvmlInit()
        self.nv, self.handles = nv, [nv.nvmlDeviceGetHandleByUUID(u) for u in uuids]
        self.path, self.uuids, self.stop = output / "energy.jsonl", uuids, threading.Event()
        self.ready = threading.Event()
        self.error = None
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()

    def run(self):
        try:
            with self.path.open("x") as stream:
                while not self.stop.is_set():
                    for gpu, handle in enumerate(self.handles):
                        before = time.monotonic_ns()
                        value = self.nv.nvmlDeviceGetTotalEnergyConsumption(handle)
                        after = time.monotonic_ns()
                        stream.write(json.dumps(dict(gpu=gpu, uuid=self.uuids[gpu],
                            before_ns=before, after_ns=after, millijoules=value)) + "\n")
                    stream.flush()
                    self.ready.set()
                    self.stop.wait(.1)
        except BaseException as error:
            self.error = f"{type(error).__name__}: {error}"

    def close(self):
        self.stop.set()
        self.thread.join(timeout=5)
        assert not self.thread.is_alive()


def controller(plan_path, output):
    plan = validate_plan(read(plan_path))
    assert plan["plan_path"] == str(plan_path)
    from gpu_queue import LAB, sample
    import pm_sft_pcie_controller_v1 as pm
    for path, digest in plan["source_sha256"].items():
        assert sha(path) == digest, f"Source changed: {path}"
    assert os.environ["CUDA_VISIBLE_DEVICES"].split(",") == plan["GPU_UUIDs"]
    leases = pm.inherited_leases(LAB, plan["GPU_UUIDs"])
    snapshot = sample(LAB)
    assert not snapshot["active_lab_jobs"]
    assert all(all(p["type"] == "G" for p in gpu["owners"]) for gpu in snapshot["gpus"].values())
    # Large retained counter/state artifacts go to a disk with sufficient space.
    destination = Path(plan["artifact_directory"])
    destination.mkdir(parents=True, exist_ok=False)
    output.symlink_to(destination, target_is_directory=True)
    output = output.resolve()
    control = output / "pm_sync"
    control.mkdir()
    write(output / "config.json", dict(token=uuid.uuid4().hex))
    write(control / "config.json", dict(token=uuid.uuid4().hex))
    cores = sorted(os.sched_getaffinity(0))
    assert len(cores) == 26
    trainer_cores, collector_cores = cores[:24], cores[24:]
    os.sched_setaffinity(0, collector_cores)
    parent = os.getpid()

    def child(affinity):
        os.sched_setaffinity(0, affinity)
        assert ctypes.CDLL(None).prctl(1, signal.SIGKILL, 0, 0, 0) == 0 and os.getppid() == parent

    command = [str(ROOT / "benchmarks/.venv/bin/torchrun"), "--standalone", "--nproc-per-node=6",
               str(ENTRY), "--rank", "--plan", str(plan_path), "--output", str(output)]
    env = dict(os.environ, CUBLAS_WORKSPACE_CONFIG=":4096:8")
    processes, streams, collector_results = [], [], {}
    began, peak_rss = time.monotonic(), 0
    trace = EnergyTrace(output, plan["GPU_UUIDs"])
    summary = dict(passed=False, plan_sha256=sha(plan_path), attention=plan["attention"], mode=plan["mode"])

    def interrupted(signum, frame):
        raise InterruptedError(f"Controller terminated: {signum}")

    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    try:
        assert trace.ready.wait(timeout=5) and not trace.error, "Initial six-board energy sample failed"
        log = (output / "torchrun.log").open("x")
        streams.append(log)
        job_start_ns = time.monotonic_ns()
        trainer = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT,
            pass_fds=tuple(leases.values()), start_new_session=True, preexec_fn=lambda: child(trainer_cores))
        processes.append(trainer)
        write(output / "launch.json", dict(command=command, plan_sha256=sha(plan_path),
            controller_pid=parent, pid=trainer.pid, job_start_ns=job_start_ns))
        released = False
        collectors = {}
        while trainer.poll() is None:
            assert time.monotonic() - began < plan["cost"]["controller_seconds"], "Controller time bound"
            boots = [read(p) for p in output.glob("rank*.boot.json")]
            rss = 0
            for boot in boots:
                rss += process_rss(boot["pid"])
            peak_rss = max(peak_rss, rss)
            assert rss <= plan["cost"]["host_max_ram_gib"] * 2**30, "Trainer RSS bound"
            if len(list(control.glob("rank*.ready.json"))) == 6 and not released:
                if plan["mode"] == "sustained" and not collectors:
                    build = RESEARCH / "baseline32k-pm20-collector-v1-build"
                    for gpu in range(6):
                        capture = output / "pm" / f"gpu{gpu}"
                        capture.mkdir(parents=True)
                        fds = (leases[str(LAB / "lease.lock")], leases[str(LAB / "gpu-leases" / (plan["GPU_UUIDs"][gpu] + ".lock"))])
                        owners = [p["pid"] for p in snapshot["gpus"][gpu]["owners"]] + [b["pid"] for b in boots] + [trainer.pid]
                        collect = [str(build / "baseline32k-pm20-collector-v1"), "--collect",
                            "gb202" if gpu in (0, 1, 5) else "ad102", str(gpu), *map(str, fds),
                            ",".join(map(str, owners)), str(plan["cost"]["controller_seconds"]), str(capture)]
                        stdout, stderr = (capture / "capture.jsonl").open("x"), (capture / "capture.stderr").open("x")
                        streams.extend([stdout, stderr])
                        collector_env = dict(env, CUDA_VISIBLE_DEVICES=plan["GPU_UUIDs"][gpu],
                            LD_LIBRARY_PATH=str(build) + ":/home/kd/.local/opt/nvidia/nsight-compute/2026.3.1/host/target-linux-x64")
                        collectors[gpu] = subprocess.Popen(collect, env=collector_env, stdout=stdout, stderr=stderr,
                            pass_fds=fds, start_new_session=True, preexec_fn=lambda: child(collector_cores))
                        processes.append(collectors[gpu])
                ready = plan["mode"] == "pilot" or all(
                    any(r["type"] == "ready" for r in pm.read_rows(output / "pm" / f"gpu{gpu}" / "capture.jsonl"))
                    for gpu in range(6))
                if ready:
                    write(control / "release.json", dict(token=read(control / "config.json")["token"], status="ready"))
                    released = True
            assert all(p.poll() is None for p in collectors.values()), "Counter collector exited early"
            time.sleep(.2)
        assert trainer.returncode == 0 and released, "Training failed; inspect retained rank errors"
        for gpu, process in collectors.items():
            os.killpg(process.pid, signal.SIGINT)
            collector_results[str(gpu)] = process.wait(timeout=60)
        assert all(code == 0 for code in collector_results.values()), "Counter finalization failed"
        results = [read(output / f"rank{rank}.result.json") for rank in range(6)]
        assert all(r["cleanup_complete"] and r["optimizer_steps"] >= plan["updates"] for r in results)
        summary.update(passed=True, updates=results[0]["optimizer_steps"], numerical_qualified=False,
                       training_quality_qualified=False)
    except BaseException as error:
        summary["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        for process in processes:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait(timeout=10)
        trace.close()
        for stream in streams:
            stream.close()
        summary.update(seconds=time.monotonic() - began, peak_trainer_rss_bytes=peak_rss,
                       collector_exit_codes=collector_results, exit_codes=[p.returncode for p in processes],
                       energy_capture_error=trace.error)
        if trace.error:
            summary.update(passed=False, error="Cumulative energy capture failed: " + trace.error)
        write(output / "summary.json", summary)
        if trace.error:
            raise RuntimeError(summary["error"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rank", action="store_true")
    args = parser.parse_args()
    if args.rank:
        rank_main(validate_plan(read(args.plan)), args.output)
    else:
        controller(args.plan.resolve(), args.output)


if __name__ == "__main__":
    main()
