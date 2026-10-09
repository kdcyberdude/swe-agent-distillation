"""One full single-GPU SFT update as an app-range counter diagnostic."""
import argparse
import ast
import csv
import ctypes
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
WORKER = Path(__file__).with_name("sft.py")
METRICS = ("dram__bytes_read.sum", "dram__bytes_write.sum", "dram__bytes.sum", "gpu__time_duration.sum")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, data):
    with path.open("x") as stream:
        stream.write(json.dumps(data, indent=2) + "\n")


def capture(args):
    import torch
    if int(os.environ.get("WORLD_SIZE", 1)) != 1 or torch.cuda.device_count() != 1:
        raise ValueError("This proof exposes one leased GPU and excludes DDP/NCCL")
    properties = torch.cuda.get_device_properties(0)
    torch.cuda.set_per_process_memory_fraction(10 * 1024**3 / properties.total_memory)
    torch.set_num_threads(4)
    worker_output = args.output / "worker"
    worker_output.mkdir(exist_ok=False)
    arguments = ["--model", "e2b", "--inputs", str(args.inputs.resolve()), "--output", str(worker_output),
                 "--attention", "eager", "--activation-storage", "gpu", "--repeats", "2", "--trajectory"]
    report = {"scope": "Single-GPU full fixed short-context SFT update 2; all six examples sequential, native eager attention",
              "status": "preflight", "capture": args.capture, "profiled_repetition": 2,
              "source_sha256": sha(Path(__file__)), "worker_source_sha256": sha(WORKER),
              "inputs_sha256": sha(args.inputs), "worker_arguments": arguments,
              "torch": torch.__version__, "driver": Path("/proc/driver/nvidia/version").read_text(),
              "cuda_visible_devices": os.environ["CUDA_VISIBLE_DEVICES"],
              "gpu": {"name": properties.name, "uuid": str(properties.uuid)},
              "torch_allocator_limit_bytes": 10 * 1024**3,
              "limits": "Includes forward, backward/recomputation, gradient validation/clipping and AdamW; excludes model setup, warmup, first update, reset/zeroing and final export. Profiler wall time is diagnostic. No six-GPU or DDP bandwidth claim."}
    if args.capture:
        launch = json.loads((args.output / "launch.json").read_text())
        entrypoint = Path(launch["command"][0])
        tool = {"entrypoint": str(entrypoint), "entrypoint_sha256": sha(entrypoint),
                "version": subprocess.check_output([str(entrypoint), "--version"], text=True)}
        if "Version 2026.3.1.0" not in tool["version"] or "--replay-mode" not in launch["command"] or launch["command"][launch["command"].index("--replay-mode") + 1] != "app-range":
            raise ValueError("Use explicit NCU 2026.3.1 application-range replay")
        for name in ("profiler-device", "profiler-context", "trace-device"):
            path = Path("/proc/driver/nvidia/capabilities") / name
            fields = dict(line.split(": ", 1) for line in path.read_text().splitlines())
            node = "/dev/nvidia-caps/nvidia-cap" + fields["DeviceFileMinor"]
            tool[name] = {"proc": fields, "node": node, "readable": os.access(node, os.R_OK),
                          "acl": subprocess.check_output(["getfacl", "-p", node], text=True)}
        write(args.output / "profiler-provenance.json", tool)
    tree = ast.parse(WORKER.read_text())
    main = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "main")
    anchors = {}
    for node in ast.walk(main):
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name) and node.targets[0].id in ("start", "stop") and ast.unparse(node.value) == "energy.snapshot()":
            anchors[node.targets[0].id] = node.lineno
    if set(anchors) != {"start", "stop"}:
        raise ValueError("Existing worker update-boundary anchors changed")
    report["boundary_lines"] = anchors
    spec = importlib.util.spec_from_file_location("counter_sft_worker", WORKER)
    worker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(worker)
    original = worker.BoardEnergy.snapshot
    cuda = ctypes.CDLL("libcuda.so.1") if args.capture else None
    active, completed, began = False, False, None

    def profiler(name):
        code = getattr(cuda, name)()
        if code:
            raise RuntimeError(f"{name} failed with CUDA status {code}")

    def snapshot(self):
        nonlocal active, completed, began
        frame = sys._getframe(1)
        selected = frame.f_code is worker.main.__code__ and frame.f_locals.get("repetition") == 2
        if selected and frame.f_lineno == anchors["start"]:
            if active or completed or len(frame.f_locals["rows"]) != 2:
                raise RuntimeError("Expected exactly one update after warmup and the first update")
            value = original(self)
            if args.capture:
                profiler("cuProfilerStart")
            began, active = time.perf_counter(), True
            report["started_utc"] = datetime.now(timezone.utc).isoformat()
            return value
        if selected and frame.f_lineno == anchors["stop"]:
            if not active:
                raise RuntimeError("Counter range did not start")
            report["roi_wall_seconds"] = time.perf_counter() - began
            if args.capture:
                profiler("cuProfilerStop")
            active, completed = False, True
            report["ended_utc"] = datetime.now(timezone.utc).isoformat()
        return original(self)

    worker.BoardEnergy.snapshot = snapshot
    sys.argv = [str(WORKER), *arguments]
    try:
        worker.main()
        if not completed:
            raise RuntimeError("Full-update range was not completed")
        result_path = worker_output / "result.json"
        result = json.loads(result_path.read_text())
        if args.capture:
            result.update(diagnostic_timing=True, profiled_repetition=2,
                          counter_capture="../full-update-probe.json")
            result_path.write_text(json.dumps(result, indent=2) + "\n")
        report.update(status="completed", worker_result_sha256=sha(result_path))
    except Exception as error:
        report.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        worker.BoardEnergy.snapshot = original
        if active and args.capture:
            profiler("cuProfilerStop")
        write(args.output / "full-update-probe.json", report)
    print(json.dumps(report), flush=True)


def summarize(args):
    import torch
    torch.set_num_threads(4)
    directory = args.summarize.resolve()
    launch = json.loads((directory / "launch.json").read_text())
    raw = directory / "raw-metrics.csv"
    with raw.open("x") as stream:
        subprocess.run([launch["command"][0], "--import", str(directory / "counter.ncu-repz"),
                        "--csv", "--page", "raw", "--print-units", "base"], stdout=stream, stderr=subprocess.STDOUT, check=True)
    rows = list(csv.DictReader(raw.read_text().splitlines()))
    if len(rows) != 2 or any(rows[0][name] != "byte" for name in METRICS[:3]) or rows[0][METRICS[3]] != "ns" or float(rows[1]["profiler__replayer_passes"]) != 1:
        raise ValueError("Require one complete range, correct units and one pass; narrow metrics if necessary")
    values = {name: float(rows[1][name]) for name in METRICS}
    if any(not math.isfinite(v) or v <= 0 for v in values.values()) or values[METRICS[0]] + values[METRICS[1]] != values[METRICS[2]]:
        raise ValueError("Invalid full-range byte/time accounting")
    probe = json.loads((directory / "full-update-probe.json").read_text())
    if probe["status"] != "completed" or not probe["capture"]:
        raise ValueError("Full-update capture did not complete")
    report = {"scope": probe["scope"], "metrics": values, "replay_passes_per_range": 1,
              "diagnostic_range_seconds": values[METRICS[3]] / 1e9,
              "diagnostic_range_dram_gb_s": values[METRICS[2]] / values[METRICS[3]],
              "six_gpu_training_dram_gb_s": None,
              "limits": "Actual full single-GPU range bytes. Profiled timing is diagnostic; paired unprofiled rate combines separate executions and cannot establish six-GPU/DDP bandwidth.",
              "evidence_sha256": {str(directory / name): sha(directory / name) for name in
                   ("counter.ncu-repz", "raw-metrics.csv", "launch.json", "receipt.json", "full-update-probe.json", "profiler-provenance.json", "worker/result.json", "worker/rank0.gradients.safetensors", "worker/rank0.training-state.safetensors", "code/full_update_counter_probe.py", "code/sft.py")}}
    if args.reference:
        from compare import compare
        comparison = compare(args.reference / "worker", directory / "worker")
        if not comparison["exact_loss_and_gradients"] or comparison["eligible_unprofiled_timing"]:
            raise ValueError("Profiled update must be exact against the unprofiled continuous-state control")
        reference = json.loads((args.reference / "full-update-probe.json").read_text())
        if reference["capture"] or reference["status"] != "completed" or any(reference[key] != probe[key] for key in
                ("source_sha256", "worker_source_sha256", "inputs_sha256", "torch", "driver", "cuda_visible_devices", "gpu")):
            raise ValueError("Unprofiled control provenance differs")
        report["comparison"] = comparison
        report["paired_unprofiled_roi_seconds"] = reference["roi_wall_seconds"]
        report["paired_unprofiled_effective_dram_gb_s"] = values[METRICS[2]] / reference["roi_wall_seconds"] / 1e9
        for name in ("full-update-probe.json", "receipt.json", "worker/result.json", "worker/rank0.training-state.safetensors", "worker/rank0.gradients.safetensors"):
            report["evidence_sha256"][str(args.reference / name)] = sha(args.reference / name)
    write(directory / "full-update-counters.json", report)
    print(json.dumps({key: value for key, value in report.items() if key not in ("evidence_sha256", "comparison")}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--capture", action="store_true")
    parser.add_argument("--summarize", type=Path)
    parser.add_argument("--reference", type=Path)
    args = parser.parse_args()
    if args.summarize:
        summarize(args)
    elif args.inputs and args.output:
        capture(args)
    else:
        parser.error("Supply --inputs/--output or --summarize")


if __name__ == "__main__":
    main()
