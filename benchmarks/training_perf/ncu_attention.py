"""Counter-only capture of one real local-attention forward/backward component."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import time
from types import SimpleNamespace

import torch
from safetensors.torch import load_file, save_file
from transformers.models.gemma4.modeling_gemma4 import eager_attention_forward
from window_attention import attention_window_vjp_4090, attention_window_dp_4090, attention_window_av_4090, attention_window_dq_4090


METRICS = ("dram__bytes_read.sum", "dram__bytes_write.sum", "dram__bytes.sum", "gpu__time_duration.sum")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def summarize(directory):
    launch = json.loads((directory / "launch.json").read_text())
    ncu = launch["command"][0]
    report = directory / "counter.ncu-repz"
    raw = directory / "raw-metrics.csv"
    with raw.open("x") as stream:
        subprocess.run([ncu, "--import", str(report), "--csv", "--page", "raw", "--print-units", "base"],
                       stdout=stream, stderr=subprocess.STDOUT, check=True)
    rows = list(csv.DictReader(raw.read_text().splitlines()))
    units, kernels = rows[0], rows[1:]
    if not kernels or any(units[name] != "byte" for name in METRICS[:3]) or units[METRICS[3]] != "ns":
        raise RuntimeError("Missing kernels or unexpected metric units; do not aggregate")
    if any(float(row["profiler__replayer_passes"]) != 1 for row in kernels):
        raise RuntimeError("Counter combination required multiple passes; retain raw report and narrow metrics")
    values = [{"kernel": row["Kernel Name"], "stream": row["Stream"],
               **{name: float(row[name]) for name in METRICS}} for row in kernels]
    if any(not math.isfinite(row[name]) or row[name] < 0 for row in values for name in METRICS):
        raise RuntimeError("Invalid raw metric values; do not aggregate")
    totals = {name: sum(row[name] for row in values) for name in METRICS}
    source = json.loads((directory / "ncu-attention.json").read_text())
    if source["status"] != "captured" or not source["all_component_bytes_exact"]:
        raise RuntimeError("Component capture did not pass exact numerical checks")
    duration = totals[METRICS[3]] / 1e9
    result = {"scope": "Actual captured single local-attention component, serialized one-pass kernel counters; not full training average",
              "implementation": source["implementation"], "tokens": source["tokens"], "gpu": source["gpu"],
              "case_sha256": source["case_sha256"], "kernel_count": len(values), "replay_passes_per_kernel": 1,
              "summed_metrics": totals, "kernel_active_seconds": duration,
              "diagnostic_roi_wall_seconds": source["diagnostic_roi_wall_seconds"],
              "component_dram_gbps_per_kernel_active_second": totals["dram__bytes.sum"] / duration / 1e9,
              "limits": "Kernel time sum excludes CPU/launch gaps; ROI wall time includes profiler overhead. Neither measures unprofiled SFT bandwidth, throughput or its hardware ceiling. Logical tensor bytes differ from DRAM traffic.",
              "all_component_bytes_exact": True, "kernels": values,
              "evidence_sha256": {str(path): digest(path) for path in
                                  (report, raw, directory / "launch.json", directory / "receipt.json",
                                   directory / "ncu-attention.json", directory / "profiler-provenance.json",
                                   directory / "native.safetensors", directory / "candidate.safetensors")}}
    with (directory / "ncu-attention-counters.json").open("x") as stream:
        stream.write(json.dumps(result, indent=2) + "\n")
    print(json.dumps({key: value for key, value in result.items() if key not in ("kernels", "evidence_sha256")}), flush=True)


def capture(args):
    path = args.cases / "local.safetensors"
    meta = json.loads(path.with_suffix(".json").read_text())
    report = {"scope": "Real captured local attention with original Q/K/V strides and upstream VJP; counter diagnostic only",
              "implementation": args.implementation, "case_sha256": digest(path),
              "metadata_sha256": digest(path.with_suffix(".json")), "metadata": meta,
              "source_sha256": digest(Path(__file__)), "torch": torch.__version__,
              "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
              "driver": Path("/proc/driver/nvidia/version").read_text(), "status": "preflight"}
    report["latest_qualified_implementation"] = "window_av_4090"
    output = args.output / "ncu-attention.json"
    with output.open("x") as stream:
        stream.write(json.dumps(report, indent=2) + "\n")
    try:
        if torch.cuda.device_count() != 1 or torch.cuda.get_device_capability() != (8, 9):
            raise RuntimeError("Expose exactly the allocated SM89 GPU")
        torch.set_num_threads(4)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
        properties = torch.cuda.get_device_properties(0)
        torch.cuda.set_per_process_memory_fraction(10 * 1024**3 / properties.total_memory)
        report["gpu"] = {"name": properties.name, "uuid": str(properties.uuid)}
        cpu = load_file(str(path))
        tokens = cpu["query"].shape[-2]
        report["tokens"] = tokens
        if tokens != args.expected_tokens:
            raise RuntimeError("Captured sequence does not match the requested comparison length")
        values = {}
        for name in ("query", "key", "value"):
            values[name] = torch.empty_strided(cpu[name].shape, meta["strides"][name],
                                              device="cuda", dtype=cpu[name].dtype)
            values[name].copy_(cpu[name]).requires_grad_(True)
        mask, upstream = [cpu[name].to("cuda") for name in ("mask", "upstream_gradient")]
        module = SimpleNamespace(num_key_value_groups=meta["groups"], training=True,
                                 is_sliding=True, sliding_window=meta["sliding_window"])
        functions = {"native": eager_attention_forward,
                     "window_vjp_4090": attention_window_vjp_4090,
                     "window_dp_4090": attention_window_dp_4090,
                     "window_av_4090": attention_window_av_4090,
                     "window_dq_4090": attention_window_dq_4090}

        def iteration(name, save=False):
            for tensor in values.values():
                tensor.grad = None
            result = functions[name](module, **values, attention_mask=mask, scaling=meta["scaling"],
                                     dropout=meta["dropout"], softcap=meta["softcap"])[0]
            result.backward(upstream)
            torch.cuda.synchronize()
            if save:
                return {"output": result.detach().cpu().contiguous(),
                        **{key: tensor.grad.detach().cpu().contiguous() for key, tensor in values.items()}}

        reference = iteration("native", True)
        candidate = iteration(args.implementation, True)
        latest = candidate if args.implementation == "window_av_4090" else iteration("window_av_4090", True)
        checks = {label: {name: torch.equal(tensor.view(torch.uint8), reference[name].view(torch.uint8))
                          for name, tensor in tensors.items()} for label, tensors in
                  (("candidate_against_native", candidate), ("latest_qualified_against_native", latest))}
        checks["captured_forward_against_native"] = {"output": torch.equal(cpu["output"].view(torch.uint8),
                                                                          reference["output"].view(torch.uint8))}
        report["numerics"] = checks
        report["all_component_bytes_exact"] = all(all(values.values()) for values in checks.values())
        save_file(reference, str(args.output / "native.safetensors"))
        save_file(candidate, str(args.output / "candidate.safetensors"))
        if not report["all_component_bytes_exact"]:
            raise RuntimeError("Component differs in raw output/gradient bytes; do not profile or promote")
        for _ in range(2):
            iteration(args.implementation)
        torch.cuda.reset_peak_memory_stats()
        began = time.perf_counter()
        torch.cuda.profiler.start()
        try:
            iteration(args.implementation)
        finally:
            torch.cuda.profiler.stop()
        report.update(status="captured", diagnostic_roi_wall_seconds=time.perf_counter() - began,
                      peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                      peak_reserved_bytes=torch.cuda.max_memory_reserved())
    except Exception as error:
        report.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--expected-tokens", type=int, default=7593)
    parser.add_argument("--implementation", choices=["window_vjp_4090", "window_dp_4090", "window_av_4090", "window_dq_4090"])
    parser.add_argument("--summarize", type=Path)
    args = parser.parse_args()
    if args.summarize:
        summarize(args.summarize)
    elif args.cases and args.output and args.implementation:
        capture(args)
    else:
        parser.error("Provide --cases, --output and --implementation, or --summarize")


if __name__ == "__main__":
    main()
