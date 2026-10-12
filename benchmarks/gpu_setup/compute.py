"""Sustained compute and copy calibration on one UUID-selected GPU."""
from __future__ import annotations

import argparse
from datetime import timedelta
import gc
import json
import os
from pathlib import Path
import statistics
import time

import torch
import pynvml


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--concurrent", action="store_true")
    args = parser.parse_args()
    uuids = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
    rank = int(os.environ.get("LOCAL_RANK", "0"))
    if not all(uuid.startswith("GPU-") for uuid in uuids) or torch.cuda.device_count() != len(uuids):
        raise ValueError("Select GPUs explicitly by UUID")
    if args.concurrent:
        import torch.distributed as dist
        dist.init_process_group("gloo", timeout=timedelta(seconds=120))
    elif len(uuids) != 1:
        raise ValueError("Expose exactly one GPU for an isolated measurement")
    torch.cuda.set_device(rank)
    pynvml.nvmlInit()
    handle = pynvml.nvmlDeviceGetHandleByUUID(uuids[rank])
    torch.manual_seed(20261006)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    props = torch.cuda.get_device_properties(rank)
    rows = []

    def timed(name, call, work, unit):
        for _ in range(5):
            call()
        torch.cuda.synchronize()
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(10):
            call()
        end.record()
        end.synchronize()
        count = max(10, min(200, int(100 / max(0.01, start.elapsed_time(end) / 10))))
        device_times, host_times, clocks = [], [], []
        for _ in range(10):
            if args.concurrent:
                dist.barrier()
            begin = time.perf_counter()
            start.record()
            for _ in range(count):
                call()
            end.record()
            clocks.append(pynvml.nvmlDeviceGetClockInfo(handle, pynvml.NVML_CLOCK_SM))
            end.synchronize()
            host_times.append((time.perf_counter() - begin) / count)
            device_times.append(start.elapsed_time(end) / 1000 / count)
        row = {"phase": name, "work_per_call": work, "unit": unit,
               "calls_per_sample": count, "event_seconds": device_times,
               "host_seconds": host_times,
               "event_rate": work / statistics.median(device_times),
               "host_rate": work / statistics.median(host_times)}
        row["sampled_sm_clock_mhz"] = clocks
        if unit == "FLOP/s":
            row["clock_adjusted_dense_bf16_fp32_peak_flops"] = 512 * props.multi_processor_count * statistics.mean(clocks) * 1e6
            row["clock_adjusted_compute_utilization_pct"] = 100 * row["event_rate"] / row["clock_adjusted_dense_bf16_fp32_peak_flops"]
        if name == "vram_copy":
            row["nominal_memory_bandwidth_bytes_s"] = (1792 if "5090" in props.name else 1008) * 1e9
            row["logical_memory_bandwidth_utilization_pct"] = 100 * row["event_rate"] / row["nominal_memory_bandwidth_bytes_s"]
        rows.append(row)
        return row

    def release():
        gc.collect()
        torch.cuda.empty_cache()

    with torch.inference_mode():
        for m, k, n in ((8192, 8192, 8192), (1024, 21504, 5376), (1024, 5376, 21504)):
            a = torch.full((m, k), 0.01, device="cuda", dtype=torch.bfloat16)
            b = torch.full((k, n), 0.02, device="cuda", dtype=torch.bfloat16)
            out = torch.empty((m, n), device="cuda", dtype=torch.bfloat16)
            row = timed("bf16_gemm", lambda: torch.mm(a, b, out=out), 2 * m * n * k, "FLOP/s")
            row.update(shape_mkn=[m, k, n], rhs_layout="contiguous_K_N",
                       output_00=float(out[0, 0]), accumulation="FP32, reduced precision reduction disabled")
            expected = float(a[0, 0]) * float(b[0, 0]) * k
            if abs(float(out[0, 0]) - expected) > abs(expected) * 0.01:
                raise RuntimeError("GEMM numerical check failed")
            del a, b, out
            release()
        size = 512 * 1024 * 1024
        src = torch.full((size,), 17, device="cuda", dtype=torch.uint8)
        dst = torch.empty_like(src)
        timed("vram_copy", lambda: dst.copy_(src), 2 * size, "logical_read_plus_write_bytes/s")
        if not torch.equal(src, dst):
            raise RuntimeError("VRAM copy correctness failed")
        del src, dst
        release()
        host = torch.full((size,), 29, pin_memory=True, dtype=torch.uint8)
        device = torch.empty(size, device="cuda", dtype=torch.uint8)
        timed("pinned_h2d", lambda: device.copy_(host, non_blocking=True), size, "payload_bytes/s")
        timed("pinned_d2h", lambda: host.copy_(device, non_blocking=True), size, "payload_bytes/s")
        if not bool((host == 29).all()):
            raise RuntimeError("Host/device round-trip correctness failed")
    result = {"uuid": uuids[rank], "name": props.name,
              "sm_count": props.multi_processor_count, "compute_capability": [props.major, props.minor],
              "torch": torch.__version__, "cuda": torch.version.cuda, "rows": rows,
              "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
              "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
              "deterministic": True, "tf32": False, "training_mfu_measured": False,
              "scope": "synthetic calibration; no complete model loaded", "concurrent": args.concurrent}
    if args.concurrent:
        ranks = [None] * len(uuids)
        dist.all_gather_object(ranks, result)
        if rank == 0:
            combined = []
            for index, row in enumerate(rows):
                per_rank = [value["rows"][index] for value in ranks]
                rates = [sum(value["work_per_call"] * value["calls_per_sample"] for value in per_rank)
                         / max(value["host_seconds"][sample] * value["calls_per_sample"] for value in per_rank)
                         for sample in range(10)]
                combined.append({"phase": row["phase"], "shape_mkn": row.get("shape_mkn"),
                                 "worst_rank_common_interval_rates": rates, "median_rate": statistics.median(rates),
                                 "timing_scope": "sum actual batch work / slowest synchronized rank batch wall time"})
            args.output.write_text(json.dumps({"per_rank": ranks, "aggregate": combined}, indent=2) + "\n")
        dist.destroy_process_group()
    else:
        args.output.write_text(json.dumps(result, indent=2) + "\n")
    pynvml.nvmlShutdown()


if __name__ == "__main__":
    main()
