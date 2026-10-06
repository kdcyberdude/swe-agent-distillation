"""Fixed-six original deterministic attention references; synthetic, CPU dry by default."""
import gc
import json
import os
from pathlib import Path
import statistics
import time
from types import FunctionType
import hardware_roofline_microbench_six_v3 as previous

PORT = 29848
CAP = 4 * 2**30
# Source-exact reversed V8 query chunks: start/end and clipped key start.
CASES = (("global1024", 512, 1, 7168, 8192, 0, None),
         ("global575", 512, 1, 8192, 8767, 0, None),
         ("local1024", 256, 2, 7168, 8192, 6145, 1024),
         ("local575", 256, 2, 8192, 8767, 7169, 1024))


def plan():
    return {"kind": "hardware_attention_calibration_six_v1", "execute": False,
        "fixed_world_size": 6, "master_port": PORT, "maximum_torch_reserved_device_bytes": CAP,
        "cases": [dict(zip(("name", "D", "KV_heads", "q_start", "q_end", "k_start", "window"), x)) for x in CASES],
        "query_heads": 4, "Q_and_output_dtype": "bfloat16", "K_V_and_SDPA_core_dtype": "float32",
        "backend": "original gemma_tiled_efficient_training_v4.kernel._attend; forced EFFICIENT_ATTENTION",
        "mode": "strict deterministic; FP32 efficient SDPA FastF32 branch; no BF16/TF32 substitution",
        "warmups_per_case": 1, "timed_trials_per_case": 3,
        "COMMON": {"deterministic_algorithms": True, "CUBLAS_WORKSPACE_CONFIG": ":4096:8", "allow_tf32": False},
        "CPU_Gloo_barriers_outside_timers": True, "host_addition_rank": 0,
        "host_addition_bytes_per_operand": 64 * 2**20, "host_addition_threads": 2,
        "not_measured": ["physical FastF32 instruction counts", "counter-measured traffic", "NCCL/SHM",
            "full cycle", "whole-GPU occupancy", "model numerical compatibility", "absolute hardware ceiling"],
        "no_model_payload_reads": True, "optimizer_steps": 0,
        "absolute_hardware_roof_or_training_qualification": False}


def measure(physical_index):
    if physical_index not in range(6) or os.environ.get("CUDA_VISIBLE_DEVICES") != str(physical_index):
        raise ValueError("Exactly one ROOT-selected physical GPU required")
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
        raise ValueError("Original COMMON environment required before Torch import")
    import torch
    import gemma_tiled_efficient_training_v4 as kernel
    if torch.version.git_version != 'cf30153c4c131c8164ee7798e5022d810682e2cb':
        raise ValueError('Pinned installed PyTorch attention dispatch source required')
    torch.cuda.set_device(0)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    props = torch.cuda.get_device_properties(0)
    if props.name != ("NVIDIA GeForce RTX 5090" if physical_index in (0, 1, 5) else "NVIDIA GeForce RTX 4090"):
        raise ValueError("Physical-index card type mismatch")
    barrier = torch.distributed.barrier
    torch.cuda.reset_peak_memory_stats()
    rows = []
    for name, dim, kv_heads, start, end, k_start, window in CASES:
        torch.manual_seed(2026100600 + physical_index)
        q = torch.randn((1, 4, end-start, dim), device="cuda", dtype=torch.bfloat16, requires_grad=True)
        k = torch.randn((1, kv_heads, end-k_start, dim), device="cuda", dtype=torch.float32, requires_grad=True)
        v = torch.randn_like(k, requires_grad=True)
        dy = torch.randn_like(q)
        def call():
            out = kernel._attend(q, k, v, start, k_start, window, dim**-.5)
            grads = torch.autograd.grad(out, (q, k, v), dy)
            return out, grads
        barrier()
        out, grads = call()
        torch.cuda.synchronize()
        del out, grads
        trials = []
        for trial in range(3):
            barrier()
            began = previous.stamp()
            a, b, z = (torch.cuda.Event(enable_timing=True) for _ in range(3))
            host_start = time.perf_counter()
            a.record()
            out = kernel._attend(q, k, v, start, k_start, window, dim**-.5)
            b.record()
            grads = torch.autograd.grad(out, (q, k, v), dy)
            z.record(); z.synchronize()
            finished = previous.stamp()
            trials.append({"trial": trial, "start": began, "end": finished,
                "FW_CUDA_event_seconds": a.elapsed_time(b)/1000,
                "VJP_CUDA_event_seconds": b.elapsed_time(z)/1000,
                "host_FW_VJP_completion_seconds": time.perf_counter()-host_start})
            if out.dtype != torch.bfloat16 or [x.dtype for x in grads] != [torch.bfloat16, torch.float32, torch.float32]:
                raise ValueError("Original mixed-dtype rounding boundary changed")
            del out, grads
            barrier()
        rows.append({"case": name, "Q": list(q.shape), "K_V": list(k.shape), "q_start": start,
            "k_start": k_start, "window": window, "trials": trials,
            "FW_CUDA_event_median_seconds": statistics.median(x["FW_CUDA_event_seconds"] for x in trials),
            "VJP_CUDA_event_median_seconds": statistics.median(x["VJP_CUDA_event_seconds"] for x in trials),
            "rectangle_FW_logical_FP32_FLOPs": 4 * 4 * (end-start) * (end-k_start) * dim,
            "logical_FLOPs_are_not_FastF32_instruction_counts_or_active_edge_work": True})
        del q, k, v, dy, call
        gc.collect(); torch.cuda.empty_cache()
    barrier()
    host_add = None
    if physical_index == 0:
        torch.set_num_threads(2)
        x = torch.zeros(16 * 2**20, dtype=torch.float32)
        y = torch.full_like(x, .001)
        x.add_(y)
        samples = []
        for _ in range(3):
            began = time.perf_counter()
            for _ in range(10): x.add_(y)
            samples.append(time.perf_counter()-began)
        host_add = {"dtype": "float32", "threads": 2, "elements": x.numel(), "calls_per_block": 10,
            "block_seconds": samples, "modeled_read_read_write_bytes_per_block": 10 * 3 * x.numel() * 4,
            "median_logical_bytes_per_second": 10 * 3 * x.numel() * 4 / statistics.median(samples),
            "scope": "Synthetic two-thread host in-place add; cache/DRAM mix, not measured physical traffic or original stride cost"}
        del x, y
    barrier()
    peak = torch.cuda.max_memory_reserved()
    if peak > CAP: raise ValueError("Original4GiB Torch reserved cap exceeded")
    return {**plan(), "execute": True, "physical_index": physical_index, "GPU_name": props.name,
        "torch_version": torch.__version__, "torch_git": torch.version.git_version,
        "compute_capability": [props.major, props.minor], "SM_count": props.multi_processor_count,
        "torch_peak_reserved_device_bytes": peak, "torch_peak_allocated_device_bytes": torch.cuda.max_memory_allocated(),
        "results": rows, "host_addition": host_add}


def aggregate(rows):
    if sorted(x["physical_index"] for x in rows) != list(range(6)):
        raise ValueError("Six distinct physical-card measurements required")
    return [{"case": CASES[i][0], "common_covering_host_FW_VJP_seconds": [
        (max(x["results"][i]["trials"][t]["end"]["monotonic_ns"] for x in rows)
        - min(x["results"][i]["trials"][t]["start"]["monotonic_ns"] for x in rows))/1e9
        for t in range(3)]} for i in range(4)]


def rebound(fn):
    labels = {"hardware_roofline_microbench_six_worker_v3": "hardware_attention_calibration_six_worker_v1",
        "hardware_roofline_microbench_six_complete_v3": "hardware_attention_calibration_six_complete_v1",
        "hardware_roofline_microbench_six_v3": "hardware_attention_calibration_six_v1",
        "--master-port=29830": "--master-port=29848", 29830: PORT}
    constants = tuple(labels.get(x, x) if isinstance(x, (str, int)) else x for x in fn.__code__.co_consts)
    scope = {**fn.__globals__, **globals(), "_scope": {"measure": measure}}
    bound = FunctionType(fn.__code__.replace(co_consts=constants), scope, fn.__name__, fn.__defaults__, fn.__closure__)
    bound.__kwdefaults__ = fn.__kwdefaults__
    return bound


original = type("Plan", (), {"plan": staticmethod(plan), "COPY_BYTES": 0})
worker = rebound(previous.worker)
main = rebound(previous.main)
main.__globals__["worker"] = worker

if __name__ == "__main__": main()
