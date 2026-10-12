"""Root-held same-input Mirage RMSNorm screen; no model or complete GRPO claims."""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
from pathlib import Path
import signal
import statistics
import threading
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--gpu-uuid")
    parser.add_argument("--build-directory", type=Path)
    args = parser.parse_args()
    if not args.run:
        print(json.dumps({"default_off": True, "GPU_calls": 0, "compiled": False}))
        return
    if (not args.gpu_uuid or not args.gpu_uuid.startswith("GPU-")
            or os.environ.get("CUDA_VISIBLE_DEVICES") != args.gpu_uuid or "," in args.gpu_uuid):
        raise ValueError("One root-assigned GPU UUID export required")
    build = args.build_directory
    if build is None or not build.is_absolute() or build.exists():
        raise ValueError("Fresh absolute root-owned build directory required")
    os.sched_setaffinity(0, {43})
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError("180-second operation bound")))
    signal.alarm(180)
    os.environ.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MAX_JOBS="1",
                      CUDA_CACHE_MAXSIZE=str(32 << 20), CUDA_CACHE_PATH=str(build / "cuda-cache"),
                      TMPDIR=str(build / "compiler-tmp"))
    build.mkdir()
    (build / "compiler-tmp").mkdir()
    stop = threading.Event()

    def watch():
        while not stop.wait(.1):
            for line in Path("/proc/self/status").read_text().splitlines():
                if line.startswith("VmRSS:") and int(line.split()[1]) * 1024 > 4 << 30:
                    os.write(2, b"Mirage operation exceeded4GiB parentRSS\n")
                    os._exit(137)
            entries = list(build.rglob("*"))
            total = 0
            for path in entries:
                try:
                    if path.is_file():
                        total += path.stat().st_size
                except FileNotFoundError:
                    pass  # nvcc removes its owned temporary files while this sampler reads them.
            if len(entries) > 4096 or total > 64 << 20:
                os.write(2, b"Mirage build exceeded64MiB or4096entries\n")
                os._exit(137)
    threading.Thread(target=watch, daemon=True).start()
    path = Path(__file__).with_name("baseline32k-mirage-rmsnorm-candidate-v1.py")
    spec = importlib.util.spec_from_file_location("_mirage_rmsnorm_candidate", path)
    candidate = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(candidate)
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(20261012)
    assert torch.cuda.device_count() == 1
    capability = torch.cuda.get_device_capability(0)
    assert capability in ((8, 9), (12, 0))
    torch.cuda.set_per_process_memory_fraction((128 << 20) / torch.cuda.get_device_properties(0).total_memory, 0)
    binary = build / "mirage-native-ir-rmsnorm.so"
    compile_receipt = candidate.compile_candidate(binary, arch="sm_" + str(capability[0]) + str(capability[1]), enabled=True)
    operation = candidate.bind(torch, binary, enabled=True)
    from vllm.ir.ops.layernorm import rms_norm
    native = rms_norm.impls["native"].impl_fn
    criteria = {"atol": .0078125, "rtol": .015625, "relative_RMS": .004,
                "reference_spread_allowance_ratio": .25,
                "rationale": "BF16 normalized-before-weight contract; up to2BF16 rounding steps and cancellation floor, tighter RMS"}

    def compare(a, b):
        difference = (a.float() - b.float()).abs()
        allowance = criteria["atol"] + criteria["rtol"] * b.float().abs()
        relative = float(difference.square().mean().sqrt() / b.float().square().mean().sqrt().clamp_min(1e-6))
        ratio = float((difference / allowance).max())
        return {"relative_RMS": relative, "max_abs": float(difference.max()), "max_allowance_ratio": ratio,
                "passed": relative <= criteria["relative_RMS"] and ratio <= 1}

    cases = []
    failed = False
    started = time.monotonic()
    with torch.inference_mode():
        for width in (256, 512, 1536, 5376):
            if failed:
                break
            for rows in (1, 2, 64):
                if failed:
                    break
                for scale in (.0001, .25, 2.):
                    x = (torch.randn(rows, width, device="cuda", dtype=torch.bfloat16) * scale).contiguous()
                    weight = (torch.randn(width, device="cuda", dtype=torch.bfloat16) * .1 + 1).contiguous()
                    output = torch.empty_like(x)
                    f = x.float()
                    reference = ((f * torch.rsqrt(f.square().mean(-1, keepdim=True) + 1e-6)).to(torch.bfloat16) * weight).to(torch.bfloat16)
                    grouped = f.square().reshape(rows, width // 32, 32).sum(-1).sum(-1, keepdim=True) / width
                    ref2 = ((f * torch.rsqrt(grouped + 1e-6)).to(torch.bfloat16) * weight).to(torch.bfloat16)
                    stock = native(x, weight, 1e-6)
                    actual = operation(x, weight, output)
                    torch.cuda.synchronize()
                    metrics = {"candidate": compare(actual, reference), "native": compare(stock, reference),
                               "reference_spread": compare(ref2, reference)}
                    finite = all(bool(torch.isfinite(a).all()) for a in (actual, stock, reference, ref2))
                    passed = finite and all(metrics[name]["passed"] for name in ("candidate", "native")) and metrics["reference_spread"]["max_allowance_ratio"] <= .25
                    row = {"width": width, "rows": rows, "scale": scale, "finite": finite,
                           "metrics": metrics, "passed": passed, "exact_native_bytes_diagnostic": bool(torch.equal(actual, stock))}
                    if scale == .25 and passed:
                        controls = {"native": lambda: native(x, weight, 1e-6), "candidate": lambda: operation(x, weight, output)}
                        graphs, retained, samples = {}, {}, {"native": [], "candidate": []}
                        for name, fn in controls.items():
                            for _ in range(10):
                                fn()
                            torch.cuda.synchronize()
                            graph = torch.cuda.CUDAGraph()
                            with torch.cuda.graph(graph):
                                retained[name] = fn()
                            graphs[name] = graph
                        for block in range(8):
                            order = ("native", "candidate") if block % 2 == 0 else ("candidate", "native")
                            for name in order:
                                a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                                a.record()
                                for _ in range(128):
                                    graphs[name].replay()
                                b.record()
                                b.synchronize()
                                samples[name].append(a.elapsed_time(b) * 1000 / 128)
                        replay = {name: compare(value, reference) for name, value in retained.items()}
                        row["graph_operation_timing"] = {"samples_us": samples,
                            "median_us": {name: statistics.median(values) for name, values in samples.items()},
                            "replay_metrics": replay, "native_control": "Eager native-IR operator chain captured in one CUDA graph; actor Inductor fusion unknown",
                            "host_enqueue_gaps_included": True, "actor_speedup": None}
                        row["passed"] = row["passed"] and all(item["passed"] for item in replay.values())
                        del graphs, retained
                    cases.append(row)
                    if not row["passed"]:
                        failed = True
                        break
    torch.cuda.synchronize()
    report = {"schema": "baseline32k_mirage_rmsnorm_operation_result_v1", "completed": True,
              "operation_numerical_screen_passed": all(c["passed"] for c in cases) and len(cases) == 36,
              "criteria": criteria, "cases": cases, "compile_receipt": compile_receipt,
              "gpu_uuid": args.gpu_uuid, "compute_capability": capability,
              "operation_wall_seconds_excluding_import_compile": time.monotonic() - started,
              "peak_allocated_bytes": torch.cuda.max_memory_allocated(), "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
              "synthetic_inputs": True, "model_loaded": False, "Marlin_changed": False, "KV_access": False,
              "sampling_changed": False, "actor_speedup": None, "complete_GRPO_speedup": None,
              "useful_MFU": None, "board_energy": None, "numerical_training_quality_qualified": False,
              "bounds": {"worker_seconds": 180, "compile_seconds": 90, "allocator_bytes": 128 << 20,
                         "build_disk_bytes": 64 << 20, "parent_RSS_bytes": 4 << 30,
                         "compiler_process_tree_RAM": "Root must impose4GiB external process-tree cap; parent watcher alone excludes compiler"}}
    stop.set()
    signal.alarm(0)
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
