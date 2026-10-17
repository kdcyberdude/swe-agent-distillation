"""Isolated BF16 projection screen for the patched Mirage superoptimizer.

Compilation needs no CUDA device. Execution belongs in a six-GPU performance
lease after the stock model baseline. This is not a QAT weight replacement.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

SHAPES = ((1536, 6144), (12288, 1536), (5376, 21504))


def fp64_reference(x, weight):
    """Bound temporary memory for full-vocabulary output-head checks."""
    import torch
    represented = x.double()
    return torch.cat([represented @ weight[start:start + 4096].double().t()
                      for start in range(0, weight.shape[0], 4096)], dim=-1)


def projection_graph(mi, k, n):
    if k % 128 or n % 64:
        raise ValueError("This screen uses K tiles of 128 and N tiles of 64")
    graph = mi.new_kernel_graph()
    x = graph.new_input(dims=(1, k), dtype=mi.bfloat16)
    weight = graph.new_input(dims=(k, n), strides=(1, k), dtype=mi.bfloat16)
    block = mi.new_threadblock_graph(grid_dim=(n // 64, 1, 1), block_dim=(128, 1, 1),
                                    forloop_range=k // 128, reduction_dimx=64)
    a = block.new_input(x, input_map=(-1, -1, -1), forloop_dim=1)
    b = block.new_input(weight, input_map=(1, -1, -1), forloop_dim=0)
    result = block.forloop_accum(block.matmul(a, b))
    block.new_output(result, output_map=(1, -1, -1))
    graph.mark_output(graph.customized([x, weight], block)[0])
    return graph


def errors(candidate, reference):
    import torch
    value = candidate.double()
    if not torch.isfinite(value).all():
        raise ValueError("Non-finite projection output")
    difference = (value - reference).abs()
    rms = reference.square().mean().sqrt().item()
    return {"relative_l2": (difference.norm() / reference.norm().clamp_min(1e-30)).item(),
            "max_error_over_reference_rms": difference.max().item() / max(rms, 1e-30),
            "absolute_error_quantiles": torch.quantile(
                difference.flatten(), torch.tensor([.5, .9, .99, 1.], device=value.device,
                                                  dtype=torch.float64)).tolist()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--compile-only", action="store_true")
    parser.add_argument("--target", type=int, choices=(89, 120), default=120)
    args = parser.parse_args()
    import mirage as mi
    import torch

    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "versions.json").write_text(json.dumps({
        "torch": torch.__version__, "cuda": torch.version.cuda,
        "torch_path": torch.__file__, "mirage_path": mi.__file__}, indent=2) + "\n")
    torch.manual_seed(42)
    properties = None
    if not args.compile_only:
        properties = torch.cuda.get_device_properties(0)
        if properties.major * 10 + properties.minor != args.target:
            raise ValueError("Allocated GPU does not match the declared compilation target")
    results = []
    for k, n in SHAPES:
        device = "cpu" if args.compile_only else "cuda:0"
        x = torch.randn(1, k, device=device, dtype=torch.bfloat16)
        weight = torch.randn(n, k, device=device, dtype=torch.bfloat16)
        graph = projection_graph(mi, k, n)
        began = time.monotonic()
        compiled = graph.compile(inputs=[x, weight.t()], target_cc=args.target)
        if compiled is None or not graph.valid_kernels():
            raise RuntimeError(graph.get_error_message())
        source = compiled["code"]
        if "F32BF16BF16F32" not in source:
            raise RuntimeError("Projection code must accumulate BF16 products in FP32")
        (args.output / f"{k}_{n}.cu").write_text(source)
        row = {"k": k, "n": n, "target": args.target,
               "compile_seconds": time.monotonic() - began,
               "code_sha256": hashlib.sha256(source.encode()).hexdigest(),
               "max_shared_memory_bytes": compiled["max_smem_size"],
               "gpu_executed": not args.compile_only}
        if properties is not None:
            row["device"] = {"name": properties.name, "uuid": str(properties.uuid)}
        if not args.compile_only:
            # FP64 reference uses exactly the represented BF16 inputs.
            reference = x.double() @ weight.double().t()
            native = x @ weight.t()
            candidate = graph(inputs=[x, weight.t()])[0]
            torch.cuda.synchronize()
            torch.save({"x": x.cpu(), "weight": weight.cpu(),
                        "native": native.cpu(), "candidate": candidate.cpu()},
                       args.output / f"{k}_{n}.pt")
            row["native_error"] = errors(native, reference)
            row["candidate_error"] = errors(candidate, reference)
            # Exercise fresh inputs on a nondefault stream, as used by vLLM's
            # graph capture. A launch on the default stream is not sufficient.
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                fresh = -x.clone()
                changed = graph(inputs=[fresh, weight.t()])[0]
            stream.synchronize()
            row["fresh_input_nondefault_stream_error"] = errors(changed, -reference)
            # Frozen operation-screen limits; these do not qualify model quality.
            row["operation_screen_passed"] = (
                row["candidate_error"]["relative_l2"] <= .01 and
                row["candidate_error"]["max_error_over_reference_rms"] <= .1 and
                row["fresh_input_nondefault_stream_error"]["relative_l2"] <= .01 and
                row["fresh_input_nondefault_stream_error"]["max_error_over_reference_rms"] <= .1)
            if row["operation_screen_passed"]:
                timings = {}
                for name, function in (("native", lambda: x @ weight.t()),
                                       ("mirage", lambda: graph(inputs=[x, weight.t()]))):
                    capture_stream = torch.cuda.Stream()
                    capture_stream.wait_stream(torch.cuda.current_stream())
                    with torch.cuda.stream(capture_stream):
                        for _ in range(5):
                            function()
                    torch.cuda.current_stream().wait_stream(capture_stream)
                    capture = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(capture, stream=capture_stream):
                        # Keep capture outputs live through every replay.
                        captured_output = function()
                    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    start.record()
                    for _ in range(100):
                        capture.replay()
                    end.record()
                    end.synchronize()
                    timings[name] = start.elapsed_time(end) * 1000 / 100
                    del captured_output
                row["cuda_graph_microseconds"] = timings
                row["timing_scope"] = "Repeated operation graph replay with hot weights; not model throughput"
        results.append(row)
        (args.output / "results.json").write_text(json.dumps(results, indent=2) + "\n")
        print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
