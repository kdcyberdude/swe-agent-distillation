"""Bounded Mirage tiling screen for actual E2B merged MLP projections.

Use a six-GPU queue lease. Component timing cannot establish model quality or
speed. The packed 31B QAT weights are never substituted with BF16 weights.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

from inference_mirage_screen import baseline_ready
from mirage_projection import errors, fp64_reference


class PartitionedHead:
    """Independent output columns preserve each dot product's arithmetic.

    65,536-column views stay below Mirage's 2-GiB fingerprint allocation ceiling
    and 4,096-block graph limit even for N16 tiles. No K reduction is split.
    """
    def __init__(self, graph):
        self.graph = graph

    def compile(self, inputs, **kwargs):
        return self.graph.compile(inputs=[inputs[0], inputs[1][:, :65536]], **kwargs)

    def valid_kernels(self):
        return self.graph.valid_kernels()

    def get_error_message(self):
        return self.graph.get_error_message()

    def __call__(self, inputs):
        import torch
        x, weight = inputs
        pieces = [self.graph(inputs=[x, weight[:, start:start + 65536]])[0]
                  for start in range(0, weight.shape[1], 65536)]
        return [torch.cat(pieces, dim=-1)]


def projection(mi, k, n, tile_n, tile_k):
    if n == 262144:
        return PartitionedHead(projection(mi, k, 65536, tile_n, tile_k))
    graph = mi.new_kernel_graph()
    x = graph.new_input(dims=(1, k), dtype=mi.bfloat16)
    weight = graph.new_input(dims=(k, n), strides=(1, k), dtype=mi.bfloat16)
    block = mi.new_threadblock_graph(grid_dim=(n // tile_n, 1, 1),
                                    block_dim=(128, 1, 1),
                                    forloop_range=k // tile_k, reduction_dimx=64)
    a = block.new_input(x, input_map=(-1, -1, -1), forloop_dim=1)
    b = block.new_input(weight, input_map=(1, -1, -1), forloop_dim=0)
    result = block.forloop_accum(block.matmul(a, b))
    block.new_output(result, output_map=(1, -1, -1))
    graph.mark_output(graph.customized([x, weight], block)[0])
    return graph


def timing(torch, function, cold=False):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(5):
            function()
    torch.cuda.current_stream().wait_stream(stream)
    capture = torch.cuda.CUDAGraph()
    operations = 1 if cold else 100
    with torch.cuda.graph(capture, stream=stream):
        retained = [function() for _ in range(operations)]
    # 256 MiB exceeds the L2 capacity of either measured card. Eviction runs
    # before the timing event; its duration is excluded from the operation.
    flush = torch.ones(64 * 1024 * 1024, device="cuda") if cold else None
    samples = []
    for _ in range(20 if cold else 5):
        if flush is not None:
            flush.add_(1)
        start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        start.record()
        # Batch short operations inside the graph so Python replay cadence
        # cannot masquerade as device kernel time.
        capture.replay()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) * 1000 / operations)
    del retained
    return samples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--compile-only", action="store_true")
    args = parser.parse_args()
    spec = json.loads(args.spec.read_text())
    baseline_ready(Path(spec["baseline_job"]), Path(spec["baseline_audit"]))
    # Import the same Torch package as the baseline, plus isolated Mirage/z3.
    import os
    import sys
    import hashlib
    import site
    for name, expected in spec["pins"].items():
        if hashlib.sha256(Path(name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Runtime input changed: {name}")
    os.environ["PATH"] = spec["cuda_bin"] + os.pathsep + os.environ["PATH"]
    sys.path[:0] = spec["torch_site"].split(os.pathsep)
    site.addsitedir(spec["torch_site"].split(os.pathsep)[0])
    import torch
    import mirage as mi
    args.output.mkdir(parents=True, exist_ok=False)
    rows = []
    devices = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
    if not args.compile_only and (len(devices) != 6 or any(not u.startswith("GPU-") for u in devices)):
        raise ValueError("Reserve GPUs0–5 through the queue")
    for physical, target in ((0, 120), (2, 89)):
        if not args.compile_only:
            torch.cuda.set_device(physical)
            prop = torch.cuda.get_device_properties(physical)
            if prop.major * 10 + prop.minor != target:
                raise ValueError("GPU architecture differs from declared target")
        for k, n in ((1536, 12288), (1536, 24576), (12288, 1536),
                     (1536, 262144), (5376, 262144)):
            torch.manual_seed(42)
            device = "cpu" if args.compile_only else f"cuda:{physical}"
            x = torch.randn(1, k, dtype=torch.bfloat16, device=device)
            weight = torch.randn(n, k, dtype=torch.bfloat16, device=device)
            native = reference = None
            if not args.compile_only:
                native = x @ weight.t()
                reference = fp64_reference(x, weight)
                torch.save({"x": x.cpu(), "weight": weight.cpu(), "native": native.cpu()},
                           args.output / f"gpu{physical}_{k}_{n}_inputs.pt")
            tiles = [(64, 128)]
            if n in (24576, 1536):
                tiles += [(16, 256), (16, 512), (32, 256), (32, 512)]
            if n == 262144:
                tiles += [(32, 256), (16, 512 if k == 1536 else 768)]
            if n == 1536:
                tiles += [(8, 512), (8, 1024)]
            for tile_n, tile_k in tiles:
                name = f"gpu{physical}_{k}_{n}_{tile_n}_{tile_k}"
                graph = projection(mi, k, n, tile_n, tile_k)
                began = time.monotonic()
                compiled = graph.compile(inputs=[x, weight.t()], target_cc=target)
                if compiled is None or not graph.valid_kernels():
                    raise RuntimeError(graph.get_error_message())
                (args.output / f"{name}.cu").write_text(compiled["code"])
                row = dict(physical=physical, target=target, k=k, n=n,
                           tile_n=tile_n, tile_k=tile_k, grid_blocks=n // tile_n,
                           blocks_per_launch=min(n, 65536) // tile_n if n == 262144 else n // tile_n,
                           output_partitions=4 if n == 262144 else 1,
                           compile_seconds=time.monotonic() - began,
                           torch=torch.__version__, torch_path=torch.__file__,
                           shared_bytes=compiled["max_smem_size"],
                           gpu_executed=not args.compile_only)
                if not args.compile_only:
                    candidate = graph(inputs=[x, weight.t()])[0]
                    torch.cuda.synchronize()
                    row["native_error"] = errors(native, reference)
                    row["candidate_error"] = errors(candidate, reference)
                    alternate = torch.cuda.Stream()
                    alternate.wait_stream(torch.cuda.current_stream())
                    with torch.cuda.stream(alternate):
                        fresh = -x.clone()
                        changed = graph(inputs=[fresh, weight.t()])[0]
                    alternate.synchronize()
                    row["fresh_stream_error"] = errors(changed, -reference)
                    torch.save({"candidate": candidate.cpu(), "fresh_stream": changed.cpu(),
                                "reference": reference.cpu()}, args.output / f"{name}_output.pt")
                    row["operation_screen_passed"] = all(
                        row[key]["relative_l2"] <= .01 and
                        row[key]["max_error_over_reference_rms"] <= .1
                        for key in ("candidate_error", "fresh_stream_error"))
                    if row["operation_screen_passed"]:
                        row["native_us"] = timing(torch, lambda: x @ weight.t())
                        row["mirage_us"] = timing(torch, lambda: graph(inputs=[x, weight.t()]))
                        row["native_cold_us"] = timing(torch, lambda: x @ weight.t(), cold=True)
                        row["mirage_cold_us"] = timing(torch, lambda: graph(inputs=[x, weight.t()]), cold=True)
                rows.append(row)
                (args.output / "results.json").write_text(json.dumps(rows, indent=2) + "\n")
                print(json.dumps(row), flush=True)
    (args.output / "completion.json").write_text(json.dumps({"scope":
        "Represented-input operation screens and hot/cold graph timings only; no model qualification",
        "compile_only": args.compile_only, "completed": True}, indent=2) + "\n")


if __name__ == "__main__":
    main()
