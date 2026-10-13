"""Isolated, unqualified Mirage LoRA decode candidate for Gemma 4 E2B.

No monkey patches or training entrypoint changes. Build/search runs belong in a
bounded GPU-queue worker. This module can inspect compatibility without CUDA or
Mirage installed. A graph definition is not a measured optimization.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
from pathlib import Path
import subprocess


MIRAGE_COMMIT = "f9eb70c254acefc9f3667b2a973d0dcf25471fce"
RANK = 32
CONTEXT_LIMIT = 32768


def build_lora_decode_graph(mi, in_features: int, out_features: int):
    """B1 BF16 dense projection plus rank32 LoRA; no weight merge or casts.

    Input order: X[1,K], W.T[K,N], A.T[K,32], B.T[32,N], scale[1,1].
    W/A/B are row-major PyTorch linear weights; transpose views are attached
    with their real strides. Scale remains an input, not baked into weights.
    Intermediate rounding may differ from native addmv_: qualify numerically.
    """
    if in_features <= 0 or out_features <= 0:
        raise ValueError("Projection dimensions must be positive")
    graph = mi.new_kernel_graph()
    x = graph.new_input(dims=(1, in_features), dtype=mi.bfloat16)
    w = graph.new_input(dims=(in_features, out_features),
                        strides=(1, in_features), dtype=mi.bfloat16)
    a = graph.new_input(dims=(in_features, RANK),
                        strides=(1, in_features), dtype=mi.bfloat16)
    b = graph.new_input(dims=(RANK, out_features),
                        strides=(1, RANK), dtype=mi.bfloat16)
    scale = graph.new_input(dims=(1, 1), dtype=mi.bfloat16)
    delta = graph.matmul(graph.matmul(x, a), b)
    graph.mark_output(graph.add(graph.matmul(x, w), graph.mul(delta, scale)))
    return graph


def run_lora_decode(kernel, x, weight, lora_a, lora_b, scale):
    """Call a previously compiled candidate with current represented tensors.

    Caller supplies the native BF16 inference casts for A/B. We retain no
    parameter pointers, snapshots or cast caches between calls, so supplying
    new adapters after a learner update does not require recompilation.
    Deliberately refuses autograd, prefill, quantized weights and other ranks.
    It does not replace native sampling, attention, cache, PLE or the learner.
    """
    import torch

    if torch.is_grad_enabled():
        raise RuntimeError("Mirage candidate is inference-only; use torch.no_grad()")
    if x.ndim != 3 or tuple(x.shape[:2]) != (1, 1):
        raise ValueError("Only B1, one-token decode is supported")
    if weight.ndim != 2 or weight.shape[1] != x.shape[2]:
        raise ValueError("Dense linear weight shape does not match input")
    k, n = x.shape[2], weight.shape[0]
    if tuple(lora_a.shape) != (RANK, k) or tuple(lora_b.shape) != (n, RANK):
        raise ValueError("LoRA must have rank32 and match the projection")
    if tuple(scale.shape) != (1, 1):
        raise ValueError("Supply native LoRA scale as a [1,1] tensor")
    tensors = (x, weight, lora_a, lora_b, scale)
    if any(t.dtype != torch.bfloat16 for t in tensors):
        raise ValueError("Supply represented BF16 tensors without implicit recasting")
    if any(t.device != x.device or not t.is_contiguous() for t in tensors):
        raise ValueError("Inputs must be contiguous and on the same device")
    if x.device.type != "cuda":
        raise ValueError("Compiled Mirage execution requires CUDA")
    outputs = kernel(inputs=[x.view(1, k), weight.t(), lora_a.t(), lora_b.t(), scale])
    if len(outputs) != 1 or tuple(outputs[0].shape) != (1, n):
        raise RuntimeError("Unexpected Mirage output geometry")
    return outputs[0].view(1, 1, n)


def source_compatibility(upstream: Path) -> dict:
    """Evaluate upstream's actual shared-memory guard without importing it."""
    commit = subprocess.check_output(
        ["git", "-C", str(upstream), "rev-parse", "HEAD"], text=True).strip()
    if commit != MIRAGE_COMMIT:
        raise ValueError(f"Expected pinned Mirage {MIRAGE_COMMIT}, got {commit}")
    files = ["python/mirage/utils.py", "python/mirage/mpk/persistent_kernel.py",
             "python/mirage/kernel.py", "demo/demo_lora.py", "LICENSE"]
    sources = {}
    for name in files:
        blob = (upstream / name).read_bytes()
        original = subprocess.check_output(
            ["git", "-C", str(upstream), "show", f"{MIRAGE_COMMIT}:{name}"])
        if blob != original:
            raise ValueError(f"Upstream source changed: {name}")
        sources[name] = hashlib.sha256(blob).hexdigest()
    tree = ast.parse((upstream / files[0]).read_text())
    function = next(n for n in tree.body if isinstance(n, ast.FunctionDef)
                    and n.name == "get_shared_memory_capacity")
    namespace = {}
    exec(compile(ast.Module(body=[function], type_ignores=[]), files[0], "exec"), namespace)
    capacities = {}
    for cc in (89, 120):
        try:
            capacities[str(cc)] = {"bytes": namespace[function.name](cc), "accepted": True}
        except AssertionError as error:
            capacities[str(cc)] = {"accepted": False, "error": str(error)}
    builders = sorted(str(p.relative_to(upstream))
                      for p in (upstream / "python/mirage/mpk/models").rglob("builder.py"))
    return {"commit": commit, "source_sha256": sources,
            "shared_memory_guard": capacities, "model_builders": builders,
            "gemma_builder_present": any("gemma" in p.lower() for p in builders),
            "scope": "Source checks only; SM89 guard acceptance does not qualify execution. "
                     "SM120 CUDA-path rejection does not prove the Triton backend cannot work."}


def baseline_bound(result: dict) -> dict:
    generation = sum(call["host_call_seconds"] for call in result["generation"])
    wall = result["training_wall_seconds"]
    if not 0 <= generation < wall:
        raise ValueError("Generation intervals must fit inside training wall time")
    fraction = generation / wall
    return {"generation_seconds": generation, "training_wall_seconds": wall,
            "generation_fraction": fraction,
            "ideal_whole_cycle_speedup_if_generation_were_free": 1 / (1 - fraction),
            "whole_cycle_speedup_if_generation_2x": 1 / (1 - fraction / 2),
            "scope": "All six retained training cycles, not just the requested900 interval. "
                     "Bound assumes unchanged learner/rewards and no added overhead. "
                     "It is not a measured Mirage speedup."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--model-config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    baseline = json.loads(args.baseline.read_text())
    config = json.loads(args.model_config.read_text())["text_config"]
    if config["model_type"] != "gemma4_text" or config["hidden_size"] != 1536:
        raise ValueError("Expected Gemma4 E2B text configuration")
    report = {"schema": "mirage_e2b_preparation_v1", "status": "unqualified_candidate",
              "upstream": source_compatibility(args.upstream),
              "baseline_bound": baseline_bound(baseline),
              "context_limit": CONTEXT_LIMIT, "lora_rank": RANK,
              "actual_prompt_lengths": sorted({c["actual_prompt_tensor_shape"][1]
                                               for c in baseline["generation"]}),
              "model_geometry": {k: config[k] for k in (
                  "hidden_size", "num_hidden_layers", "num_attention_heads",
                  "num_key_value_heads", "head_dim", "global_head_dim",
                  "num_kv_shared_layers", "hidden_size_per_layer_input", "sliding_window")},
              "inputs": {str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                         for p in (args.baseline, args.model_config, Path(__file__))},
              "gpu_experiments": 0, "training_entrypoints_modified": False,
              "numerically_qualified": False, "performance_measured": False,
              "training_quality_qualified": False}
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
