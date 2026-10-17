"""Operation screen for native FP8 tiles; original scales and K128 accumulation."""
import json
import os
from pathlib import Path
import statistics

import torch

from inference_bench import sha, write


def tile(m, n):
    return dict(BLOCK_SIZE_M=m, BLOCK_SIZE_N=n, BLOCK_SIZE_K=128,
                GROUP_SIZE_M=32, num_warps=4, num_stages=2)


def loaded_scale(value):
    if value.dtype != torch.bfloat16:
        raise ValueError("Expected original checkpoint BF16 scale values")
    # Fp8LinearMethod.create_weights creates BlockQuantScaleParameter in FP32;
    # the native loader copies checkpoint BF16 values into it without loss.
    return value.float()


def reference(a, weight, a_scale, weight_scale, rows, columns):
    """FP64 full-K dot products of the same represented FP8 values and scales."""
    x = a.float()[rows].double() * a_scale[rows].double().repeat_interleave(128, dim=1)
    w = weight.float()[columns].double() * weight_scale[columns // 128].double().repeat_interleave(128, dim=1)
    return x @ w.t()


def errors(value, expected):
    delta = value.double() - expected
    rms = expected.square().mean().sqrt().clamp_min(1e-30)
    return dict(relative_l2=(delta.square().sum().sqrt() / expected.square().sum().sqrt().clamp_min(1e-30)).item(),
                max_error_over_reference_rms=(delta.abs().max() / rms).item())


def capture(function):
    # Native Triton compilation is outside capture/timing. Every tile uses the
    # same fresh Torch stream; no default-stream dependency is introduced.
    function()
    torch.cuda.synchronize()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        function()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            result = function()
    torch.cuda.current_stream().wait_stream(stream)
    graph.replay()
    torch.cuda.synchronize()
    return graph, result


def timing(graph, flush):
    values = []
    for _ in range(9):
        flush.add_(1)
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        graph.replay()
        end.record()
        end.synchronize()
        values.append(start.elapsed_time(end) * 1000)
    return statistics.median(values)


def run(spec, output):
    from safetensors import safe_open
    from vllm.model_executor.layers.quantization.utils import fp8_utils as utils
    if os.environ["CUDA_VISIBLE_DEVICES"].split(",") != spec["gpu_uuids"]:
        raise ValueError("Reserve exactly the six pinned GPUs, excluding GPU6")
    path = Path(spec["model"]) / "layers-0.safetensors"
    if sha(path) != spec["weight_file_sha256"]:
        raise ValueError("Pinned original FP8 layer changed")
    output.mkdir(parents=True, exist_ok=False)
    with safe_open(path, framework="pt", device="cpu") as source:
        prefix = "model.language_model.layers.0.mlp."
        weights = {name: source.get_tensor(prefix + name) for name in (
            "gate_proj.weight", "up_proj.weight", "down_proj.weight",
            "gate_proj.weight_scale_inv", "up_proj.weight_scale_inv", "down_proj.weight_scale_inv")}
    shapes = {"gate_up": (torch.cat([weights["gate_proj.weight"], weights["up_proj.weight"]]),
                           torch.cat([weights["gate_proj.weight_scale_inv"], weights["up_proj.weight_scale_inv"]])),
              "down": (weights["down_proj.weight"], weights["down_proj.weight_scale_inv"])}
    original_loader = utils.get_w8a8_block_fp8_configs
    rows = []
    try:
        for device in (0, 2):
            torch.cuda.set_device(device)
            props = torch.cuda.get_device_properties(device)
            if (props.major, props.minor) != ((12, 0) if device == 0 else (8, 9)):
                raise ValueError("GPU architecture differs from the declared operation pair")
            flush = torch.zeros(256 * 1024 * 1024, dtype=torch.uint8, device=device)
            for name, (cpu_weight, cpu_scale) in shapes.items():
                weight, scale = cpu_weight.to(device), loaded_scale(cpu_scale).to(device)
                n, k = weight.shape
                if weight.dtype != torch.float8_e4m3fn or scale.dtype != torch.float32:
                    raise ValueError("Preserve original E4M3/FP32 block scales")
                if original_loader(n, k, 128, 128) is not None:
                    raise ValueError("This screen is against the observed untuned native kernel")
                for m in (1, 6, 30, 2048):
                    generator = torch.Generator(device=device).manual_seed(42)
                    x = torch.randn(m, k, device=device, dtype=torch.bfloat16, generator=generator)
                    a, a_scale = utils.per_token_group_quant_fp8(x, 128, use_ue8m0=False)
                    selected_rows = torch.arange(min(m, 8), device=device)
                    selected_columns = torch.tensor([0, 31, 63, 127, 128, 255, n - 1], device=device)
                    expected = reference(a, weight, a_scale, scale, selected_rows, selected_columns)
                    function = lambda: utils.w8a8_triton_block_scaled_mm(a, weight, a_scale, scale, [128, 128], torch.bfloat16)
                    utils.get_w8a8_block_fp8_configs = lambda *args: None
                    native_graph, native = capture(function)
                    native_before = timing(native_graph, flush)
                    native_error = errors(native[selected_rows[:, None], selected_columns], expected)
                    for config in (tile(16, 32), tile(16, 64), tile(16, 128), tile(32, 64), tile(32, 128)):
                        utils.get_w8a8_block_fp8_configs = lambda *args, config=config: {m: config}
                        graph, value = capture(function)
                        candidate_error = errors(value[selected_rows[:, None], selected_columns], expected)
                        finite = bool(torch.isfinite(value).all())
                        exact = bool(torch.equal(native, value))
                        duration = timing(graph, flush)
                        row = dict(device=device, uuid=spec["gpu_uuids"][device], arch=props.major * 10 + props.minor,
                            shape=[m, n, k], projection=name, config=config,
                            native_cold_before_us=native_before, candidate_cold_us=duration,
                            finite=finite, native_bf16_identical=exact, native_error=native_error,
                            candidate_error=candidate_error, passed=finite and exact and candidate_error["relative_l2"] <= .01
                                and candidate_error["max_error_over_reference_rms"] <= .1)
                        rows.append(row)
                        write(output / "results.json", rows)
                        del graph, value
                    native_after = timing(native_graph, flush)
                    for row in rows[-5:]:
                        row.update(native_cold_after_us=native_after,
                                   speedup=min(native_before, native_after) / row["candidate_cold_us"])
                    write(output / "results.json", rows)
                    print(json.dumps(dict(device=device, projection=name, m=m,
                        best_exact_speedup=max((r["speedup"] for r in rows[-5:] if r["passed"]), default=None))), flush=True)
                    del native_graph, native, a, a_scale, x
                del weight, scale
            del flush
    finally:
        utils.get_w8a8_block_fp8_configs = original_loader
    write(output / "completion.json", dict(completed=True, cases=len(rows), promoted=False,
        scope="Native operation tuning with original represented FP8 weights/scales, FP32 accumulation, "
              "K128 scaling/reduction order unchanged. N32/N64 tiles reuse the existing per-column "
              "scale lookup. Full BF16 equality to native plus full-K FP64 sampled outputs required. "
              "Synthetic inputs; not actual activations, model throughput, or quality qualification."))


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(json.loads(args.spec.read_text()), args.output)
