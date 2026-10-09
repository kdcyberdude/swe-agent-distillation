"""Bounded ABBA benchmark and VJP check on captured real E2B attention cases."""
import argparse
import hashlib
import json
from pathlib import Path
import statistics
from types import SimpleNamespace

import torch
from safetensors.torch import load_file, save_file
from transformers.models.gemma4.modeling_gemma4 import eager_attention_forward
from fused_softmax import attention, attention_native, attention_exact_backward, attention_exact, attention_padded_gemm, attention_recompute
from window_attention import attention_window, attention_window_forward, attention_window_score, attention_window_score_4090, attention_window_vjp_4090, attention_window_dp_4090, attention_window_av_4090, attention_window_dq_4090


def error(reference, candidate):
    a, b = reference.double(), candidate.double()
    return {"exact": torch.equal(reference.contiguous().view(torch.uint8), candidate.contiguous().view(torch.uint8)),
            "relative_l2": float((a - b).square().sum().sqrt() / a.square().sum().sqrt()),
            "max_absolute": float((a - b).abs().max()),
            "equal_fraction": float((reference == candidate).float().mean()),
            "finite": bool(torch.isfinite(candidate).all())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=4)
    parser.add_argument("--benchmark-reference", choices=["eager", "recompute", "window_score_4090", "window_vjp_4090", "window_dp_4090", "window_av_4090"], default="eager")
    parser.add_argument("--implementation", choices=["fused", "fused_casts", "exact_backward", "exact", "padded_gemm", "recompute", "window", "window_forward", "window_score", "window_vjp_4090", "window_dp_4090", "window_av_4090", "window_dq_4090"], default="fused")
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    results = []
    for kind in ("local", "global"):
        path = args.cases / f"{kind}.safetensors"
        meta = json.loads(path.with_suffix(".json").read_text())
        cpu = load_file(str(path))
        values = {}
        for name in ("query", "key", "value"):
            values[name] = torch.empty_strided(cpu[name].shape, meta["strides"][name],
                                              device="cuda", dtype=cpu[name].dtype)
            values[name].copy_(cpu[name]).requires_grad_(True)
        mask, upstream = [cpu[name].to("cuda") for name in ("mask", "upstream_gradient")]
        module = SimpleNamespace(num_key_value_groups=meta["groups"], training=True,
                                 is_sliding=kind == "local", sliding_window=meta["sliding_window"])
        functions = {"eager": eager_attention_forward, "recompute": attention_recompute, "window_score_4090": attention_window_score_4090, "window_vjp_4090": attention_window_vjp_4090, "window_dp_4090": attention_window_dp_4090, "window_av_4090": attention_window_av_4090, "fused": {
            "fused": attention, "fused_casts": attention_native, "exact_backward": attention_exact_backward, "exact": attention_exact, "padded_gemm": attention_padded_gemm, "recompute": attention_recompute, "window": attention_window, "window_forward": attention_window_forward, "window_score": attention_window_score, "window_vjp_4090": attention_window_vjp_4090, "window_dp_4090": attention_window_dp_4090, "window_av_4090": attention_window_av_4090, "window_dq_4090": attention_window_dq_4090}[args.implementation]}

        def iteration(name, save=False):
            for value in values.values():
                value.grad = None
            start, middle, end = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
            start.record()
            output = functions[name](module, **values, attention_mask=mask, scaling=meta["scaling"],
                                      dropout=meta["dropout"], softcap=meta["softcap"])[0]
            middle.record()
            output.backward(upstream)
            end.record()
            end.synchronize()
            tensors = {"output": output.detach().cpu().contiguous(),
                       **{name: value.grad.detach().cpu().contiguous() for name, value in values.items()}} if save else None
            return {"forward_ms": start.elapsed_time(middle), "backward_ms": middle.elapsed_time(end),
                    "total_ms": start.elapsed_time(end)}, tensors

        _, reference = iteration("eager", True)
        _, candidate = iteration("fused", True)  # Compilation excluded from measurements.
        comparisons = {name: error(reference[name], candidate[name]) for name in reference}
        capture_check = error(cpu["output"], reference["output"])
        save_file(reference, str(args.output / f"{kind}-reference.safetensors"))
        save_file(candidate, str(args.output / f"{kind}-candidate.safetensors"))
        rows = []
        for _ in range(args.repeats):
            for name in (args.benchmark_reference, "fused", "fused", args.benchmark_reference):
                row, _ = iteration(name)
                rows.append({"implementation": name, **row})
        medians = {name: {metric: statistics.median(r[metric] for r in rows if r["implementation"] == name)
                          for metric in ("forward_ms", "backward_ms", "total_ms")} for name in (args.benchmark_reference, "fused")}
        result = {"kind": kind, "case_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                  "metadata": meta, "capture_reference_check": capture_check, "comparisons": comparisons,
                  "diagnostic_gate_pass": capture_check["exact"] and all(e["finite"] and e["relative_l2"] <= .02
                                                                            for e in comparisons.values()),
                  "rows": rows, "median": medians,
                  "benchmark_reference": args.benchmark_reference,
                  "speedup": medians[args.benchmark_reference]["total_ms"] / medians["fused"]["total_ms"]}
        results.append(result)
        (args.output / "attention-probe.json").write_text(json.dumps({"scope": "Isolated real warmup attention inputs and upstream VJP, original strides; not full SFT qualification",
            "gpu": torch.cuda.get_device_name(), "torch": torch.__version__,
            "implementation": args.implementation, "results": results}, indent=2) + "\n")
        print(json.dumps({k: result[k] for k in ("kind", "diagnostic_gate_pass", "comparisons", "median", "speedup")}), flush=True)
        del values, mask, upstream, cpu
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
