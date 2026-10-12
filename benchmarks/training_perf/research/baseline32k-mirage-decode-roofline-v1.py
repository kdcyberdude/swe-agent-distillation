"""Conditional source-derived decode rooflines; never infer MFU from HTTP time."""
from __future__ import annotations

from fractions import Fraction
import hashlib
import json
import os
from pathlib import Path
import resource

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).parent
FILES = {
    "geometry": HERE / "grpo31-vllm-megakernel-resume-20261011-critical-path-v2.json",
    "capacity": HERE / "grpo31-original-K6-native-M2-prep-resume-20261011-capacity-v1.json",
    "hardware": ROOT / "benchmarks/training_perf/references.json",
}


def main():
    os.sched_setaffinity(0, {43})
    resource.setrlimit(resource.RLIMIT_AS, (2 << 30, 2 << 30))
    data = {name: json.loads(path.read_bytes()) for name, path in FILES.items()}
    geom, cap, refs = (data[name] for name in ("geometry", "capacity", "hardware"))
    model = geom["model"]
    fixed = geom["per_decode_step_M1"]
    w4_bytes = fixed["transformer_linear_W4_scale_bytes"]
    head_bytes = fixed["unquantized_tied_head_bytes"]
    weight_bytes = w4_bytes + head_bytes
    # One multiply-add = 2 useful FLOPs; W4 includes BF16 scale per32 weights.
    weight_storage_per_scalar = Fraction(1, 2) + Fraction(2, model["W4_group_size"])
    linear_flops = 2 * Fraction(w4_bytes, 1) / weight_storage_per_scalar + head_bytes
    assert linear_flops.denominator == 1
    assert weight_bytes == 19354288128
    hardware = [(name, spec["vram_gb_s"] * 1e9, spec["dense_bf16_fp32_acc_tflops"] * 1e12)
                for name, spec in refs["gpus"].items()]
    hardware += [("All six aggregate bandwidth only, no executable TP6 claim",
                  sum(refs["gpus"][name]["vram_gb_s"] * 1e9 for name in refs["installed"]["training_gpu_models"]),
                  sum(refs["gpus"][name]["dense_bf16_fp32_acc_tflops"] * 1e12 for name in refs["installed"]["training_gpu_models"]))]
    cases = []
    for sequence in (2626, 32768):
        kv_bytes = attention_flops = 0
        for layer in geom["operations"]:
            keys = min(sequence, layer["effective_keys"])
            kv_bytes += layer["layers"] * 2 * layer["KV_heads"] * layer["D"] * 2 * keys
            attention_flops += layer["layers"] * 4 * layer["Q_heads"] * layer["D"] * keys
        useful = int(linear_flops) + attention_flops
        if sequence == 32768:
            assert kv_bytes == fixed["minimum_useful_KV_read_bytes_at32k"] == 3523215360
            assert useful == 84764786688
        for shared_fraction in (Fraction(0), Fraction(1, 2), Fraction(1)):
            for batch in (1, 2, 6, 8, 16):
                # Sharing means proven identical physical prefix cells, loaded once;
                # identical token text or a common backing allocation is insufficient.
                loaded_kv = kv_bytes * (shared_fraction + (1 - shared_fraction) * batch)
                streamed = weight_bytes + loaded_kv
                intensity = float(Fraction(batch * useful, streamed))
                bounds = [{"hardware": name, "nominal_ideal_stream_ms": float(streamed) / bandwidth * 1000,
                           "nominal_conditional_MFU_pct": min(100, 100 * intensity * bandwidth / peak)}
                          for name, bandwidth, peak in hardware]
                cases.append({"sequence_tokens": sequence, "scheduled_rows": batch,
                              "proven_shared_KV_read_fraction": float(shared_fraction),
                              "useful_dense_equivalent_flops": batch * useful,
                              "logical_weight_bytes_once": weight_bytes,
                              "logical_KV_read_bytes_if_loaded_once": int(loaded_kv),
                              "FLOPs_per_streamed_byte": intensity, "conditional_rooflines": bounds})
    pool = cap["native_KV_pool_bytes"]
    per_request = cap["source_layout_cases"]["uniform_page"]["per_request_bound_bytes"]
    assert per_request == 4375183360 and pool == 4831838208
    print(json.dumps({"schema": "baseline32k_mirage_conditional_decode_roofline_v1",
                      "status": "SOURCE_DERIVED_NOT_MEASURED_HARDWARE_LIMIT",
                      "source_pins": {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
                                      for path in FILES.values()},
                      "linear_head_useful_flops_per_output_token": int(linear_flops),
                      "full32k_attention_useful_flops_per_output_token": 23152558080,
                      "cases": cases,
                      "capacity": {"native_pool_bytes": pool, "source_grouped_full32k_KV_bytes_per_request": per_request,
                                   "unshared_full32k_requests_fitting_existing_pool": pool // per_request,
                                   "two_full32k_requests_required_bytes": 2 * per_request,
                                   "two_full32k_requests_fit_existing_pool": 2 * per_request <= pool,
                                   "actual_prefix_sharing_and_free_pages": "unknown",
                                   "model_graph_workspace_and_TP2_fit": "requires fresh runtime witnesses"},
                      "assumptions": ["All logical matrix weights stream exactly once per batch from DRAM, BF16 head unchanged",
                                      "KV cells stream once; shared fraction requires equal physical cells and an actual shared-load kernel or cache reuse",
                                      "Ideal nominal bandwidth, no launch, dequantization, reduction, graph, CPU, communication or power cost",
                                      "Useful work counts dense linear and attention QK/AV; excludes extra fusion/recomputation work and small pointwise costs",
                                      "All-six aggregate is an optimistic resource envelope; native Gemma4 heads do not permit ordinary TP6",
                                      "No current MFU, power, measured DRAM utilization, speedup or quality qualification is inferred"],
                      "qualification": "Cache/prefix reuse, KV precision/layout, real batch occupancy and measured bytes can change these conditional bounds",
                      "cpu_affinity": [43], "GPU_work": False}, indent=2))


if __name__ == "__main__":
    main()
