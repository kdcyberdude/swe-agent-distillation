"""CPU storage comparison for the new q/v and q-norm chunking candidate."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from unittest.mock import patch
import weakref

ROOT = Path(__file__).resolve().parents[2]


def audit():
    import torch
    from torch.utils._python_dispatch import TorchDispatchMode
    import qat_chunked_qv_policy_v1 as candidate
    from qat_lora_projection_memory_cpu_v1 import audit as baseline_audit

    baseline = baseline_audit()
    torch.manual_seed(2026093033)
    policy = candidate.make_chunked_qv_policy(ROOT / "models/gemma-4-31b-it-qat-w4a16-ct")
    full = next(layer.self_attn for layer in policy.text_model.layers if layer.self_attn.sliding_window is None)
    # The actual nested LoRALinear class is available on an unchanged meta policy.
    from qat_tiled_policy_v1 import make_tiled_policy
    original_policy = make_tiled_policy(ROOT / "models/gemma-4-31b-it-qat-w4a16-ct")
    original_full = next(layer.self_attn for layer in original_policy.text_model.layers
                         if layer.self_attn.sliding_window is None)
    projection = type(original_full.q_proj)(torch.nn.Linear(16, 32, bias=False))
    projection.base_layer.to(dtype=torch.bfloat16)
    normalization = type(original_full.q_norm)(8, eps=original_full.q_norm.eps).to(dtype=torch.bfloat16)
    normalization.weight.requires_grad_(False)
    inputs = torch.randn(1, 65, 16, dtype=torch.bfloat16)
    queries = torch.randn(1, 65, 4, 8, dtype=torch.bfloat16)

    def observe(module, values):
        initial = {t.untyped_storage()._cdata for t in (values, *module.parameters())}

        class Ledger(TorchDispatchMode):
            def __init__(self):
                super().__init__()
                self.references, self.events = [], []

            def __torch_dispatch__(self, function, types, args=(), kwargs=None):
                result = function(*args, **(kwargs or {}))
                outputs = result if isinstance(result, (tuple, list)) else (result,)
                self.references.extend(weakref.ref(t) for t in outputs if isinstance(t, torch.Tensor))
                alive = {}
                for reference in self.references:
                    tensor = reference()
                    if tensor is not None:
                        storage = tensor.untyped_storage()
                        if storage._cdata not in initial:
                            alive[storage._cdata] = {"bytes": storage.nbytes(),
                                "shape": list(tensor.shape), "dtype": str(tensor.dtype)}
                self.events.append({"operator": str(function),
                    "live_transient_bytes": sum(s["bytes"] for s in alive.values()),
                    "storages": list(alive.values())})
                return result

        ledger = Ledger()
        with torch.no_grad(), ledger:
            output = module(values)
        return {"input_shape": list(values.shape), "output_shape": list(output.shape),
            "input_bytes_excluded_from_transient": values.untyped_storage().nbytes(),
            "peak_event": max(ledger.events, key=lambda e: e["live_transient_bytes"]),
            "operator_events": ledger.events}

    with patch.object(candidate, "TOKEN_CHUNK", 16):
        observations = {
            "original_projection": observe(projection, inputs),
            "chunked_projection": observe(candidate.ChunkedLoRA(projection), inputs),
            "original_q_norm": observe(normalization, queries),
            "chunked_q_norm": observe(candidate.ChunkedQNorm(normalization), queries)}
    assert observations["original_projection"]["peak_event"]["live_transient_bytes"] == 65 * 32 * 10
    for key in ("chunked_projection", "chunked_q_norm"):
        assert observations[key]["peak_event"]["operator"] == "aten.cat.default"
        assert observations[key]["peak_event"]["live_transient_bytes"] == 65 * 32 * 4
    assert not torch.cuda.is_initialized() and all(p.is_meta for p in policy.parameters())

    output_features = full.q_proj.base_layer.out_features
    head_dim = full.head_dim
    heads = output_features // head_dim
    rows = []
    for old in baseline["conditional_bounds"]:
        length = old["sequence_length"]
        elements = length * output_features
        projection_transient = max(4 * elements,
            (2 * length + 8 * candidate.TOKEN_CHUNK) * output_features)
        norm_transient = max(4 * elements,
            (2 * length + 6 * candidate.TOKEN_CHUNK) * output_features
            + 4 * candidate.TOKEN_CHUNK * heads + 4 * head_dim)
        query_input = elements * 2
        # Whole-query BF16 input remains live outside q_norm. Its own input
        # hidden states and resident base are counted separately in both phases.
        bases = old["optimistic_resident_base_bytes_by_rank"]
        hidden = old["projection_input_bf16_bytes"]
        rows.append({"sequence_length": length, "projection_transient_bytes": projection_transient,
            "q_norm_transient_bytes": norm_transient, "q_norm_input_bf16_bytes": query_input,
            "projection_phase_lower_bound_gib_by_rank": [(b + hidden + projection_transient) / 1024**3 for b in bases],
            "q_norm_phase_lower_bound_gib_by_rank": [(b + hidden + query_input + norm_transient) / 1024**3 for b in bases],
            "original_q_norm_transient_estimate_bytes": 8 * elements + 4 * length * heads,
            "fit_proven": False})
    sources = [Path(__file__), ROOT / "grpo_workstation_lab/adapters/qat_chunked_qv_policy_v1.py",
        ROOT / "grpo_workstation_lab/adapters/qat_tiled_policy_v1.py",
        ROOT / "grpo_workstation_lab/adapters/qat_lora_projection_memory_cpu_v1.py",
        ROOT / "benchmarks/resum_training.py",
        ROOT / "benchmarks/.venv/lib/python3.12/site-packages/transformers/models/gemma4/modeling_gemma4.py"]
    return {"schema_version": 1, "status": "cpu_comparison_and_conditional_bounds_no_gpu",
        "observed_utc": datetime.now(timezone.utc).isoformat(), "seed": 2026093033,
        "source_sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
        "environment": {"torch": torch.__version__, "torch_git": torch.version.git_version,
                        "cuda_initialized": torch.cuda.is_initialized()},
        "synthetic_witness_token_chunk": 16, "candidate_token_chunk": candidate.TOKEN_CHUNK,
        "observations": observations, "baseline_cpu_reaudit": baseline,
        "conditional_phase_bounds": rows,
        "real_meta_configuration": {
            "q_lora_modules": sum(isinstance(l.self_attn.q_proj, candidate.ChunkedLoRA) for l in policy.text_model.layers),
            "v_lora_modules": sum(isinstance(l.self_attn.v_proj, candidate.ChunkedLoRA) for l in policy.text_model.layers),
            "q_norm_modules": sum(isinstance(l.self_attn.q_norm, candidate.ChunkedQNorm) for l in policy.text_model.layers),
            "rank": 32, "alpha": 64, "global_q_out_features": output_features,
            "global_head_dim": head_dim, "all_parameters_meta": True},
        "limitations": ["CPU no-grad live storage observation, not CUDA/model/backward peak measurement.",
            "Phase estimates retain the baseline's resident six-rank BF16/FP32/no-offload assumptions and omit other costs.",
            "Cat doubles retained BF16 chunk outputs; full-query BF16 outputs still exist.",
            "The unchanged rotary, output/MLP projections, saved activations, FSDP all-gathers, backward and workspaces need measurement or separate qualification.",
            "Changed projection GEMM shapes may alter numerical policy scores; the original natural-policy gate remains mandatory.",
            "Lower bounds below the reserve budget do not prove the full model fits or admit a GPU run."]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    report = audit()
    path = ROOT / "grpo_workstation_lab/experiments/QATCHUNKEDQVMEMORYCPU1.json"
    if args.write:
        with path.open("x") as stream:
            json.dump(report, stream, indent=2, sort_keys=True)
            stream.write("\n")
    print(json.dumps({"path": str(path) if args.write else None,
        "cpu_peaks": {name: row["peak_event"]["live_transient_bytes"]
                      for name, row in report["observations"].items()},
        "conditional_phase_bounds": report["conditional_phase_bounds"]}, indent=2))


if __name__ == "__main__":
    main()
