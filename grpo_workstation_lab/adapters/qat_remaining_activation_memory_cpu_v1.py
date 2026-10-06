"""CPU eager MLP/RoPE storage witnesses and conditional target-length bounds."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import weakref

ROOT = Path(__file__).resolve().parents[2]


def audit():
    import torch
    from torch.distributed.tensor.placement_types import Shard
    from torch.utils._python_dispatch import TorchDispatchMode
    from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig
    from transformers.models.gemma4.modeling_gemma4 import apply_rotary_pos_emb
    from qat_chunked_qv_policy_v1 import make_chunked_qv_policy

    assert not torch.cuda.is_initialized()
    torch.set_num_threads(2)
    torch.manual_seed(2026093034)
    policy = make_chunked_qv_policy(ROOT / "models/gemma-4-31b-it-qat-w4a16-ct")
    full_index = next(i for i, l in enumerate(policy.text_model.layers)
                      if l.self_attn.sliding_window is None)
    full = policy.text_model.layers[full_index]
    hidden, intermediate = full.mlp.hidden_size, full.mlp.intermediate_size
    query_width = full.self_attn.q_proj.base_layer.out_features
    config = Gemma4TextConfig(hidden_size=16, intermediate_size=64,
        num_hidden_layers=2, num_kv_shared_layers=0,
        hidden_activation=policy.config.hidden_activation)
    mlp = type(full.mlp)(config, 0).to(dtype=torch.bfloat16).requires_grad_(False)

    def observe(function, inputs, parameters=()):
        excluded = {t.untyped_storage()._cdata for t in (*inputs, *parameters)}

        class Ledger(TorchDispatchMode):
            def __init__(self):
                super().__init__()
                self.references, self.events = [], []

            def __torch_dispatch__(self, operation, types, args=(), kwargs=None):
                result = operation(*args, **(kwargs or {}))
                outputs = result if isinstance(result, (tuple, list)) else (result,)
                self.references.extend(weakref.ref(t) for t in outputs if isinstance(t, torch.Tensor))
                alive = {}
                for reference in self.references:
                    tensor = reference()
                    if tensor is not None:
                        storage = tensor.untyped_storage()
                        if storage._cdata not in excluded:
                            alive[storage._cdata] = {"bytes": storage.nbytes(),
                                "shape": list(tensor.shape), "dtype": str(tensor.dtype)}
                self.events.append({"operator": str(operation),
                    "live_transient_bytes": sum(v["bytes"] for v in alive.values()),
                    "storages": list(alive.values())})
                return result

        ledger = Ledger()
        with torch.no_grad(), ledger:
            output = function(*inputs)
        return {"input_shapes": [list(t.shape) for t in inputs],
            "output_shape": list(output.shape), "output_finite": bool(torch.isfinite(output).all()),
            "peak_event": max(ledger.events, key=lambda e: e["live_transient_bytes"]),
            "operator_events": ledger.events}

    witnesses = []
    for length in (65, 129):
        x = torch.randn(1, length, 16, dtype=torch.bfloat16)
        q = torch.randn(1, length, 4, 8, dtype=torch.bfloat16)
        cos, sin = [torch.randn(1, length, 8, dtype=torch.bfloat16) for _ in range(2)]
        m = observe(mlp, (x,), tuple(mlp.parameters()))
        rotary = observe(lambda *args: apply_rotary_pos_emb(*args, unsqueeze_dim=2), (q, cos, sin))
        assert m["peak_event"]["live_transient_bytes"] == length * 64 * 6
        assert rotary["peak_event"]["live_transient_bytes"] == q.numel() * 6
        witnesses.append({"length": length, "mlp": m, "query_rotary": rotary})

    prior_path = ROOT / "grpo_workstation_lab/experiments/QATCHUNKEDQVMEMORYCPU2.json"
    prior = json.loads(prior_path.read_text())
    for rel, digest in prior["source_sha256"].items():
        assert hashlib.sha256((ROOT / rel).read_bytes()).hexdigest() == digest, rel
    bases = prior["baseline_cpu_reaudit"]["conditional_bounds"][0]["optimistic_resident_base_bytes_by_rank"]
    # The loader fully_shard()s each complete decoder layer. Replacing its
    # local BF16 shard by full parameters is an optimistic gather increment;
    # it is not a measured all-gather allocation or prefetch peak.
    layer_base = [p for p in full.parameters() if not p.requires_grad]
    layer_bytes = sum(p.numel() for p in layer_base) * 2
    local_bytes = []
    for rank in range(6):
        elements = 0
        for p in layer_base:
            if p.ndim == 0:
                elements += p.numel()
            else:
                local_rows, _ = Shard(0)._local_shard_size_and_offset(p.shape[0], 6, rank)
                elements += local_rows * (p.numel() // p.shape[0])
        local_bytes.append(elements * 2)
    bounds = []
    for length in (32768, 65536):
        hidden_bytes = length * hidden * 2
        query_bytes = length * query_width * 2
        phases = {"mlp": length * intermediate * 6,
                  "query_rotary": query_bytes + length * query_width * 6}
        for name, transient_and_query in phases.items():
            partial = [b + 2 * hidden_bytes + transient_and_query for b in bases]
            gathered = [v + layer_bytes - shard for v, shard in zip(partial, local_bytes)]
            bounds.append({"length": length, "phase": name,
                "two_hidden_bf16_arrays_bytes": 2 * hidden_bytes,
                "phase_transient_and_query_input_bytes": transient_and_query,
                "partial_lower_bound_gib_by_rank": [v / 1024**3 for v in partial],
                "with_optimistic_current_layer_gather_gib_by_rank": [v / 1024**3 for v in gathered],
                "fit_proven": False})
    import transformers.models.gemma4.modeling_gemma4 as installed
    sources = [Path(__file__), Path(installed.__file__),
        ROOT / "grpo_workstation_lab/adapters/qat_chunked_qv_policy_v1.py",
        ROOT / "grpo_workstation_lab/adapters/qat_train.py",
        ROOT / "models/gemma-4-31b-it-qat-w4a16-ct/config.json", prior_path]
    assert not torch.cuda.is_initialized() and all(p.is_meta for p in policy.parameters())
    return {"schema_version": 1, "observed_utc": datetime.now(timezone.utc).isoformat(),
        "status": "cpu_storage_witness_and_conditional_bounds_no_gpu",
        "seed": 2026093034, "environment": {"torch": torch.__version__, "torch_git": torch.version.git_version,
            "cuda_initialized": False}, "real_checkpoint_values_loaded": False,
        "real_geometry": {"hidden": hidden, "intermediate": intermediate, "query_width": query_width,
            "full_layer_index": full_index, "current_layer_frozen_bf16_bytes": layer_bytes,
            "current_layer_local_frozen_bf16_bytes_by_rank": local_bytes, "all_parameters_meta": True},
        "witnesses": witnesses, "conditional_phase_bounds": bounds,
        "source_sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
        "limitations": ["Actual installed eager formulas with synthetic CPU BF16 tensors and no autograd; not CUDA peaks.",
            "Two hidden arrays represent current input and decoder residual; other model arrays are omitted.",
            "Gather adjustment assumes the current layer replaces its local shard; extra gather buffers, prefetch, adapters, optimizer, saved tensors, backward and workspaces are omitted.",
            "Existing q/v and q-norm chunks do not alter these MLP/RoPE formulas.",
            "These phase bounds cannot prove full-model fit or establish a universal hardware limit."]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    report = audit()
    path = ROOT / "grpo_workstation_lab/experiments/QATREMAININGACTIVATIONMEMORYCPU1.json"
    if args.write:
        with path.open("x") as stream:
            json.dump(report, stream, indent=2, sort_keys=True)
            stream.write("\n")
    print(json.dumps({"path": str(path) if args.write else None,
        "bounds": report["conditional_phase_bounds"], "geometry": report["real_geometry"]}))
