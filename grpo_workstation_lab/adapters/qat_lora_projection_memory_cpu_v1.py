"""CPU storage witness and conditional eager-LoRA memory bound; no real weights."""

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
    from qat_tiled_policy_v1 import make_tiled_policy

    if torch.cuda.is_initialized():
        raise RuntimeError("CPU witness requires uninitialized CUDA")
    torch.set_num_threads(2)
    torch.manual_seed(2026093032)
    policy = make_tiled_policy(ROOT / "models/gemma-4-31b-it-qat-w4a16-ct")
    assert all(p.is_meta for p in policy.parameters())
    layer_index = next(i for i, layer in enumerate(policy.text_model.layers)
                       if layer.self_attn.sliding_window is None)
    real_projection = policy.text_model.layers[layer_index].self_attn.q_proj
    # Reuse the actual factory's LoRALinear class/closure, with only synthetic
    # small CPU weights. No real checkpoint tensor is materialized.
    projection = type(real_projection)(torch.nn.Linear(16, 32, bias=False))
    projection.base_layer.to(dtype=torch.bfloat16)
    inputs = torch.randn(1, 65, 16, dtype=torch.bfloat16)
    baseline_storages = {t.untyped_storage()._cdata for t in (inputs, *projection.parameters())}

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
                    if storage._cdata not in baseline_storages:
                        alive[storage._cdata] = {"bytes": storage.nbytes(),
                            "shape": list(tensor.shape), "dtype": str(tensor.dtype)}
            self.events.append({"operator": str(function),
                "live_transient_bytes": sum(s["bytes"] for s in alive.values()),
                "storages": list(alive.values())})
            return result

    ledger = Ledger()
    with torch.no_grad(), ledger:
        output = projection(inputs)
    addition = next(e for e in ledger.events if e["operator"] == "aten.add.Tensor")
    # One FP32 delta plus BF16 base, converted delta and addition output.
    expected_sizes = [65 * 32 * width for width in (4, 2, 2, 2)]
    assert sorted(s["bytes"] for s in addition["storages"]) == sorted(expected_sizes)
    assert addition["live_transient_bytes"] == 65 * 32 * 10
    assert output.shape == (1, 65, 32) and output.dtype == torch.bfloat16
    assert not torch.cuda.is_initialized()

    frozen_elements = sum(p.numel() for p in policy.parameters() if not p.requires_grad)
    tied_elements = policy.text_model.embed_tokens.weight.numel()
    # Same installed Shard(0) geometry as the existing six-rank loader. Exclude
    # padding, buffers and all-gathers; the ignored tied embedding stays replicated.
    base_bytes = []
    embedding = policy.text_model.embed_tokens.weight
    for rank in range(6):
        elements = embedding.numel()
        for parameter in policy.parameters():
            if parameter.requires_grad or parameter is embedding:
                continue
            if parameter.ndim == 0:
                elements += parameter.numel()
            else:
                local_rows, _ = Shard(0)._local_shard_size_and_offset(parameter.shape[0], 6, rank)
                elements += local_rows * (parameter.numel() // parameter.shape[0])
        base_bytes.append(elements * 2)
    hardware_path = ROOT / "grpo_workstation_lab/inventory/hardware.json"
    hardware = json.loads(hardware_path.read_text())
    reserve_bytes = 2 * 1024**3
    rows = []
    for length in (32768, 65536):
        transient = length * real_projection.base_layer.out_features * 10
        hidden = length * real_projection.base_layer.in_features * 2
        bounds = [value + transient + hidden for value in base_bytes]
        rows.append({"sequence_length": length, "projection_transient_bytes": transient,
            "projection_input_bf16_bytes": hidden, "optimistic_resident_base_bytes_by_rank": base_bytes,
            "lower_bound_gib_by_rank": [value / 1024**3 for value in bounds],
            "selected_4090_budgets": [{"index": g["index"], "uuid": g["uuid"],
                "capacity_mib": g["memory_total_mib"], "required_reserve_gib": 2,
                "budget_gib": g["memory_total_mib"] / 1024 - 2,
                "bound_gib": bounds[g["index"]] / 1024**3,
                "bound_exceeds_budget": bounds[g["index"]] > g["memory_total_mib"] * 1024**2 - reserve_bytes}
                for g in hardware["gpus"] if g["index"] in (2, 3, 4)]})
    sources = [Path(__file__), ROOT / "grpo_workstation_lab/adapters/qat_tiled_policy_v1.py",
        ROOT / "benchmarks/resum_training.py", ROOT / "grpo_workstation_lab/adapters/qat_train.py",
        ROOT / "models/gemma-4-31b-it-qat-w4a16-ct/config.json", hardware_path]
    return {"schema_version": 1, "status": "cpu_observation_and_conditional_bound_no_gpu",
        "observed_utc": datetime.now(timezone.utc).isoformat(), "seed": 2026093032,
        "source_sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
        "environment": {"torch": torch.__version__, "cuda_initialized": torch.cuda.is_initialized()},
        "synthetic_cpu_witness": {"input_shape": [1, 65, 16], "output_shape": [1, 65, 32],
            "base_dtype": "bfloat16", "lora_dtype": "float32", "rank": 32, "scaling": projection.scaling,
            "autograd_enabled": False, "addition_event": addition, "all_operator_events": ledger.events},
        "real_checkpoint_meta_geometry": {"full_layer_index": layer_index,
            "q_projection_in_features": real_projection.base_layer.in_features,
            "q_projection_out_features": real_projection.base_layer.out_features,
            "frozen_base_elements": frozen_elements, "replicated_tied_embedding_elements": tied_elements,
            "trainable_lora_elements": sum(p.numel() for p in policy.parameters() if p.requires_grad)},
        "conditional_bounds": rows,
        "assumptions": ["Unchanged eager LoRALinear operator sequence; no compile/fusion or projection tiling.",
            "Six-rank resident BF16 base with replicated tied embedding and FP32 LoRA; no parameter offload.",
            "BF16 full-sequence projection input/output, batch size one and the actual full-attention q geometry.",
            "The CPU storage lifetimes support the operator-layout estimate; CUDA model peak is not measured."],
        "omitted_costs": ["LoRA shards, optimizer state, per-tensor shard padding, current-layer all-gathers, "
            "prefetch, other model activations, attention masks/kernels, backward, CUDA workspaces and allocator overhead."],
        "conclusion": "At 65536, unchanged eager full-sequence q LoRA already exceeds the selected 4090 budget with its required 2 GiB reserve under these assumptions. Attention tiling alone does not qualify that full-model training path. The 32768 bound does not establish fit or failure. Projection tiling, offload, other distribution or fusion require separate qualification; no universal hardware impossibility or CUDA OOM is claimed."}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    report = audit()
    path = ROOT / "grpo_workstation_lab/experiments/QATLORAPROJECTIONMEMORYCPU1.json"
    if args.write:
        with path.open("x") as stream:
            json.dump(report, stream, indent=2, sort_keys=True)
            stream.write("\n")
    print(json.dumps({"path": str(path) if args.write else None,
        "conditional_bounds": report["conditional_bounds"]}, indent=2))


if __name__ == "__main__":
    main()
