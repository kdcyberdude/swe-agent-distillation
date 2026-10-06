"""CPU storage comparison for chunked MLP and isolated sequence rotary."""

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
    from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig
    from transformers.models.gemma4.modeling_gemma4 import Gemma4TextMLP
    import qat_chunked_activations_policy_v1 as candidate

    baseline_path = ROOT / "grpo_workstation_lab/experiments/QATREMAININGACTIVATIONMEMORYCPU1.json"
    baseline = json.loads(baseline_path.read_text())
    for rel, digest in baseline["source_sha256"].items():
        assert hashlib.sha256((ROOT / rel).read_bytes()).hexdigest() == digest, rel
    assert not torch.cuda.is_initialized()
    torch.set_num_threads(2)
    torch.manual_seed(2026093035)
    config = Gemma4TextConfig(hidden_size=16, intermediate_size=64,
        num_hidden_layers=2, num_kv_shared_layers=0, hidden_activation="gelu_pytorch_tanh")
    mlp = candidate.ChunkedMLP(Gemma4TextMLP(config, 0).to(dtype=torch.bfloat16).requires_grad_(False))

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
        return {"input_shapes": [list(t.shape) for t in inputs], "output_shape": list(output.shape),
            "peak_event": max(ledger.events, key=lambda e: e["live_transient_bytes"]),
            "operator_events": ledger.events}

    witnesses = []
    with patch.object(candidate, "TOKEN_CHUNK", 16):
        for length in (65, 129):
            x = torch.randn(1, length, 16, dtype=torch.bfloat16)
            q = torch.randn(1, length, 4, 8, dtype=torch.bfloat16)
            cos, sin = [torch.randn(1, length, 8, dtype=torch.bfloat16) for _ in range(2)]
            m = observe(mlp, (x,), tuple(mlp.parameters()))
            rotary = observe(lambda *args: candidate.chunked_rotary(*args, unsqueeze_dim=2), (q, cos, sin))
            # Last complete 16-token chunk is the MLP multiply peak; the tail
            # is only one token. Rotary's retained outputs peak at concatenation.
            assert m["peak_event"]["live_transient_bytes"] == (length - 17) * 16 * 2 + 16 * 64 * 6
            assert rotary["peak_event"]["live_transient_bytes"] == q.numel() * 4
            witnesses.append({"length": length, "mlp": m, "query_rotary": rotary})

    geometry = baseline["real_geometry"]
    rows = []
    for old in baseline["conditional_phase_bounds"]:
        length, name = old["length"], old["phase"]
        hidden, intermediate, query = geometry["hidden"], geometry["intermediate"], geometry["query_width"]
        if name == "mlp":
            transient = max(4 * length * hidden,
                2 * length * hidden + 6 * candidate.TOKEN_CHUNK * intermediate)
            original = length * intermediate * 6
        else:
            # Whole BF16 query input remains live outside the chunk helper.
            transient = 2 * length * query + max(4 * length * query,
                (2 * length + 4 * candidate.TOKEN_CHUNK) * query)
            original = 8 * length * query
        reduction = original - transient
        rows.append({"length": length, "phase": name,
            "new_phase_transient_and_query_input_bytes": transient,
            "old_phase_transient_and_query_input_bytes": original,
            "partial_lower_bound_gib_by_rank": [v - reduction / 1024**3 for v in old["partial_lower_bound_gib_by_rank"]],
            "with_optimistic_current_layer_gather_gib_by_rank": [v - reduction / 1024**3
                for v in old["with_optimistic_current_layer_gather_gib_by_rank"]],
            "fit_proven": False})
    assert not torch.cuda.is_initialized()
    paths = [Path(__file__), ROOT / "grpo_workstation_lab/adapters/qat_chunked_activations_policy_v1.py", baseline_path]
    return {"schema_version": 1, "observed_utc": datetime.now(timezone.utc).isoformat(),
        "status": "cpu_comparison_and_conditional_bounds_no_gpu", "seed": 2026093035,
        "synthetic_chunk": 16, "candidate_chunk": candidate.TOKEN_CHUNK,
        "environment": {"torch": torch.__version__, "torch_git": torch.version.git_version, "cuda_initialized": False},
        "witnesses": witnesses, "conditional_phase_bounds": rows,
        "baseline_record": str(baseline_path.relative_to(ROOT)),
        "source_sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
        "limitations": ["Synthetic CPU no-autograd storage observation, not CUDA/model/backward measurement.",
            "Retains baseline optimistic BF16 base/current-layer-gather and two-hidden-array assumptions.",
            "Concatenation retains full outputs; additional adapters, gather buffers, prefetch, activations, backward, saved tensors and workspaces are omitted.",
            "New function-local attention globals and changed MLP GEMM shapes need independent review and actual CUDA/FSDP/policy qualification.",
            "Bounds below budget establish neither fit nor a hardware-wide impossibility finding."]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    report = audit()
    path = ROOT / "grpo_workstation_lab/experiments/QATCHUNKEDACTIVATIONMEMORYCPU1.json"
    if args.write:
        with path.open("x") as stream:
            json.dump(report, stream, indent=2, sort_keys=True)
            stream.write("\n")
    print(json.dumps({"path": str(path) if args.write else None,
        "peaks": [{"length": w["length"], "mlp": w["mlp"]["peak_event"]["live_transient_bytes"],
            "rotary": w["query_rotary"]["peak_event"]["live_transient_bytes"]} for w in report["witnesses"]],
        "bounds": report["conditional_phase_bounds"]}))
