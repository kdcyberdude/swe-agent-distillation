"""Synthetic CPU MLP storage lifetimes through actual checkpoint recomputation."""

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
    from torch.utils.checkpoint import checkpoint
    from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig
    from transformers.models.gemma4.modeling_gemma4 import Gemma4TextMLP
    import qat_chunked_activations_policy_v1 as candidate
    import qat_full_update as updater

    assert not torch.cuda.is_initialized()
    torch.set_num_threads(2)
    torch.manual_seed(2026093037)
    prior_path = ROOT / "grpo_workstation_lab/reports/qat_checkpoint_storage_cpu_v1.json"
    prior = json.loads(prior_path.read_text())
    for rel, digest in prior["source_sha256"].items():
        assert hashlib.sha256((ROOT / rel).read_bytes()).hexdigest() == digest, rel
    config = Gemma4TextConfig(hidden_size=16, intermediate_size=64,
        num_hidden_layers=2, num_kv_shared_layers=0, hidden_activation="gelu_pytorch_tanh")
    original = Gemma4TextMLP(config, 0).to(dtype=torch.bfloat16).requires_grad_(False)
    mlp = candidate.ChunkedMLP(original)
    witnesses = []
    for length in (65, 129):
        source = torch.randn(1, length, 16, dtype=torch.bfloat16)
        upstream = torch.randn_like(source)
        for chunk in (16, 32):
            for mode in ("no_grad", "gpu", "cpu"):
                inputs = source.detach().clone().requires_grad_(mode != "no_grad")
                excluded = {t.untyped_storage()._cdata for t in (inputs, upstream, *mlp.parameters())}

                class Ledger(TorchDispatchMode):
                    def __init__(self):
                        super().__init__()
                        self.refs, self.events = [], []
                        self.phase = "forward"

                    def __torch_dispatch__(self, operation, types, args=(), kwargs=None):
                        result = operation(*args, **(kwargs or {}))
                        outputs = result if isinstance(result, (tuple, list)) else (result,)
                        self.refs.extend(weakref.ref(t) for t in outputs if isinstance(t, torch.Tensor))
                        alive = {}
                        for ref in self.refs:
                            tensor = ref()
                            if tensor is not None:
                                storage = tensor.untyped_storage()
                                if storage._cdata not in excluded:
                                    alive[storage._cdata] = {"bytes": storage.nbytes(),
                                        "shape": list(tensor.shape), "dtype": str(tensor.dtype)}
                        self.events.append({"operator": str(operation), "phase": self.phase,
                            "live_noninput_nonparameter_bytes": sum(x["bytes"] for x in alive.values()),
                            "storages": list(alive.values())})
                        return result

                ledger = Ledger()
                hook_calls = []
                recompute_calls = []
                context = updater.activation_storage_context("gpu" if mode == "no_grad" else mode)
                if mode == "cpu":
                    pack, unpack = context.pack_hook, context.unpack_hook

                    def observe_pack(tensor):
                        hook_calls.append({"phase": ledger.phase, "shape": list(tensor.shape)})
                        return pack(tensor)

                    context.pack_hook = observe_pack

                def enter(module, args):
                    if ledger.phase == "backward":
                        ledger.phase = "recompute"
                        recompute_calls.append(True)

                def leave(module, args, result):
                    if ledger.phase == "recompute":
                        ledger.phase = "backward"

                before = mlp.register_forward_pre_hook(enter)
                after = mlp.register_forward_hook(leave, always_call=True)
                try:
                    with patch.object(candidate, "TOKEN_CHUNK", chunk), ledger:
                        if mode == "no_grad":
                            with torch.no_grad():
                                output = mlp(inputs)
                        else:
                            with context:
                                output = checkpoint(mlp, inputs, use_reentrant=False)
                            ledger.phase = "backward"
                            output.backward(upstream)
                    assert output.shape == inputs.shape and torch.isfinite(output).all()
                    if mode != "no_grad":
                        assert len(recompute_calls) == 1
                        assert inputs.grad is not None and torch.isfinite(inputs.grad).all()
                        assert bool(inputs.grad.abs().max() > 0)
                    assert all(p.grad is None for p in mlp.parameters())
                    if mode == "cpu":
                        assert hook_calls and all(x["phase"] == "forward" for x in hook_calls)
                    peaks = {phase: max((x for x in ledger.events if x["phase"] == phase),
                        key=lambda x: x["live_noninput_nonparameter_bytes"], default=None)
                        for phase in ("forward", "recompute", "backward")}
                    witnesses.append({"length": length, "chunk": chunk, "mode": mode,
                        "peak_events": peaks, "operator_events": ledger.events,
                        "cpu_offload_pack_calls": hook_calls, "recompute_calls": len(recompute_calls),
                        "finite_nonzero_input_gradient": mode != "no_grad",
                        "frozen_parameter_gradients_absent": True})
                finally:
                    before.remove()
                    after.remove()
    assert not torch.cuda.is_initialized()
    sources = dict(prior["source_sha256"])
    sources[str(Path(__file__).relative_to(ROOT))] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    sources[str(prior_path.relative_to(ROOT))] = hashlib.sha256(prior_path.read_bytes()).hexdigest()
    return {"schema_version": 1, "status": "cpu_checkpointed_mlp_storage_witness_no_gpu",
        "observed_utc": datetime.now(timezone.utc).isoformat(), "seed": 2026093037,
        "environment": {"torch": torch.__version__, "torch_git": torch.version.git_version,
            "cuda_initialized": False}, "real_checkpoint_values_loaded": False,
        "synthetic_geometry": {"hidden": 16, "intermediate": 64, "base_dtype": "bfloat16"},
        "candidate_chunk": candidate.TOKEN_CHUNK, "witnesses": witnesses, "source_sha256": sources,
        "limitations": ["Isolated original MLP and actual nested storage/checkpoint mechanics with synthetic BF16 CPU tensors; no real policy, CUDA or FSDP.",
            "Weak tensor references observe operator-visible storages, not allocator peaks; native-only allocations may be omitted.",
            "CPU save_on_cpu returns the existing CPU storage; no actual GPU-to-host release or transfer cost is measured.",
            "The storage context exits before backward as in the actual updater. Other checkpoint layouts or an extended context require separate assessment.",
            "No target-length GPU fit, policy numerical acceptance, optimizer update or hardware-wide infeasibility follows."]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    report = audit()
    path = ROOT / "grpo_workstation_lab/experiments/QATCHUNKEDMLPBACKWARDMEMORYCPU1.json"
    if args.write:
        with path.open("x") as stream:
            json.dump(report, stream, indent=2, sort_keys=True)
            stream.write("\n")
    print(json.dumps({"path": str(path) if args.write else None,
        "peaks": [{"length": w["length"], "chunk": w["chunk"], "mode": w["mode"],
            "bytes_by_phase": {k: v["live_noninput_nonparameter_bytes"] if v else None
                for k, v in w["peak_events"].items()}, "cpu_pack_phases": [x["phase"]
                for x in w["cpu_offload_pack_calls"]]} for w in report["witnesses"]]}))
