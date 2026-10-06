"""CPU storage witnesses for frozen q/v and q-norm chunks during backward."""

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
    from torch.utils.checkpoint import checkpoint
    from torch.utils._python_dispatch import TorchDispatchMode
    from transformers.models.gemma4.modeling_gemma4 import Gemma4RMSNorm
    import qat_chunked_qv_policy_v1 as candidate
    import qat_full_update as updater
    from qat_tiled_policy_v1 import make_tiled_policy

    assert not torch.cuda.is_initialized()
    torch.set_num_threads(2)
    torch.manual_seed(2026093038)
    prior_path = ROOT / "grpo_workstation_lab/reports/qat_recomputed_mlp_policy_v1_cpu_candidate.json"
    prior = json.loads(prior_path.read_text())
    for rel, digest in prior["source_sha256"].items():
        assert hashlib.sha256((ROOT / rel).read_bytes()).hexdigest() == digest, rel
    meta = make_tiled_policy(ROOT / "models/gemma-4-31b-it-qat-w4a16-ct")
    assert all(p.is_meta for p in meta.parameters())
    full = next(layer for layer in meta.text_model.layers if layer.self_attn.sliding_window is None)
    projection = type(full.self_attn.q_proj)(torch.nn.Linear(16, 32, bias=False))
    projection.base_layer.to(dtype=torch.bfloat16).requires_grad_(False)
    modules = {"qv_lora": candidate.ChunkedLoRA(projection),
        "q_norm": candidate.ChunkedQNorm(Gemma4RMSNorm(8, eps=meta.config.rms_norm_eps)
            .to(dtype=torch.bfloat16).requires_grad_(False))}
    witnesses = []
    for name, module in modules.items():
        for length in (65, 129):
            shape = (1, length, 16) if name == "qv_lora" else (1, length, 4, 8)
            source = torch.randn(shape, dtype=torch.bfloat16)
            output_shape = (1, length, 32) if name == "qv_lora" else shape
            upstream = torch.randn(output_shape, dtype=torch.bfloat16)
            for mode in ("no_grad", "gpu", "cpu"):
                module.zero_grad(set_to_none=True)
                inputs = source.detach().clone().requires_grad_(mode != "no_grad")
                excluded = {t.untyped_storage()._cdata for t in (inputs, upstream, *module.parameters())}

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
                hook_calls, recompute_calls = [], []
                context = updater.activation_storage_context("gpu" if mode == "no_grad" else mode)
                if mode == "cpu":
                    original_pack = context.pack_hook

                    def observe_pack(tensor):
                        hook_calls.append({"phase": ledger.phase, "shape": list(tensor.shape)})
                        return original_pack(tensor)

                    context.pack_hook = observe_pack

                def enter(mod, args):
                    if ledger.phase == "backward":
                        ledger.phase = "recompute"
                        recompute_calls.append(True)

                def leave(mod, args, result):
                    if ledger.phase == "recompute":
                        ledger.phase = "backward"

                before = module.register_forward_pre_hook(enter)
                after = module.register_forward_hook(leave, always_call=True)
                try:
                    with patch.object(candidate, "TOKEN_CHUNK", 16), ledger:
                        if mode == "no_grad":
                            with torch.no_grad():
                                output = module(inputs)
                        else:
                            with context:
                                output = checkpoint(module, inputs, use_reentrant=False)
                            ledger.phase = "backward"
                            output.backward(upstream)
                    assert output.shape == output_shape and torch.isfinite(output).all()
                    if mode != "no_grad":
                        assert len(recompute_calls) == 1
                        assert inputs.grad is not None and torch.isfinite(inputs.grad).all()
                        assert bool(inputs.grad.abs().max() > 0)
                        trainable = [p.grad for p in module.parameters() if p.requires_grad]
                        assert all(g is not None and torch.isfinite(g).all() for g in trainable)
                        if trainable:
                            assert any(bool(g.abs().max() > 0) for g in trainable)
                    assert all(p.grad is None for p in module.parameters() if not p.requires_grad)
                    if mode == "cpu":
                        assert hook_calls and all(x["phase"] == "forward" for x in hook_calls)
                    peaks = {phase: max((x for x in ledger.events if x["phase"] == phase),
                        key=lambda x: x["live_noninput_nonparameter_bytes"], default=None)
                        for phase in ("forward", "recompute", "backward")}
                    witnesses.append({"primitive": name, "length": length, "chunk": 16, "mode": mode,
                        "peak_events": peaks, "operator_events": ledger.events,
                        "cpu_offload_pack_calls": hook_calls, "recompute_calls": len(recompute_calls),
                        "finite_nonzero_input_gradient": mode != "no_grad",
                        "finite_nonzero_lora_gradient": name == "qv_lora" and mode != "no_grad",
                        "frozen_parameter_gradients_absent": True})
                finally:
                    before.remove()
                    after.remove()
    sources = dict(prior["source_sha256"])
    for path in (Path(__file__), prior_path):
        sources[str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
    assert not torch.cuda.is_initialized()
    return {"schema_version": 1, "status": "cpu_qv_qnorm_backward_storage_witness_no_gpu",
        "observed_utc": datetime.now(timezone.utc).isoformat(), "seed": 2026093038,
        "environment": {"torch": torch.__version__, "torch_git": torch.version.git_version,
            "cuda_initialized": False}, "real_checkpoint_values_loaded": False,
        "synthetic_geometry": {"hidden": 16, "query_width": 32, "query_heads": 4, "head_dim": 8,
            "lora_rank": 32, "lora_alpha": 64, "base_dtype": "bfloat16", "lora_dtype": "float32"},
        "real_meta_geometry": {"hidden": meta.config.hidden_size,
            "full_q_width": full.self_attn.q_proj.base_layer.out_features,
            "full_head_dim": full.self_attn.head_dim, "all_parameters_meta": True},
        "candidate_chunk": candidate.TOKEN_CHUNK, "witnesses": witnesses, "source_sha256": sources,
        "limitations": ["Synthetic isolated CPU original-function wrappers through installed nonreentrant checkpoints; no real checkpoint values or CUDA/FSDP/optimizer.",
            "Weak operator-visible tensor references may omit native-only storage; not allocator peaks.",
            "CPU save_on_cpu returns the same CPU storage and exits before backward as in the actual updater; no CUDA transfer/release measurement.",
            "LoRA parameter-gradient buffers are included when operator-visible; frozen parameter storages, inputs and upstream gradients are excluded.",
            "No target-length GPU fit/failure, full-policy parity or hardware-wide infeasibility follows."]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    report = audit()
    path = ROOT / "grpo_workstation_lab/experiments/QATQVNORMBACKWARDMEMORYCPU1.json"
    if args.write:
        with path.open("x") as stream:
            json.dump(report, stream, indent=2, sort_keys=True)
            stream.write("\n")
    print(json.dumps({"path": str(path) if args.write else None,
        "peaks": [{"primitive": w["primitive"], "length": w["length"], "mode": w["mode"],
            "bytes_by_phase": {k: v["live_noninput_nonparameter_bytes"] if v else None
                for k, v in w["peak_events"].items()}} for w in report["witnesses"]]}))
