"""Read-only witness of E2B TP1 LoRA GPU buffers, after a completed request.

This optional vLLM worker extension neither loads adapters nor changes scores.
The caller owns leases, quiet request boundaries and local RPC admission. CPU
fixtures exercise buffer checks only; they cannot earn a resident GPU witness.
"""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / "models/gemma-4-E2B-it"
CONFIG_SHA = "1b28f3d2c3100f6c594754b81107428bd7b822a7f48272ca681dae9d2ec38330"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def expected_shapes(config):
    shapes = {}
    for index, kind in enumerate(config["layer_types"]):
        dim = config["global_head_dim"] if kind == "full_attention" else config["head_dim"]
        counts = {"q_proj": config["num_attention_heads"] * dim}
        if index < config["num_hidden_layers"] - config["num_kv_shared_layers"]:
            counts["v_proj"] = (config.get("num_global_key_value_heads") or config["num_key_value_heads"]) * dim
        for projection, width in counts.items():
            prefix = f"base_model.model.model.language_model.layers.{index}.self_attn.{projection}"
            shapes[prefix + ".lora_A.weight"] = (32, config["hidden_size"])
            shapes[prefix + ".lora_B.weight"] = (width, 32)
    require(len(shapes) == 100, "Native E2B must have35q/15v adapter projections")
    return shapes


def check_buffers(manager, weights, *, adapter_id, require_cuda=True):
    """Compare all active-slot buffers, including zero unused slices/padding."""
    import torch
    require(type(adapter_id) is int and adapter_id > 0 and
            adapter_id in manager._active_adapters and adapter_id in manager._registered_adapters,
            "Requested adapter is not active and registered in the resident manager")
    require(manager.lora_index_to_id.count(adapter_id) == 1, "Adapter slot is absent or ambiguous")
    slot = manager.lora_index_to_id.index(adapter_id)
    seen, observed, gpu = set(), hashlib.sha256(), True
    for name, module in sorted(manager.modules.items()):
        require(module.tp_size == 1 and len(module.lora_a_stacked) == len(module.lora_b_stacked),
                "Witness supports only TP1 matching LoRA buffer slices")
        targets = (["q_proj", "k_proj", "v_proj"] if name.endswith(".qkv_proj") else
                   ["q_proj"] if name.endswith(".q_proj") else [None] * len(module.lora_a_stacked))
        require(len(targets) == len(module.lora_a_stacked), "Unsupported packed LoRA slice topology")
        for index, target in enumerate(targets):
            stem = name.rsplit(".", 1)[0] + "." + (target or "unused")
            stem = stem.replace("language_model.model.", "base_model.model.model.language_model.", 1)
            for kind, stack in (("A", module.lora_a_stacked), ("B", module.lora_b_stacked)):
                tensor = stack[index][slot, 0]
                gpu = gpu and tensor.is_cuda
                require((not require_cuda or tensor.is_cuda) and tensor.dtype == torch.bfloat16,
                        "Resident witness requires original BF16 CUDA buffers")
                actual = tensor.detach().cpu().contiguous()
                key = stem + f".lora_{kind}.weight"
                want = torch.zeros_like(actual)
                if key in weights:
                    value = weights[key] if kind == "A" else weights[key] * 2
                    require(actual.ndim == 2 and all(a >= b for a, b in zip(actual.shape, value.shape)),
                            "Resident buffer cannot contain the exported adapter shape")
                    want[:value.shape[0], :value.shape[1]] = value
                    require(key not in seen, "Exported projection mapped to multiple resident slices")
                    seen.add(key)
                require(torch.equal(actual.view(torch.uint8), want.view(torch.uint8)),
                        "Resident bytes differ from export or an unused slice/padding is nonzero: " + key)
                observed.update(name.encode()); observed.update(f"/{index}/{kind}".encode())
                observed.update(actual.view(torch.uint8).numpy().tobytes())
    require(seen == set(weights), "Some exported q/v projections were never observed in GPU buffers")
    return {"adapter_projection_count": len(seen) // 2, "slot": slot,
            "actual_adapter_bytes_loaded": gpu and require_cuda,
            "actual_nonzero_B_bytes_loaded": gpu and require_cuda and any(
                bool(torch.count_nonzero(t)) for name, t in weights.items() if name.endswith("lora_B.weight")),
            "observed_buffer_sha256": observed.hexdigest(), "B_scaling": 2,
            "unused_slices_and_padding_zero": True, "sampler_witness": False}


class ResidentWitness:
    def e2b_resident_adapter_witness(self, adapter_directory, adapter_sha256, adapter_id):
        """String-argument RPC; read only, at a caller-enforced idle boundary."""
        import torch
        from safetensors.torch import load_file
        directory = Path(adapter_directory).resolve()
        require(directory.is_relative_to(ROOT), "Only admitted local project exports supported")
        path = directory / "adapter_model.safetensors"
        require(hashlib.sha256(path.read_bytes()).hexdigest() == adapter_sha256,
                "Export file changed before resident witness")
        require(hashlib.sha256((BASE / "config.json").read_bytes()).hexdigest() == CONFIG_SHA and
                Path(self.vllm_config.model_config.model).resolve() == BASE.resolve() and
                self.vllm_config.parallel_config.tensor_parallel_size == 1,
                "Resident actor must be the pinned native E2B TP1 model")
        peft = json.loads((directory / "adapter_config.json").read_text())
        require(peft["r"] == 32 and peft["lora_alpha"] == 64 and peft["lora_dropout"] == 0 and
                set(peft["target_modules"]) == {"q_proj", "v_proj"}, "Wrong native adapter contract")
        weights = load_file(str(path), device="cpu")
        shapes = expected_shapes(json.loads((BASE / "config.json").read_text())["text_config"])
        require(set(weights) == set(shapes) and all(tuple(t.shape) == shapes[name] and
                t.dtype == torch.bfloat16 and bool(torch.isfinite(t).all()) for name, t in weights.items()),
                "Export shape, dtype, finite or shared-KV topology differs")
        torch.cuda.synchronize(self.device)
        result = check_buffers(self.model_runner.lora_manager._adapter_manager, weights,
                               adapter_id=int(adapter_id))
        require(hashlib.sha256(path.read_bytes()).hexdigest() == adapter_sha256,
                "Export file changed during resident witness")
        return {"kind": "e2b_actor_resident_buffers_v1", "adapter_sha256": adapter_sha256,
                "adapter_id": int(adapter_id), "worker_pid": __import__("os").getpid(),
                "model_class": type(self.model_runner.model).__name__, **result,
                "scope": "Actual TP1 BF16 slot bytes after request; request selection/density require separate evidence"}
