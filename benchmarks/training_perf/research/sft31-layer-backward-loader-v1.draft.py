"""Unqualified BF16 adapter formula and loader on the nested QAT factory."""

import json
import math

import torch

from qat_recomputed_mlp_policy_v1 import RecomputedMLP
from qat_recomputed_qv_norm_policy_v1 import RecomputedLoRA, RecomputedQNorm, make_recomputed_qv_norm_policy
from qat_train import BASE


def bf16_lora_forward(self, inputs):
    delta = self.lora_B(self.lora_A(inputs.to(self.lora_A.weight.dtype))) * self.scaling
    return self.base_layer(inputs) + delta.to(inputs.dtype)


def select_bf16_adapters(policy):
    """Keep keys/parameters and replace the original FP32-only adapter formula."""
    for layer in policy.text_model.layers:
        for name in ("q_proj", "v_proj"):
            projection = getattr(layer.self_attn, name)
            if projection is not None:
                if type(projection) is not RecomputedLoRA:
                    raise ValueError("BF16 adapter selection requires the nested q/v factory")
                projection._original_forward = bf16_lora_forward
    # QAT-effective base tensors and trainable adapters both use BF16. Rotary
    # buffers are materialized separately by the loader in their original dtype.
    policy.to(dtype=torch.bfloat16)
    return policy


def make_policy(base):
    if base.resolve() != BASE.resolve():
        raise ValueError("Only the existing QAT checkpoint is supported")
    policy = select_bf16_adapters(make_recomputed_qv_norm_policy(base))
    layers = policy.text_model.layers
    counts = {
        "q": sum(type(l.self_attn.q_proj) is RecomputedLoRA for l in layers),
        "v": sum(type(l.self_attn.v_proj) is RecomputedLoRA for l in layers),
        "q_norm": sum(type(l.self_attn.q_norm) is RecomputedQNorm for l in layers),
        "mlp": sum(type(l.mlp) is RecomputedMLP for l in layers),
    }
    if counts != {"q": 60, "v": 50, "q_norm": 60, "mlp": 60}:
        raise ValueError("Real nested QAT topology differs")
    if not all(p.is_meta and p.dtype == torch.bfloat16 for p in policy.parameters()):
        raise ValueError("Factory must precede loading and select BF16 parameters")
    if policy.lm_head.weight is not policy.text_model.embed_tokens.weight:
        raise ValueError("Tied embedding/head identity changed")
    return policy


def init_policy(policy, base, *, backward_only=False):
    """Versioned six-rank loader; cast to target BF16 before DTensor sharding."""
    import torch.distributed as dist
    from compressed_tensors.compressors.pack_quantized.base import PackedQuantizationCompressor
    from compressed_tensors.quantization import QuantizationConfig
    from safetensors import safe_open
    from torch.distributed import init_device_mesh
    from torch.distributed.fsdp import fully_shard
    from torch.distributed.tensor import DTensor, distribute_tensor
    import qat_full_update as old

    if dist.get_world_size() != 6 or base.resolve() != BASE.resolve():
        raise ValueError("Loader requires six ranks and the exact QAT base")
    if not all(p.is_meta and p.dtype == torch.bfloat16 for p in policy.parameters()):
        raise ValueError("Expected a BF16 meta policy before FSDP")
    config = json.loads((base / "config.json").read_text())
    scheme = QuantizationConfig.model_validate(config["quantization_config"]).config_groups["group_0"]
    mesh = init_device_mesh("cuda", (6,))
    tied = policy.text_model.embed_tokens.weight
    if backward_only:
        from qat_actor_layer_backward_gather_v1 import prepare_ignored_projection_shards, LayerOwner
        ignored = prepare_ignored_projection_shards(policy, mesh)
        for layer in policy.text_model.layers:
            fully_shard(layer, mesh=mesh, ignored_params=ignored)
        fully_shard(policy, mesh=mesh, ignored_params=ignored | {tied})
    else:
        for layer in policy.text_model.layers:
            fully_shard(layer, mesh=mesh)
        fully_shard(policy, mesh=mesh, ignored_params={tied})
    state, loaded = policy.state_dict(), {}
    generator = torch.Generator(device="cpu").manual_seed(7)
    with safe_open(base / "model.safetensors", framework="pt", device="cpu") as reader:
        keys = set(reader.keys())
        for name, target in state.items():
            source = old.resum.checkpoint_key(name)
            if source is None:
                if name.endswith("lora_A.weight"):
                    value = torch.empty(target.shape, dtype=torch.float32)
                    torch.nn.init.kaiming_uniform_(value, a=math.sqrt(5), generator=generator)
                elif name.endswith("lora_B.weight"):
                    value = torch.zeros(target.shape, dtype=torch.float32)
                elif name.endswith("layer_scalar"):
                    value = torch.ones(target.shape, dtype=torch.bfloat16)
                else:
                    raise KeyError(name)
            elif name == "lm_head.weight" and "text_model.embed_tokens.weight" in loaded:
                loaded[name] = loaded["text_model.embed_tokens.weight"]
                continue
            elif source in keys:
                value = reader.get_tensor(source)
            else:
                stem = source.removesuffix(".weight")
                if not source.endswith(".weight") or stem + ".weight_packed" not in keys:
                    raise KeyError(source)
                packed = {key: reader.get_tensor(stem + "." + key)
                          for key in ("weight_packed", "weight_scale", "weight_shape")}
                value = PackedQuantizationCompressor.decompress(packed, scheme)["weight"]
                del packed
            if tuple(value.shape) != tuple(target.shape):
                raise ValueError(f"Shape mismatch for {name}")
            value = value.to(dtype=torch.bfloat16)
            loaded[name] = (distribute_tensor(value, target.device_mesh, target.placements)
                           if isinstance(target, DTensor) else value.to(device="cuda"))
            loaded[name].requires_grad_(target.requires_grad)
            del value
    policy.load_state_dict(loaded, strict=True, assign=True)
    policy.lm_head.weight = policy.text_model.embed_tokens.weight
    old.resum.materialize_nonpersistent_buffers(policy, torch.device("cuda", torch.cuda.current_device()))
    if any(p.is_meta or p.dtype != torch.bfloat16 for p in policy.parameters()) or any(
            b.is_meta for b in policy.buffers()):
        raise RuntimeError("Loader left meta values or a non-BF16 parameter")
    old.assert_frozen_base(policy)
    if backward_only:
        import qat_actor_native_marlin_linear_v4 as native
        policy._native_layer_backward_owner = LayerOwner(policy)
        native.set_native_layer_backward_owner(policy._native_layer_backward_owner)
    return policy, mesh
