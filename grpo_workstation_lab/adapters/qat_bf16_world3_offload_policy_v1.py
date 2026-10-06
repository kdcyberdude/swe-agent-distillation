"""Unqualified world3 pageable parameter placement; existing factory8 math unchanged."""

import json
import math
import os

import torch

import qat_bf16_recomputed_policy_v8 as previous
from qat_train import BASE

make_policy = previous.make_policy
bf16_lora_forward = previous.bf16_lora_forward


def require_loader_scope(base):
    if (base.resolve() != BASE.resolve() or os.environ.get('QAT_LAB_GPU_LEASE') != '1'
            or os.environ.get('CUDA_VISIBLE_DEVICES') != '2,3,4'
            or os.environ.get('CUDA_DEVICE_ORDER') != 'PCI_BUS_ID'
            or os.environ.get('WORLD_SIZE') != '3'):
        raise RuntimeError('Exact root-owned three4090 diagnostic lease required')


def init_policy(policy, base):
    """Independent world3 diagnostic loader; layer shards use pageable CPU offload."""
    require_loader_scope(base)
    import torch.distributed as dist
    from compressed_tensors.compressors.pack_quantized.base import PackedQuantizationCompressor
    from compressed_tensors.quantization import QuantizationConfig
    from safetensors import safe_open
    from torch.distributed import init_device_mesh
    from torch.distributed.fsdp import CPUOffloadPolicy, fully_shard
    from torch.distributed.tensor import DTensor, distribute_tensor
    import qat_full_update as old

    if dist.get_world_size() != 3 or base.resolve() != BASE.resolve():
        raise ValueError("Loader requires three ranks and the exact QAT base")
    if not all(p.is_meta and p.dtype == torch.bfloat16 for p in policy.parameters()):
        raise ValueError("Expected a BF16 meta policy before FSDP")
    config = json.loads((base / "config.json").read_text())
    scheme = QuantizationConfig.model_validate(config["quantization_config"]).config_groups["group_0"]
    mesh = init_device_mesh("cuda", (3,))
    tied = policy.text_model.embed_tokens.weight
    for layer in policy.text_model.layers:
        fully_shard(layer, mesh=mesh, offload_policy=CPUOffloadPolicy(pin_memory=False))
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
            if isinstance(target, DTensor) and name.startswith("text_model.layers."):
                loaded[name] = loaded[name].cpu()
            loaded[name].requires_grad_(target.requires_grad)
            del value
    policy.load_state_dict(loaded, strict=True, assign=True)
    policy.lm_head.weight = policy.text_model.embed_tokens.weight
    old.resum.materialize_nonpersistent_buffers(policy, torch.device("cuda", torch.cuda.current_device()))
    if any(p.is_meta or p.dtype != torch.bfloat16 for p in policy.parameters()) or any(
            b.is_meta for b in policy.buffers()):
        raise RuntimeError("Loader left meta values or a non-BF16 parameter")
    for name, parameter in policy.named_parameters():
        expected = "cpu" if name.startswith("text_model.layers.") and isinstance(parameter, DTensor) else "cuda"
        if parameter.device.type != expected:
            raise RuntimeError(f"Offloaded parameter location differs: {name} {parameter.device}")
    old.assert_frozen_base(policy)
    return policy, mesh
