"""Bounded CPU qualification of the local Gemma 4 packed-QAT LoRA path.

This is a gate for a trainer, not a full-model GRPO implementation. It never
loads the full checkpoint, initializes CUDA, or writes model weights.
"""

import argparse
import hashlib
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "models/gemma-4-31b-it-qat-w4a16-ct"
PREFIX = "model.language_model.layers.0.self_attn.q_proj"


def checkpoint_contract(base: Path) -> dict:
    config = json.loads((base / "config.json").read_text())
    quant = config["quantization_config"]
    group = quant["config_groups"]["group_0"]["weights"]
    if (config["model_type"] != "gemma4" or quant["format"] != "pack-quantized"
            or group["num_bits"] != 4 or group["group_size"] != 32
            or group["symmetric"] is not True):
        raise ValueError("Checkpoint is not the expected Gemma 4 packed W4 group-32 model")
    path = base / "model.safetensors"
    if not path.is_file():
        raise FileNotFoundError(path)
    return {"base": str(base.resolve()), "safetensors_bytes": path.stat().st_size,
            "config_sha256": hashlib.sha256((base / "config.json").read_bytes()).hexdigest(),
            "model_type": config["model_type"], "format": quant["format"],
            "weight_bits": group["num_bits"], "group_size": group["group_size"],
            "lora_rank": 32, "lora_alpha": 64, "target_module": PREFIX}


def probe_projection(base: Path) -> dict:
    """One real packed q projection; verify dequantized frozen-base LoRA gradient."""
    import torch
    from compressed_tensors.compressors.pack_quantized.base import PackedQuantizationCompressor
    from compressed_tensors.quantization import QuantizationConfig
    from safetensors import safe_open

    contract = checkpoint_contract(base)
    torch.set_num_threads(2)
    quant = QuantizationConfig.model_validate(json.loads((base / "config.json").read_text())["quantization_config"])
    scheme = quant.config_groups["group_0"]
    with safe_open(base / "model.safetensors", framework="pt", device="cpu") as reader:
        state = {name: reader.get_tensor(f"{PREFIX}.{name}")
                 for name in ("weight_packed", "weight_scale", "weight_shape")}
    packed_hash = hashlib.sha256(state["weight_packed"].numpy().tobytes()).hexdigest()
    weight = PackedQuantizationCompressor.decompress(state, scheme)["weight"].to(torch.bfloat16)
    shape = list(weight.shape)
    if len(shape) != 2 or shape[1] != 5376:
        raise ValueError(f"Unexpected q projection shape: {shape}")
    base_before = weight.clone()
    weight.requires_grad_(False)
    torch.manual_seed(7)
    a = torch.nn.Parameter(torch.randn(32, shape[1], dtype=torch.float32) * 0.01)
    b = torch.nn.Parameter(torch.zeros(shape[0], 32, dtype=torch.float32))
    x = torch.randn(1, shape[1], dtype=torch.bfloat16)
    # The base is frozen and reconstructed from the packed checkpoint. FP32 LoRA
    # arithmetic follows the existing resum_training.py LoRALinear convention.
    output = torch.nn.functional.linear(x, weight).float() + (x.float() @ a.T @ b.T) * 2
    loss = output.square().mean()
    loss.backward()
    grad = b.grad.norm().item()
    if not torch.isfinite(loss) or not torch.isfinite(b.grad).all() or grad <= 0:
        raise RuntimeError("LoRA gradient is not finite and nonzero")
    if not torch.equal(weight, base_before) or weight.grad is not None:
        raise RuntimeError("Frozen base projection changed")
    contract.update({"probe": "single_projection_cpu", "packed_sha256": packed_hash,
                     "dequantized_shape": shape, "dequantized_dtype": str(weight.dtype),
                     "loss": loss.item(), "lora_B_grad_norm": grad,
                     "base_unchanged": True, "full_model_qualified": False})
    return contract


def plan_full_model(base: Path) -> dict:
    """Validate every text-model source mapping without loading tensor data."""
    from safetensors import safe_open

    sys.path.insert(0, str(ROOT / "benchmarks"))
    import resum_training as resum

    policy = resum.make_policy(base, rank=32, alpha=64)
    with safe_open(base / "model.safetensors", framework="pt", device="cpu") as reader:
        keys = set(reader.keys())
    missing = []
    packed = plain = 0
    for name in policy.state_dict():
        source = resum.checkpoint_key(name)
        if source is None:
            continue
        if source in keys:
            plain += 1
        elif source.endswith(".weight") and source.removesuffix(".weight") + ".weight_packed" in keys:
            stem = source.removesuffix(".weight")
            if not {stem + ".weight_scale", stem + ".weight_shape"} <= keys:
                missing.append(source + " [incomplete packed state]")
            else:
                packed += 1
        else:
            missing.append(source)
    if missing:
        raise ValueError(f"Missing {len(missing)} text-model tensors: {missing[:5]}")
    seen = set()
    base_count = lora_count = 0
    for parameter in policy.parameters():
        if id(parameter) in seen:
            continue
        seen.add(id(parameter))
        if parameter.requires_grad:
            lora_count += parameter.numel()
        else:
            base_count += parameter.numel()
    return {**checkpoint_contract(base), "plain_source_tensors": plain,
            "packed_source_tensors": packed, "missing_source_tensors": 0,
            "frozen_base_parameters": base_count, "dequantized_base_bf16_bytes": base_count * 2,
            "lora_parameters": lora_count, "lora_fp32_bytes": lora_count * 4}


def init_qat_fsdp2_policy(policy, base: Path):
    """Six-rank FSDP2 loader: dequantize one source tensor before local sharding.

    All ranks participate. This has not yet passed a real-GPU load/parity gate.
    """
    import math
    import torch
    import torch.distributed as dist
    from compressed_tensors.compressors.pack_quantized.base import PackedQuantizationCompressor
    from compressed_tensors.quantization import QuantizationConfig
    from safetensors import safe_open
    from torch.distributed import init_device_mesh
    from torch.distributed.fsdp import fully_shard
    from torch.distributed.tensor import DTensor, distribute_tensor

    sys.path.insert(0, str(ROOT / "benchmarks"))
    import resum_training as resum

    if dist.get_world_size() != 6:
        raise ValueError("QAT FSDP2 loader requires six leased ranks")
    config = json.loads((base / "config.json").read_text())
    scheme = QuantizationConfig.model_validate(config["quantization_config"]).config_groups["group_0"]
    mesh = init_device_mesh("cuda", (6,))
    tied = policy.text_model.embed_tokens.weight
    for layer in policy.text_model.layers:
        fully_shard(layer, mesh=mesh)
    fully_shard(policy, mesh=mesh, ignored_params={tied})
    state = policy.state_dict()
    loaded = {}
    generator = torch.Generator(device="cpu").manual_seed(7)
    with safe_open(base / "model.safetensors", framework="pt", device="cpu") as reader:
        keys = set(reader.keys())
        for name, target in state.items():
            source = resum.checkpoint_key(name)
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
                value = PackedQuantizationCompressor.decompress(packed, scheme)["weight"].to(torch.bfloat16)
                del packed
            if tuple(value.shape) != tuple(target.shape):
                raise ValueError(f"Shape mismatch: {name}: {value.shape} vs {target.shape}")
            if isinstance(target, DTensor):
                shard = distribute_tensor(value, target.device_mesh, target.placements)
                loaded[name] = shard.requires_grad_(target.requires_grad)
            else:
                loaded[name] = value.to(device="cuda", dtype=(
                    torch.float32 if name.endswith(("lora_A.weight", "lora_B.weight"))
                    else torch.bfloat16))
            del value
    policy.load_state_dict(loaded, strict=True, assign=True)
    policy.lm_head.weight = policy.text_model.embed_tokens.weight
    resum.materialize_nonpersistent_buffers(policy, torch.device("cuda", torch.cuda.current_device()))
    if any(x.is_meta for x in policy.parameters()) or any(x.is_meta for x in policy.buffers()):
        raise RuntimeError("QAT FSDP2 load left meta tensors")
    return policy, mesh


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("preflight", "plan-full-model", "probe-projection", "train-step"))
    parser.add_argument("--base", type=Path, default=BASE)
    args = parser.parse_args()
    if args.command == "train-step":
        parser.error("This CPU probe cannot train. Use the lease-guarded qat_full_update.py "
                     "after full-model memory, parity, and K=6 rollout gates are approved")
    result = (checkpoint_contract(args.base) if args.command == "preflight" else
              plan_full_model(args.base) if args.command == "plan-full-model" else
              probe_projection(args.base))
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
