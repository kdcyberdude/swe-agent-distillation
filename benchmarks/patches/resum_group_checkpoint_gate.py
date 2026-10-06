"""Bounded one-GPU real-weight grouped checkpoint gate; no full-model fit claim.

Run 1056 tokens first. Run 8192 only if parity, saved bytes, and peaks pass.
This gate is intentionally separate from the live six-rank trainer.
"""

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import torch
from safetensors import safe_open
from torch import nn
from transformers import AutoConfig
from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig
from transformers.models.gemma4.modeling_gemma4 import Gemma4TextModel, Gemma4TextRotaryEmbedding

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "benchmarks"))
sys.path.insert(0, str(ROOT / "benchmarks" / "patches"))
from resum_training import BASE, FLEX_KERNEL_OPTIONS
from resum_saved_tensor_8k import LoRALinear, host_available_gib, measured_save_on_cpu
from resum_group_checkpoint_candidate import install_group_checkpoint

GIB = 2**30


def validate_gpu_memory_fraction(value):
    if not 0 < value <= 0.8:
        raise ValueError("GPU allocation fraction must be at most 0.8")
    return value


def four_layer_config_data(source):
    """Reindex source decoder layers 2–5, including per-layer overrides."""
    if source.layer_types[2:6] != ["sliding_attention"] * 3 + ["full_attention"]:
        raise ValueError("Expected real checkpoint layers 2–5 to end in full attention")
    if source.num_kv_shared_layers or source.hidden_size_per_layer_input:
        raise ValueError("Shared KV or per-layer inputs require a separate proof")
    data = source.to_dict()
    data["num_hidden_layers"] = 4
    data["layer_types"] = source.layer_types[2:6]
    data["use_cache"] = False
    if "per_layer_config" in data:
        data["per_layer_config"] = {
            str(int(index) - 2): value
            for index, value in data["per_layer_config"].items()
            if 2 <= int(index) < 6
        }
    return data


def load_four_real_layers(base, device):
    source = AutoConfig.from_pretrained(base).text_config
    config = Gemma4TextConfig.from_dict(four_layer_config_data(source))
    config._attn_implementation = "flex_attention"
    with torch.device("meta"):
        model = Gemma4TextModel(config)
    index = json.loads((base / "model.safetensors.index.json").read_text())["weight_map"]
    loaded = {}
    for name, target in model.state_dict().items():
        original = name
        if name.startswith("layers."):
            parts = name.split(".", 2)
            original = f"layers.{int(parts[1]) + 2}.{parts[2]}"
        key = "model.language_model." + original
        if name.endswith("layer_scalar"):
            value = torch.ones(target.shape, dtype=torch.bfloat16)
        else:
            with safe_open(base / index[key], framework="pt", device="cpu") as reader:
                value = reader.get_tensor(key)
        if tuple(value.shape) != tuple(target.shape):
            raise ValueError(f"Real checkpoint shape mismatch: {name}")
        loaded[name] = value.to(device=device, dtype=torch.bfloat16)
    model.load_state_dict(loaded, strict=True, assign=True)
    del loaded
    model.embed_tokens.embed_scale = nn.Buffer(
        torch.tensor(math.sqrt(config.hidden_size), device=device), persistent=False)
    rotary = Gemma4TextRotaryEmbedding(config)
    for name, value in rotary.named_buffers():
        setattr(model.rotary_emb, name, nn.Buffer(value.to(device), persistent=False))
    for p in model.parameters():
        p.requires_grad_(False)
    torch.manual_seed(991)
    for layer in model.layers:
        for name in ("q_proj", "v_proj"):
            attention = layer.self_attn
            original = getattr(attention, name)
            if isinstance(original, nn.Linear):
                setattr(attention, name, LoRALinear(original, rank=32, alpha=64))
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    if any(t.is_meta for t in list(model.parameters()) + list(model.buffers())):
        raise RuntimeError("Real checkpoint load left a meta tensor")
    return model


def run(model, ids, min_host_available_gib):
    model.zero_grad(set_to_none=True)
    torch.cuda.reset_peak_memory_stats()
    stats = {}
    started = time.monotonic()
    with measured_save_on_cpu(stats, min_host_available_gib=min_host_available_gib):
        hidden = model(input_ids=ids, use_cache=False,
                       kernel_options=FLEX_KERNEL_OPTIONS).last_hidden_state
    torch.cuda.synchronize()
    forward_seconds = time.monotonic() - started
    forward_peak_allocated = torch.cuda.max_memory_allocated() / GIB
    forward_peak = torch.cuda.max_memory_reserved() / GIB
    # Fixed scalar objective avoids a large vocabulary projection in this layer gate.
    loss = hidden.float().square().mean()
    loss.backward()
    torch.cuda.synchronize()
    gradients = {name: p.grad.detach().float().cpu().clone()
                 for name, p in model.named_parameters()
                 if name.endswith(("lora_A.weight", "lora_B.weight")) and p.grad is not None}
    expected = {name for name, p in model.named_parameters() if p.requires_grad}
    if set(gradients) != expected or not all(torch.isfinite(g).all() for g in gradients.values()):
        raise RuntimeError("Missing or nonfinite LoRA A/B gradients")
    return dict(hidden=hidden.detach().float().cpu().clone(), gradients=gradients,
                saved_bytes=stats["cuda_bytes"], saved_count=stats["cuda_tensors"],
                top_shapes=[dict(shape=k[0], dtype=k[1], bytes=v)
                            for k, v in stats["shapes"].most_common(10)],
                forward_peak_allocated_gib=forward_peak_allocated,
                forward_peak_reserved_gib=forward_peak,
                total_peak_allocated_gib=torch.cuda.max_memory_allocated() / GIB,
                total_peak_reserved_gib=torch.cuda.max_memory_reserved() / GIB,
                forward_seconds=forward_seconds, total_seconds=time.monotonic() - started)


def compare(a, b):
    difference = (a - b).float()
    return dict(max_abs=difference.abs().max().item(),
                relative_l2=(difference.norm() / b.float().norm().clamp_min(1e-12)).item())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument("--physical-gpu", type=int, required=True)
    parser.add_argument("--sequence-tokens", type=int, default=1056, choices=(1056, 8192))
    parser.add_argument("--mode", choices=("nested", "group_only"), default="nested")
    parser.add_argument("--group-size", type=int, choices=(2, 4), default=4)
    parser.add_argument("--min-host-available-gib", type=float, default=32)
    parser.add_argument("--gpu-memory-fraction", type=float, default=0.5)
    args = parser.parse_args()
    if os.environ.get("RESUM_ENABLE_GPU") != "1":
        raise RuntimeError("Set RESUM_ENABLE_GPU=1 explicitly")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != str(args.physical_gpu):
        raise RuntimeError("Expose only the requested physical GPU")
    if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Exactly one BF16 CUDA GPU is required")
    validate_gpu_memory_fraction(args.gpu_memory_fraction)
    if host_available_gib() < args.min_host_available_gib + 16:
        raise RuntimeError("Insufficient host headroom")
    torch.cuda.set_device(0)
    torch.cuda.set_per_process_memory_fraction(args.gpu_memory_fraction, 0)
    device = torch.device("cuda", 0)
    model = load_four_real_layers(args.base, device)
    torch.manual_seed(992)
    ids = torch.randint(10, model.config.vocab_size - 10,
                        (1, args.sequence_tokens), device=device)
    ids[0, 0] = 2
    reference = run(model, ids, args.min_host_available_gib)
    calls = []
    for layer in model.layers:
        original = layer._gradient_checkpointing_func
        def counted(function, *values, _original=original, **keywords):
            calls.append("inner")
            return _original(function, *values, **keywords)
        layer._gradient_checkpointing_func = counted
    install_group_checkpoint(model, first_layer=0, last_layer=4,
                             group_size=args.group_size,
                             inner_checkpoints=args.mode == "nested",
                             invocation=calls.append)
    assert all(layer.gradient_checkpointing == (args.mode == "nested")
               for layer in model.layers)
    candidate = run(model, ids, args.min_host_available_gib)
    metrics = {name: compare(candidate["gradients"][name], value)
               for name, value in reference["gradients"].items()}
    output_metric = compare(candidate["hidden"], reference["hidden"])
    peak_tolerance_gib = max(0.25, 0.05 * reference["total_peak_allocated_gib"])
    result = dict(event="group_checkpoint_gate", mode=args.mode,
                  group_size=args.group_size,
                  original_checkpoint_layers=[2, 3, 4, 5],
                  sequence_tokens=args.sequence_tokens, lora_rank=32, lora_alpha=64,
                  inner_checkpoint_calls=calls.count("inner"),
                  group_calls=calls.count("group"),
                  reference={key: value for key, value in reference.items()
                             if key not in ("hidden", "gradients")},
                  candidate={key: value for key, value in candidate.items()
                             if key not in ("hidden", "gradients")},
                  output_comparison=output_metric, gradient_comparisons=metrics,
                  allocated_peak_tolerance_gib=peak_tolerance_gib,
                  synthetic=True, full_model_32k_fit="unverified",
                  fsdp_collective_order="unverified by this one-GPU gate")
    print(json.dumps(result), flush=True)
    if args.mode == "nested" and calls.count("inner") < 4:
        raise RuntimeError("Nested run skipped an inner checkpoint")
    if args.mode == "group_only" and calls.count("inner"):
        raise RuntimeError("Group-only run invoked an inner checkpoint")
    if output_metric["relative_l2"] > 1e-5 or any(
            item["relative_l2"] > 1e-5 for item in metrics.values()):
        raise RuntimeError("Output or LoRA A/B gradient parity failed")
    if candidate["saved_bytes"] >= reference["saved_bytes"]:
        raise RuntimeError("Grouped checkpoint did not reduce saved tensor bytes")
    # Sequential runs share the caching allocator. Reserved peaks are reported,
    # but only a material increase in allocated peaks fails this local gate.
    if (candidate["forward_peak_allocated_gib"] >
            reference["forward_peak_allocated_gib"] + peak_tolerance_gib or
            candidate["total_peak_allocated_gib"] >
            reference["total_peak_allocated_gib"] + peak_tolerance_gib):
        raise RuntimeError("Grouped checkpoint materially increased allocated GPU peak")


if __name__ == "__main__":
    main()
