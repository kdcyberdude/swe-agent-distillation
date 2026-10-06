"""Bounded one-GPU saved-activation measurement, not a full-model training result."""

import argparse
import contextlib
import json
import math
import os
import sys
import time
from collections import Counter
from pathlib import Path

import torch
from safetensors import safe_open
from torch import nn
from torch.autograd.graph import save_on_cpu, saved_tensors_hooks
from transformers.models.gemma4.modeling_gemma4 import Gemma4TextModel, Gemma4TextRotaryEmbedding

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "benchmarks"))
from resum_training import (BASE, FLEX_KERNEL_OPTIONS, clipped_grpo_loss,
                            real_parity_config, selected_logprobs)

GIB = 2**30


def host_available_gib() -> float:
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) * 1024 / GIB
    raise RuntimeError("Cannot read host MemAvailable")


@contextlib.contextmanager
def measured_save_on_cpu(stats: dict, *, min_host_available_gib: float = 32):
    """Use PyTorch's unchanged offload hooks while counting their GPU inputs."""
    offload = save_on_cpu(pin_memory=True)
    stats.update(cuda_bytes=0, cuda_tensors=0, shapes=Counter())
    next_host_check = 0

    def pack(tensor):
        nonlocal next_host_check
        if tensor.device.type == "cuda":
            size = tensor.numel() * tensor.element_size()
            stats["cuda_bytes"] += size
            stats["cuda_tensors"] += 1
            stats["shapes"][(str(tuple(tensor.shape)), str(tensor.dtype))] += size
            if stats["cuda_bytes"] >= next_host_check:
                available = host_available_gib()
                stats["lowest_host_available_gib"] = min(
                    stats.get("lowest_host_available_gib", available), available)
                if available < min_host_available_gib:
                    raise RuntimeError(f"Host MemAvailable {available:.1f} GiB below "
                                       f"{min_host_available_gib:.1f} GiB guard")
                next_host_check = stats["cuda_bytes"] + 256 * 2**20
        return offload.pack_hook(tensor)

    with saved_tensors_hooks(pack, offload.unpack_hook):
        yield


class LoRALinear(nn.Module):
    def __init__(self, original: nn.Linear, *, rank: int = 32, alpha: int = 64):
        super().__init__()
        self.base_layer = original
        self.lora_A = nn.Linear(original.in_features, rank, bias=False,
                                dtype=torch.float32, device=original.weight.device)
        self.lora_B = nn.Linear(rank, original.out_features, bias=False,
                                dtype=torch.float32, device=original.weight.device)
        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)
        self.scaling = alpha / rank

    def forward(self, x):
        delta = self.lora_B(self.lora_A(x.float())) * self.scaling
        return self.base_layer(x) + delta.to(x.dtype)


def load_two_real_layers(base: Path, device: torch.device):
    config = real_parity_config(base)
    config._attn_implementation = "flex_attention"
    with torch.device("meta"):
        model = Gemma4TextModel(config)
    index = json.loads((base / "model.safetensors.index.json").read_text())["weight_map"]
    weights = {}
    for name, target in model.state_dict().items():
        source = "model.language_model." + name.replace("layers.1.", "layers.5.")
        with safe_open(base / index[source], framework="pt", device="cpu") as reader:
            value = reader.get_tensor(source)
        if tuple(value.shape) != tuple(target.shape):
            raise ValueError(f"Checkpoint shape differs for {name}")
        weights[name] = value.to(device=device, dtype=torch.bfloat16)
    model.load_state_dict(weights, strict=True, assign=True)
    del weights
    model.embed_tokens.embed_scale = nn.Buffer(
        torch.tensor(math.sqrt(config.hidden_size), device=device), persistent=False)
    rotary = Gemma4TextRotaryEmbedding(config)
    for name, value in rotary.named_buffers():
        setattr(model.rotary_emb, name, nn.Buffer(value.to(device), persistent=False))
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    for layer in model.layers:
        for name in ("q_proj", "v_proj"):
            attention = layer.self_attn
            original = getattr(attention, name)
            if isinstance(original, nn.Linear):
                setattr(attention, name, LoRALinear(original))
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    head = nn.Linear(config.hidden_size, config.vocab_size, bias=False,
                     device=device, dtype=torch.bfloat16)
    head.weight = model.embed_tokens.weight
    if any(value.is_meta for value in list(model.parameters()) + list(model.buffers())):
        raise RuntimeError("A real-checkpoint tensor remained on meta")
    return model, head


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument("--physical-gpu", type=int, required=True)
    parser.add_argument("--sequence-tokens", type=int, default=8192, choices=(8192,))
    parser.add_argument("--selected-tokens", type=int, default=256, choices=(256,))
    parser.add_argument("--min-host-available-gib", type=float, default=32)
    parser.add_argument("--gpu-memory-fraction", type=float, default=0.5)
    args = parser.parse_args()
    if os.environ.get("RESUM_ENABLE_GPU") != "1":
        raise RuntimeError("Set RESUM_ENABLE_GPU=1 explicitly")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != str(args.physical_gpu):
        raise RuntimeError("Expose only the requested physical GPU")
    if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Exactly one BF16 CUDA GPU is required")
    if not 0 < args.gpu_memory_fraction <= 0.5:
        raise ValueError("GPU allocation fraction must be at most 0.5")
    if host_available_gib() < args.min_host_available_gib + 16:
        raise RuntimeError("Host memory headroom is insufficient before model load")
    torch.cuda.set_device(0)
    torch.cuda.set_per_process_memory_fraction(args.gpu_memory_fraction, 0)
    device = torch.device("cuda", 0)
    torch.manual_seed(991)
    started = time.monotonic()
    model, head = load_two_real_layers(args.base, device)
    torch.cuda.synchronize(device)
    load_seconds = time.monotonic() - started
    loaded_gib = torch.cuda.memory_allocated(device) / GIB
    ids = torch.randint(10, model.config.vocab_size - 10,
                        (args.sequence_tokens,), device=device)
    ids[0] = 2
    positions = torch.arange(args.sequence_tokens - args.selected_tokens,
                             args.sequence_tokens, device=device)
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    stats = {}
    forward_started = time.monotonic()
    with measured_save_on_cpu(stats, min_host_available_gib=args.min_host_available_gib):
        hidden = model(input_ids=ids.unsqueeze(0), use_cache=False,
                       kernel_options=FLEX_KERNEL_OPTIONS).last_hidden_state.squeeze(0)
        model_saved_bytes = stats["cuda_bytes"]
        new = selected_logprobs(hidden, head, ids, positions, chunk_size=128,
                                softcap=model.config.final_logit_softcapping)
    torch.cuda.synchronize(device)
    forward_seconds = time.monotonic() - forward_started
    forward_peak = torch.cuda.max_memory_allocated(device) / GIB
    forward_host = host_available_gib()
    loss = clipped_grpo_loss(new, new.detach(), 1, clip_epsilon=0.2) / len(positions)
    backward_started = time.monotonic()
    loss.backward()
    torch.cuda.synchronize(device)
    backward_seconds = time.monotonic() - backward_started
    gradients = [p.grad.float() for p in model.parameters() if p.requires_grad and p.grad is not None]
    grad_norm = torch.stack([g.square().sum() for g in gradients]).sum().sqrt()
    if not torch.isfinite(grad_norm) or grad_norm.item() <= 0:
        raise RuntimeError("No finite, nonzero LoRA gradient")
    top = sorted(stats["shapes"].items(), key=lambda item: item[1], reverse=True)[:10]
    print(json.dumps({
        "event": "two_layer_8k_saved_tensor_diagnostic", "synthetic": True,
        "full_60_layer_feasibility": "unverified", "gpu": torch.cuda.get_device_name(device),
        "physical_gpu": args.physical_gpu, "sequence_tokens": args.sequence_tokens,
        "selected_tokens": args.selected_tokens, "lora_rank": 32, "lora_alpha": 64,
        "checkpoint_layers": [0, 5], "checkpointed_layers": 2,
        "gpu_memory_fraction_cap": args.gpu_memory_fraction,
        "loaded_gpu_gib": loaded_gib, "forward_peak_gpu_gib": forward_peak,
        "total_peak_gpu_gib": torch.cuda.max_memory_allocated(device) / GIB,
        "load_seconds": load_seconds, "forward_seconds": forward_seconds,
        "backward_seconds": backward_seconds,
        "total_seconds": time.monotonic() - started,
        "offloaded_saved_tensor_count": stats["cuda_tensors"],
        "offloaded_saved_tensor_gib": stats["cuda_bytes"] / GIB,
        "model_forward_saved_tensor_gib": model_saved_bytes / GIB,
        "selected_head_saved_tensor_gib": (stats["cuda_bytes"] - model_saved_bytes) / GIB,
        "top_saved_shapes_gib": [dict(shape=shape, dtype=dtype, gib=size/GIB)
                                 for (shape, dtype), size in top],
        "host_available_after_forward_gib": forward_host,
        "host_low_watermark_gib": stats.get("lowest_host_available_gib"),
        "host_available_after_backward_gib": host_available_gib(),
        "gradient_norm": grad_norm.item(), "loss": loss.item(),
        "current_layer_checkpoint_32k_6rank_boundary_lower_bound_gib":
            60 * 32768 * model.config.hidden_size * 2 * 6 / GIB,
        "naive_32k_60layer_6rank_saved_tensor_projection_gib":
            (model_saved_bytes * 30 * 4 + (stats["cuda_bytes"] - model_saved_bytes)) * 6 / GIB,
        "estimate_warning": "Boundary lower bound assumes current per-layer checkpoints; "
                            "the two-layer projection omits FSDP saves and shared-KV effects",
    }), flush=True)


if __name__ == "__main__":
    main()
