"""Bounded two-rank real-checkpoint FSDP2 parameter offload validation."""

import argparse
import hashlib
import json
import math
import os
import resource
import sys
import time
from pathlib import Path

import torch
import torch.distributed as dist
from safetensors import safe_open
from torch import nn
from torch.distributed import init_device_mesh
from torch.distributed.fsdp import CPUOffloadPolicy, OffloadPolicy, fully_shard
from torch.distributed.tensor import DTensor, distribute_tensor
from transformers.models.gemma4.modeling_gemma4 import Gemma4TextModel, Gemma4TextRotaryEmbedding

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from resum_saved_tensor_8k import BASE, FLEX_KERNEL_OPTIONS, GIB, host_available_gib, LoRALinear, measured_save_on_cpu
from resum_training import real_parity_config


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compare(a, b):
    a, b = a.float(), b.float()
    return {"exact": torch.equal(a, b), "max_abs": (a-b).abs().max().item()}


def build(base, mode, mesh, device):
    config = real_parity_config(base)
    config._attn_implementation = "flex_attention"
    with torch.device("meta"):
        model = Gemma4TextModel(config)
        for layer in model.layers:
            for name in ("q_proj", "v_proj"):
                parent = layer.self_attn
                original = getattr(parent, name)
                if isinstance(original, nn.Linear):
                    setattr(parent, name, LoRALinear(original))
    for p in model.parameters():
        p.requires_grad_(False)
    for name, p in model.named_parameters():
        if name.endswith(("lora_A.weight", "lora_B.weight")):
            p.requires_grad_(True)
    for i, layer in enumerate(model.layers):
        fully_shard(layer, mesh=mesh, offload_policy=(
            CPUOffloadPolicy(pin_memory=False) if mode == "mixed" and i == 0 else OffloadPolicy()))
    index = json.loads((base / "model.safetensors.index.json").read_text())["weight_map"]
    state = model.state_dict()
    loaded = {}
    files = {}
    generator = torch.Generator(device="cpu").manual_seed(7)
    try:
        for name, target in state.items():
            source = "model.language_model." + name.replace("layers.1.", "layers.5.")
            source = source.replace(".base_layer.weight", ".weight")
            if name.endswith("lora_A.weight"):
                value = torch.empty(target.shape, dtype=torch.float32)
                nn.init.kaiming_uniform_(value, a=math.sqrt(5), generator=generator)
            elif name.endswith("lora_B.weight"):
                value = torch.zeros(target.shape, dtype=torch.float32)
            elif name.endswith("layer_scalar"):
                value = torch.ones(target.shape, dtype=torch.bfloat16)
            else:
                filename = index[source]
                if filename not in files:
                    files[filename] = safe_open(base / filename, framework="pt", device="cpu")
                value = files[filename].get_tensor(source)
            if tuple(value.shape) != tuple(target.shape):
                raise RuntimeError(f"Checkpoint shape mismatch: {name}")
            if isinstance(target, DTensor):
                shard = distribute_tensor(value, mesh, target.placements)
                if mode == "mixed" and name.startswith("layers.0."):
                    shard = shard.cpu()
                loaded[name] = shard.requires_grad_(target.requires_grad)
            else:
                loaded[name] = value.to(device).requires_grad_(target.requires_grad)
        model.load_state_dict(loaded, strict=True, assign=True)
    finally:
        files.clear()
        loaded.clear()
    model.embed_tokens.embed_scale = nn.Buffer(torch.tensor(math.sqrt(config.hidden_size), device=device), persistent=False)
    rotary = Gemma4TextRotaryEmbedding(config)
    for name, value in rotary.named_buffers():
        setattr(model.rotary_emb, name, nn.Buffer(value.to(device), persistent=False))
    if any(p.is_meta for p in model.parameters()) or any(b.is_meta for b in model.buffers()):
        raise RuntimeError("Meta tensor remained after checkpoint load")
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("baseline", "mixed"), required=True)
    parser.add_argument("--result-dir", type=Path, required=True)
    args = parser.parse_args()
    if os.environ.get("RESUM_ENABLE_GPU") != "1" or os.environ.get("CUDA_VISIBLE_DEVICES") != "2,3":
        raise RuntimeError("Requires explicit enable and only physical GPUs 2,3")
    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    if int(os.environ["WORLD_SIZE"]) != 2 or torch.cuda.device_count() != 2:
        raise RuntimeError("Requires exactly two ranks and two visible GPUs")
    if host_available_gib() < 64:
        raise RuntimeError("Insufficient host reserve")
    torch.cuda.set_device(local_rank)
    torch.cuda.set_per_process_memory_fraction(0.75, local_rank)
    dist.init_process_group("nccl", device_id=torch.device("cuda", local_rank))
    try:
        mesh = init_device_mesh("cuda", (2,))
        device = torch.device("cuda", local_rank)
        print(json.dumps({"event": "manifest", "rank": rank, "physical_gpu": [2,3][local_rank],
                          "mode": args.mode, "tokens": 1056, "layers": [0,5], "lora_rank": 32,
                          "lora_alpha": 64, "memory_fraction": 0.75,
                          "torch": torch.__version__, "script_sha256": sha(Path(__file__)),
                          "candidate_patch_sha256": sha(HERE / "resum_fsdp_cpu_offload_candidate.patch"),
                          "checkpoint_index_sha256": sha(BASE / "model.safetensors.index.json")}), flush=True)
        started = time.monotonic()
        model = build(BASE, args.mode, mesh, device)
        placement = {name: str(p.to_local().device) for name,p in model.named_parameters()
                     if name.startswith("layers.") and isinstance(p, DTensor)}
        expected = {"layers.0": "cpu" if args.mode == "mixed" else f"cuda:{local_rank}",
                    "layers.1": f"cuda:{local_rank}"}
        for prefix, expected_device in expected.items():
            if {v for k,v in placement.items() if k.startswith(prefix + ".")} != {expected_device}:
                raise RuntimeError(f"Incorrect post-load local shard placement: {prefix}")
        model.layers[0].unshard()
        unsharded = {str(p.device) for p in model.layers[0].parameters()}
        model.layers[0].reshard()
        resharded = {str(p.to_local().device) for p in model.layers[0].parameters()}
        if unsharded != {f"cuda:{local_rank}"} or resharded != {expected["layers.0"]}:
            raise RuntimeError("Unshard/reshard placement failed")
        optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=1e-5)
        torch.manual_seed(992)
        ids = torch.randint(10, 10000, (1,1056), device=device)
        ids[0,0] = 2
        torch.cuda.synchronize()
        loaded_gib = torch.cuda.memory_allocated() / GIB
        host_after_load = host_available_gib()
        torch.cuda.reset_peak_memory_stats()
        stats = {}
        with measured_save_on_cpu(stats, min_host_available_gib=32):
            output = model(input_ids=ids, use_cache=False,
                           kernel_options=FLEX_KERNEL_OPTIONS).last_hidden_state
        torch.cuda.synchronize()
        forward_peak_gib = torch.cuda.max_memory_allocated() / GIB
        host_after_forward = host_available_gib()
        loss = output.float().square().mean()
        loss.backward()
        torch.cuda.synchronize()
        grads = {}
        local_square = torch.zeros((), device=device)
        for name,p in model.named_parameters():
            if p.requires_grad:
                if p.grad is None:
                    raise RuntimeError(f"Missing gradient: {name}")
                local = p.grad.to_local() if isinstance(p.grad, DTensor) else p.grad
                grads[name] = local.detach().cpu().clone()
                local_square += local.float().square().sum().to(device)
        if len(grads) != 6 or not all(name.endswith(("lora_A.weight", "lora_B.weight")) for name in grads):
            raise RuntimeError(f"Expected six A/B gradients; got {sorted(grads)}")
        dist.all_reduce(local_square)
        grad_norm = local_square.sqrt().item()
        if not math.isfinite(grad_norm) or grad_norm <= 0:
            raise RuntimeError("Invalid gradient norm")
        peak_allocated_gib = torch.cuda.max_memory_allocated() / GIB
        peak_reserved_gib = torch.cuda.max_memory_reserved() / GIB
        optimizer.step()
        state_devices = sorted({str(v.device) for state in optimizer.state.values()
                                for v in state.values() if isinstance(v, torch.Tensor)})
        if args.mode == "mixed" and not ({"cpu", f"cuda:{local_rank}"} <= set(state_devices)):
            raise RuntimeError(f"AdamW mixed state missing: {state_devices}")
        result_path = args.result_dir / f"rank{rank}.pt"
        if args.mode == "baseline":
            torch.save({"output": output.detach().cpu().clone(), "grads": grads}, result_path)
        else:
            reference = torch.load(result_path, map_location="cpu", weights_only=True)
            parity = {"output": compare(output.detach().cpu(), reference["output"]),
                      "gradients": {name: compare(value, reference["grads"][name])
                                    for name,value in grads.items()}}
            if set(grads) != set(reference["grads"]) or not parity["output"]["exact"] or not all(
                    item["exact"] for item in parity["gradients"].values()):
                raise RuntimeError(f"Exact parity failed: {parity}")
            print(json.dumps({"event": "parity", "rank": rank, **parity}), flush=True)
        print(json.dumps({"event": "result", "rank": rank, "mode": args.mode,
                          "placement": placement, "unsharded": sorted(unsharded),
                          "resharded": sorted(resharded), "optimizer_state_devices": state_devices,
                          "grad_norm": grad_norm, "loaded_gib": loaded_gib,
                          "forward_peak_gib": forward_peak_gib,
                          "peak_allocated_gib": peak_allocated_gib,
                          "peak_reserved_gib": peak_reserved_gib,
                          "host_after_load_gib": host_after_load,
                          "host_after_forward_gib": host_after_forward,
                          "host_after_step_gib": host_available_gib(),
                          "host_low_watermark_gib": stats["lowest_host_available_gib"],
                          "process_peak_rss_gib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 / GIB,
                          "seconds": time.monotonic()-started}), flush=True)
        dist.barrier()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
