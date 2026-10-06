"""Two-rank, four-real-layer 8k FSDP2 checkpoint diagnostic; never trains."""

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import torch
import torch.distributed as dist
from torch.distributed.fsdp import fully_shard

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from resum_group_checkpoint_gate import (BASE, FLEX_KERNEL_OPTIONS, compare,
                                         host_available_gib, load_four_real_layers,
                                         measured_save_on_cpu)
from resum_group_checkpoint_candidate import install_group_checkpoint

GIB = 2**30


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(model, ids, label, rank, min_host_gib, fraction):
    model.zero_grad(set_to_none=True)
    torch.cuda.reset_peak_memory_stats()
    stats = {}
    started = time.monotonic()
    with measured_save_on_cpu(stats, min_host_available_gib=min_host_gib):
        hidden = model(input_ids=ids, use_cache=False,
                       kernel_options=FLEX_KERNEL_OPTIONS).last_hidden_state
    torch.cuda.synchronize()
    forward_s = time.monotonic() - started
    def memory(stage):
        capacity = torch.cuda.get_device_properties(0).total_memory / GIB
        allocated = torch.cuda.memory_allocated() / GIB
        reserved = torch.cuda.memory_reserved() / GIB
        peak_allocated = torch.cuda.max_memory_allocated() / GIB
        peak_reserved = torch.cuda.max_memory_reserved() / GIB
        row = dict(event="fsdp2_group_memory", rank=rank, label=label, stage=stage,
                   current_allocated_gib=allocated, current_reserved_gib=reserved,
                   peak_allocated_gib=peak_allocated, peak_reserved_gib=peak_reserved,
                   capacity_gib=capacity, physical_reserved_headroom_gib=capacity-peak_reserved,
                   process_cap_gib=capacity*fraction,
                   process_cap_headroom_gib=capacity*fraction-peak_reserved,
                   host_available_gib=host_available_gib(),
                   saved_bytes=stats["cuda_bytes"])
        print(json.dumps(row), flush=True)
        if row["physical_reserved_headroom_gib"] < 1 or row["process_cap_headroom_gib"] < 1:
            raise RuntimeError(f"{label} {stage} reserved headroom under 1 GiB")
        if row["host_available_gib"] < min_host_gib:
            raise RuntimeError(f"{label} {stage} host reserve below guard")
        return row
    forward = memory("forward")
    hidden_cpu = hidden.detach().float().cpu().clone()
    loss = hidden.float().square().mean()
    loss.backward()
    torch.cuda.synchronize()
    backward = memory("backward")
    gradients = {}
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            grad = parameter.grad
            if grad is None:
                raise RuntimeError(f"Missing gradient: {name}")
            local = grad.to_local() if hasattr(grad, "to_local") else grad
            gradients[name] = local.detach().float().cpu().clone()
            if not torch.isfinite(gradients[name]).all():
                raise RuntimeError(f"Nonfinite gradient: {name}")
    return dict(hidden=hidden_cpu, gradients=gradients, forward=forward,
                backward=backward, forward_seconds=forward_s,
                total_seconds=time.monotonic()-started)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument("--physical-gpus", default="2,3")
    parser.add_argument("--gpu-memory-fraction", type=float, default=0.85)
    parser.add_argument("--min-host-available-gib", type=float, default=32)
    args = parser.parse_args()
    if os.environ.get("RESUM_ENABLE_GPU") != "1" or os.environ.get("CUDA_VISIBLE_DEVICES") != args.physical_gpus:
        raise RuntimeError("Explicit GPU consent and exact physical GPU mask required")
    if args.physical_gpus != "2,3" or args.gpu_memory_fraction != 0.85:
        raise ValueError("This gate is fixed to physical GPUs 2,3 and an 85% cap")
    if host_available_gib() < args.min_host_available_gib+16:
        raise RuntimeError("Insufficient initial host reserve")
    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    if int(os.environ["WORLD_SIZE"]) != 2 or torch.cuda.device_count() != 2:
        raise RuntimeError("Exactly two ranks and two visible GPUs required")
    torch.cuda.set_device(local_rank)
    torch.cuda.set_per_process_memory_fraction(args.gpu_memory_fraction, local_rank)
    dist.init_process_group("nccl")
    try:
        model = load_four_real_layers(args.base, torch.device("cuda", local_rank))
        for layer in model.layers:
            fully_shard(layer)
        fully_shard(model)
        torch.manual_seed(992)
        ids = torch.randint(10, model.config.vocab_size-10, (1,8192), device="cuda")
        ids[0,0] = 2
        print(json.dumps(dict(event="fsdp2_group_manifest", rank=rank,
                              physical_gpu=args.physical_gpus.split(",")[local_rank],
                              script_sha256=digest(Path(__file__)),
                              helper_sha256=digest(HERE / "resum_group_checkpoint_candidate.py"),
                              gate_sha256=digest(HERE / "resum_group_checkpoint_gate.py"),
                              checkpoint_index_sha256=digest(args.base / "model.safetensors.index.json"),
                              tokens=8192, lora_rank=32, lora_alpha=64,
                              gpu_memory_fraction=args.gpu_memory_fraction)), flush=True)
        reference = run(model, ids, "reference", rank, args.min_host_available_gib,
                        args.gpu_memory_fraction)
        for size in (2,4):
            install_group_checkpoint(model, group_size=size, first_layer=0,
                                     last_layer=4, inner_checkpoints=True)
            candidate = run(model, ids, f"nested{size}", rank,
                            args.min_host_available_gib, args.gpu_memory_fraction)
            if set(reference["gradients"]) != set(candidate["gradients"]):
                raise RuntimeError("Gradient keys changed")
            output = compare(candidate["hidden"], reference["hidden"])
            grads = {name: compare(candidate["gradients"][name], value)
                     for name, value in reference["gradients"].items()}
            print(json.dumps(dict(event="fsdp2_group_parity", rank=rank,
                                  label=f"nested{size}", output=output,
                                  gradient_comparisons=grads)), flush=True)
            if output["relative_l2"] > 1e-5 or any(
                    value["relative_l2"] > 1e-5 for value in grads.values()):
                raise RuntimeError(f"nested{size} parity failed")
            if candidate["forward"]["saved_bytes"] >= reference["forward"]["saved_bytes"]:
                raise RuntimeError(f"nested{size} did not save CPU tensors")
        dist.barrier()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
