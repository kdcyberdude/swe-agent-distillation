"""One-GPU real-checkpoint test of backward-scoped saved-tensor offload."""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "benchmarks/patches"))
sys.path.insert(0, str(ROOT / "benchmarks"))
from resum_saved_tensor_8k import host_available_gib, load_two_real_layers
from resum_training import BASE, FLEX_KERNEL_OPTIONS, clipped_grpo_loss, selected_logprobs
from torch.autograd.graph import save_on_cpu, saved_tensors_hooks

GIB = 2**30


def metrics(candidate, reference):
    candidate, reference = candidate.double(), reference.double()
    difference = candidate - reference
    reference_norm = reference.norm().item()
    return {"relative_l2": (difference.norm().item() / reference_norm
                            if reference_norm else (0.0 if torch.equal(candidate, reference) else float("inf"))),
            "max_abs": difference.abs().max().item(),
            "exact": torch.equal(candidate, reference)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--physical-gpu", type=int, required=True, choices=(2, 4))
    parser.add_argument("--sequence-tokens", type=int, required=True, choices=(1056, 8192))
    args = parser.parse_args()
    if os.environ.get("RESUM_ENABLE_GPU") != "1" or os.environ.get("CUDA_VISIBLE_DEVICES") != str(args.physical_gpu):
        raise RuntimeError("Explicit one-GPU gate required")
    if torch.cuda.device_count() != 1 or host_available_gib() < 64:
        raise RuntimeError("GPU count or host memory guard failed")
    torch.cuda.set_per_process_memory_fraction(0.75, 0)
    torch.manual_seed(991)
    model, head = load_two_real_layers(BASE, torch.device("cuda", 0))
    ids = torch.randint(10, model.config.vocab_size - 10, (args.sequence_tokens,), device="cuda")
    ids[0] = 2
    positions = torch.arange(args.sequence_tokens - 256, args.sequence_tokens, device="cuda")
    results = {}
    for mode in ("baseline", "backward_save_on_cpu"):
        for parameter in model.parameters():
            parameter.grad = None
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        started = time.monotonic()
        with save_on_cpu(pin_memory=False):
            hidden = model(input_ids=ids.unsqueeze(0), use_cache=False,
                           kernel_options=FLEX_KERNEL_OPTIONS).last_hidden_state.squeeze(0)
            new = selected_logprobs(hidden, head, ids, positions, chunk_size=128,
                                    softcap=model.config.final_logit_softcapping)
        loss = clipped_grpo_loss(new, new.detach(), 1, clip_epsilon=0.2) / len(positions)
        torch.cuda.synchronize()
        forward_peak_allocated = torch.cuda.max_memory_allocated() / GIB
        forward_peak_reserved = torch.cuda.max_memory_reserved() / GIB
        torch.cuda.reset_peak_memory_stats()
        stats = {"cuda_bytes": 0, "cuda_tensors": 0}
        offload = save_on_cpu(pin_memory=False)

        def pack(tensor):
            if tensor.device.type == "cuda":
                stats["cuda_bytes"] += tensor.numel() * tensor.element_size()
                stats["cuda_tensors"] += 1
            return offload.pack_hook(tensor)

        backward_started = time.monotonic()
        if mode == "backward_save_on_cpu":
            with saved_tensors_hooks(pack, offload.unpack_hook):
                loss.backward()
        else:
            loss.backward()
        torch.cuda.synchronize()
        grads = {name: parameter.grad.detach().float().cpu().clone()
                 for name, parameter in model.named_parameters() if parameter.requires_grad}
        if any(not torch.isfinite(value).all() for value in grads.values()):
            raise RuntimeError("Nonfinite LoRA gradient")
        results[mode] = {
            "output": hidden.detach().float().cpu().clone(), "loss": loss.item(),
            "grads": grads,
            "forward_peak_allocated_gib": forward_peak_allocated,
            "forward_peak_reserved_gib": forward_peak_reserved,
            "backward_peak_allocated_gib": torch.cuda.max_memory_allocated() / GIB,
            "backward_peak_reserved_gib": torch.cuda.max_memory_reserved() / GIB,
            "backward_saved_host_gib": stats["cuda_bytes"] / GIB,
            "backward_saved_cuda_tensors": stats["cuda_tensors"],
            "backward_seconds": time.monotonic() - backward_started,
            "total_seconds": time.monotonic() - started,
            "host_available_gib": host_available_gib()}
        del hidden, new, loss
        torch.cuda.empty_cache()
        print(json.dumps({"event": "mode", "mode": mode, "sequence_tokens": args.sequence_tokens,
                          **{k: v for k, v in results[mode].items() if k not in ("output", "grads")}}),
              flush=True)
    baseline, candidate = results["baseline"], results["backward_save_on_cpu"]
    parity = {"output": metrics(candidate["output"], baseline["output"]),
              "gradients": {name: metrics(candidate["grads"][name], value)
                            for name, value in baseline["grads"].items()}}
    print(json.dumps({"event": "parity", "physical_gpu": args.physical_gpu,
                      "sequence_tokens": args.sequence_tokens, "layer_mapping": [0, 5],
                      "lora_rank": 32, "lora_alpha": 64, "parity": parity}), flush=True)


if __name__ == "__main__":
    main()
