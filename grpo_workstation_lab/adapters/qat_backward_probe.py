"""Lease-guarded six-rank short-context QAT FSDP2 forward/backward diagnostic."""

import argparse
from datetime import timedelta
import json
import os
from pathlib import Path
import resource
import sys
import time
import traceback

from qat_train import BASE, ROOT, init_qat_fsdp2_policy
from qat_load_probe import host_headroom_gib, require_lease, source_digest, verify_rank_gpu


TOKENS = 8
SELECTED_POSITIONS = (5, 7)


def dense_selected_reference(hidden, head, ids, positions, softcap):
    """Independent full-vocabulary log_softmax for two selected next tokens."""
    import torch

    states = hidden.index_select(0, positions - 1)
    # Keep the 5376 x vocabulary head BF16; promoting it to FP32 would add
    # several GiB and invalidate this bounded diagnostic.
    logits = torch.nn.functional.linear(states, head.weight).float()
    if softcap is not None:
        logits = torch.tanh(logits / softcap) * softcap
    return torch.log_softmax(logits, dim=-1).gather(
        1, ids.index_select(0, positions).unsqueeze(1)).squeeze(1)


def compare_reference(hidden, head, ids, positions, softcap, selected_fn,
                      *, logprob_tolerance=2e-2, gradient_tolerance=5e-2):
    """Check selected path values and d(loss)/d(hidden) against dense reference."""
    import torch

    selected = selected_fn(hidden, head, ids, positions, chunk_size=1, softcap=softcap)
    reference = dense_selected_reference(hidden, head, ids, positions, softcap)
    if not torch.isfinite(selected).all() or not torch.isfinite(reference).all():
        raise RuntimeError("Nonfinite selected-token log probability")
    value_delta = (selected.float() - reference.float()).abs().max().item()
    if value_delta > logprob_tolerance:
        raise RuntimeError(f"Selected log-probability mismatch: {value_delta} > {logprob_tolerance}")
    selected_loss = -selected.float().mean()
    reference_loss = -reference.float().mean()
    selected_grad = torch.autograd.grad(selected_loss, hidden, retain_graph=True)[0]
    reference_grad = torch.autograd.grad(reference_loss, hidden, retain_graph=True)[0]
    if not torch.isfinite(selected_grad).all() or not torch.isfinite(reference_grad).all():
        raise RuntimeError("Nonfinite hidden-state gradient")
    gradient_delta = (selected_grad.float() - reference_grad.float()).abs().max().item()
    gradient_scale = max(reference_grad.float().abs().max().item(), 1e-8)
    relative_delta = gradient_delta / gradient_scale
    if relative_delta > gradient_tolerance:
        raise RuntimeError(f"Selected hidden-gradient mismatch: {relative_delta} > {gradient_tolerance}")
    return selected_loss, {"selected_logprobs": selected.detach().float().tolist(),
                           "reference_logprobs": reference.detach().float().tolist(),
                           "max_abs_logprob_delta": value_delta,
                           "max_relative_hidden_gradient_delta": relative_delta,
                           "logprob_tolerance": logprob_tolerance,
                           "gradient_tolerance": gradient_tolerance}


def gradient_audit(policy) -> dict:
    import torch
    import torch.distributed as dist

    device = torch.device("cuda", torch.cuda.current_device())
    local = torch.zeros(5, dtype=torch.float64, device=device)
    # [q B sumsq, v B sumsq, A sumsq, frozen grad count, nonfinite grad count]
    for name, param in policy.named_parameters():
        grad = param.grad
        if not param.requires_grad:
            if grad is not None:
                local[3] += 1
            continue
        if grad is None:
            raise RuntimeError(f"Missing LoRA gradient: {name}")
        if not name.endswith(("lora_A.weight", "lora_B.weight")):
            raise RuntimeError(f"Unexpected trainable parameter: {name}")
        value = grad.to_local() if hasattr(grad, "to_local") else grad
        finite = torch.isfinite(value).all()
        if not bool(finite.item()):
            local[4] += 1
            continue
        squared = value.float().square().sum().double()
        if name.endswith("lora_A.weight"):
            local[2] += squared
        elif ".q_proj." in name:
            local[0] += squared
        elif ".v_proj." in name:
            local[1] += squared
        else:
            raise RuntimeError(f"Unexpected LoRA target: {name}")
    dist.all_reduce(local, op=dist.ReduceOp.SUM)
    if local[0] <= 0 or local[1] <= 0 or local[3] != 0 or local[4] != 0:
        raise RuntimeError(f"Invalid LoRA/frozen gradients: {local.tolist()}")
    # LoRA B starts at zero, so the first-step A gradient should be zero.
    if local[2] != 0:
        raise RuntimeError(f"Initial LoRA A gradient should be zero: {local[2].item()}")
    return {"q_lora_B_grad_norm": local[0].sqrt().item(),
            "v_lora_B_grad_norm": local[1].sqrt().item(),
            "lora_A_grad_norm": local[2].sqrt().item(),
            "frozen_base_parameters_with_grad": int(local[3].item()),
            "nonfinite_adapter_gradients": int(local[4].item())}


def stage(label, operation):
    import torch.distributed as dist

    result = None
    error = None
    try:
        result = operation()
    except Exception:
        error = traceback.format_exc(limit=8)
    errors = [None] * 6
    dist.all_gather_object(errors, error)
    if any(errors):
        raise RuntimeError(f"{label} failed: " + json.dumps(
            {rank: issue for rank, issue in enumerate(errors) if issue}))
    return result


def run(args):
    require_lease(args.base)
    import torch
    import torch.distributed as dist
    from torch.nn.attention import SDPBackend, sdpa_kernel

    if not torch.cuda.is_available() or torch.cuda.device_count() != 6:
        raise RuntimeError("Expected exactly six visible CUDA devices")
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    started = time.monotonic()
    dist.init_process_group("nccl", timeout=timedelta(minutes=20))
    try:
        if dist.get_world_size() != 6:
            raise RuntimeError("Expected six process-group ranks")

        def preflight():
            identity = verify_rank_gpu(rank)
            digest = source_digest(args.base)
            host_free = host_headroom_gib()
            gpu_free, _ = torch.cuda.mem_get_info(rank)
            if host_free < 80 or gpu_free / 2**30 < 18:
                raise RuntimeError(f"Insufficient headroom: host {host_free:.2f} GiB, GPU {gpu_free/2**30:.2f} GiB")
            return {"identity": identity, "digest": digest, "host_before_gib": host_free,
                    "gpu_before_gib": gpu_free / 2**30}

        before = stage("preflight", preflight)
        sys.path.insert(0, str(ROOT / "benchmarks"))
        import resum_training as resum
        policy = stage("meta construction", lambda: resum.make_policy(
            args.base, rank=32, alpha=64, attention_backend="sdpa"))
        torch.cuda.reset_peak_memory_stats(rank)
        policy, _ = stage("QAT FSDP2 load", lambda: init_qat_fsdp2_policy(policy, args.base))
        free_after_load, _ = torch.cuda.mem_get_info(rank)
        if free_after_load / 2**30 < 5:
            raise RuntimeError(f"Only {free_after_load/2**30:.2f} GiB free after load")
        if policy.config._attn_implementation != "sdpa":
            raise RuntimeError("Only PyTorch SDPA is qualified for this probe")
        if policy.config.final_logit_softcapping is None:
            raise RuntimeError("Expected Gemma 4 final logit softcap")
        policy.train()
        device = torch.device("cuda", rank)
        bos = policy.config.bos_token_id
        ids = torch.tensor([bos, 42, 43, 44, 45, 46, 47, 48], device=device, dtype=torch.long)
        if len(ids) != TOKENS or ids.max().item() >= policy.config.vocab_size:
            raise RuntimeError("Invalid diagnostic token IDs")
        positions = torch.tensor(SELECTED_POSITIONS, device=device, dtype=torch.long)

        def forward_backward():
            # Explicit math SDPA avoids silent flash/efficient kernel selection.
            with sdpa_kernel(backends=[SDPBackend.MATH]):
                hidden = policy(ids.unsqueeze(0)).squeeze(0)
                loss, parity = compare_reference(
                    hidden, policy.lm_head, ids, positions,
                    policy.config.final_logit_softcapping, resum.selected_logprobs)
                loss.backward()
            gradients = gradient_audit(policy)
            return {"loss": loss.detach().float().item(), "parity": parity,
                    "gradients": gradients}

        result = stage("short-context forward/backward", forward_backward)
        torch.cuda.synchronize(rank)
        gpu_free, _ = torch.cuda.mem_get_info(rank)
        return {"event": "qat_backward_probe", "status": "pass", "rank": rank,
                "gpu_identity": before["identity"],
                "source_sha256_from_manifest_unverified": before["digest"],
                "sequence_tokens": TOKENS, "selected_positions": SELECTED_POSITIONS,
                "attention_backend": "sdpa_math", "softcap": policy.config.final_logit_softcapping,
                **result,
                "elapsed_seconds": round(time.monotonic() - started, 3),
                "peak_cuda_allocated_gib": round(torch.cuda.max_memory_allocated(rank) / 2**30, 3),
                "peak_cuda_reserved_gib": round(torch.cuda.max_memory_reserved(rank) / 2**30, 3),
                "gpu_free_gib_before": round(before["gpu_before_gib"], 3),
                "gpu_free_gib_after": round(gpu_free / 2**30, 3),
                "host_available_gib_before": round(before["host_before_gib"], 3),
                "host_available_gib_after": round(host_headroom_gib(), 3),
                "process_peak_rss_gib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 / 2**30, 3),
                "optimizer_step": False}
    finally:
        dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=BASE)
    args = parser.parse_args()
    try:
        result = run(args)
    except Exception as exc:
        print(json.dumps({"event": "qat_backward_probe", "status": "failed",
                          "rank": os.environ.get("RANK"), "error": str(exc)}), flush=True)
        raise
    print(json.dumps(result, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
