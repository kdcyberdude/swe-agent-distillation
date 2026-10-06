"""Lease-guarded six-rank, eight-token QAT architecture forward diagnostic."""

import argparse
from datetime import timedelta
import hashlib
import json
import os
from pathlib import Path
import resource
import sys
import time
import traceback

from qat_backward_probe import SELECTED_POSITIONS, TOKENS
from qat_load_probe import host_headroom_gib, require_lease, source_digest, verify_rank_gpu
from qat_train import BASE, ROOT, init_qat_fsdp2_policy


RANK_ARCH = ("5090", "5090", "4090", "4090", "4090", "5090")
ABS_SCREEN = 1e-3  # Diagnostic only; not a policy-parity acceptance tolerance.


def stage_names(layer_count=60):
    names = ["embedding"]
    for index in range(layer_count):
        names.extend((f"layer_{index:02d}.attention", f"layer_{index:02d}.mlp",
                      f"layer_{index:02d}.output"))
    names.append("final_norm")
    return names


def selected_tensor(output):
    """Attention returns (states, weights); other instrumented modules return states."""
    value = output[0] if isinstance(output, tuple) else output
    if value.ndim != 3 or value.shape[0] != 1 or value.shape[1] != TOKENS:
        raise ValueError(f"Unexpected activation shape: {tuple(value.shape)}")
    return value[:, (SELECTED_POSITIONS[0] - 1, SELECTED_POSITIONS[1] - 1), :]


def tensor_sha(tensor):
    import torch

    value = tensor.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes()
    return hashlib.sha256(value).hexdigest()


def weight_sentinel(weight):
    """Small exact BF16/FP32 tiles of an assembled frozen weight, not its shard."""
    if weight.ndim != 2 or min(weight.shape) < 16:
        raise ValueError("Expected a two-dimensional projection weight")
    tiles = (weight[:16, :16], weight[-16:, -16:])
    return {"shape": list(weight.shape), "dtype": str(weight.dtype),
            "tile_sha256": [tensor_sha(tile) for tile in tiles]}


def pair_metrics(traces, names, rank_arch=RANK_ARCH, abs_screen=ABS_SCREEN):
    """All pair and stage differences; traces are rank, stage, position, width."""
    import torch

    if traces.ndim != 4 or traces.shape[:3] != (6, len(names), 2):
        raise ValueError("Expected six complete two-position rank traces")
    values = traces.float()
    pairs = []
    for left in range(6):
        for right in range(left + 1, 6):
            diff = values[left] - values[right]
            max_abs = diff.abs().amax(dim=(1, 2))
            rms = diff.square().mean(dim=(1, 2)).sqrt()
            scale = values[left].square().mean(dim=(1, 2)).sqrt().clamp_min(1e-12)
            first_exact = next((name for name, x in zip(names, max_abs) if x.item() > 0), None)
            first_screen = next((name for name, x in zip(names, max_abs)
                                 if x.item() > abs_screen), None)
            pairs.append({"ranks": [left, right],
                          "group": ("same_" + rank_arch[left] if rank_arch[left] == rank_arch[right]
                                    else "cross_arch"),
                          "first_nonzero_stage": first_exact,
                          "first_above_abs_screen_stage": first_screen,
                          "stages": [{"name": name, "max_abs": float(ma), "rms": float(r),
                                      "relative_rms_to_left": float(r / s)}
                                     for name, ma, r, s in zip(names, max_abs, rms, scale)]})
    return pairs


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
            if rank == 0 and (not args.output.parent.is_dir() or args.output.exists()):
                raise RuntimeError(f"Output parent must exist and result must be new: {args.output}")
            identity = verify_rank_gpu(rank)
            digest = source_digest(args.base)
            host_free = host_headroom_gib()
            gpu_free, _ = torch.cuda.mem_get_info(rank)
            if host_free < 80 or gpu_free / 2**30 < 18:
                raise RuntimeError(f"Insufficient headroom: host {host_free:.2f} GiB, GPU {gpu_free/2**30:.2f} GiB")
            return {"identity": identity, "digest": digest, "host_before_gib": host_free,
                    "gpu_before_gib": gpu_free / 2**30}

        before = synchronized_stage("preflight", preflight)
        sys.path.insert(0, str(ROOT / "benchmarks"))
        import resum_training as resum
        policy = synchronized_stage("meta construction", lambda: resum.make_policy(
            args.base, rank=32, alpha=64, attention_backend="sdpa"))
        torch.cuda.reset_peak_memory_stats(rank)
        policy, _ = synchronized_stage("QAT FSDP2 load", lambda: init_qat_fsdp2_policy(policy, args.base))
        free_after_load, _ = torch.cuda.mem_get_info(rank)
        if free_after_load / 2**30 < 5:
            raise RuntimeError(f"Only {free_after_load/2**30:.2f} GiB free after load")
        if len(policy.text_model.layers) != 60 or policy.config._attn_implementation != "sdpa":
            raise RuntimeError("Expected 60 layers and PyTorch SDPA")
        softcap = policy.config.final_logit_softcapping
        if softcap != 30.0:
            raise RuntimeError(f"Unexpected Gemma 4 final logit softcap: {softcap}")
        policy.train()  # Match Q0B's mode; no backward or optimizer is created.
        names = stage_names()
        captures = {}
        weights = {}
        adapter_nonzero = []
        hooks = []

        def capture(name):
            def hook(_module, _input, output):
                if name in captures:
                    raise RuntimeError(f"Duplicate activation capture: {name}")
                captures[name] = selected_tensor(output).detach().squeeze(0).clone()
            return hook

        def capture_weight(name):
            def hook(module, _input):
                weights[name] = weight_sentinel(module.weight)
            return hook

        hooks.append(policy.text_model.embed_tokens.register_forward_hook(capture("embedding")))
        expected_adapter_tensors = 0
        for index, layer in enumerate(policy.text_model.layers):
            for part, module in (("attention", layer.self_attn), ("mlp", layer.mlp),
                                 ("output", layer)):
                hooks.append(module.register_forward_hook(capture(f"layer_{index:02d}.{part}")))
            for projection in ("q_proj", "v_proj"):
                lora = getattr(layer.self_attn, projection)
                if not hasattr(lora, "lora_B"):
                    continue
                expected_adapter_tensors += 1
                hooks.append(lora.lora_B.register_forward_pre_hook(
                    lambda module, _input: adapter_nonzero.append(torch.count_nonzero(module.weight.detach()))))
                if (index, projection) in ((0, "q_proj"), (0, "v_proj"),
                                           (59, "q_proj"), (58, "v_proj")):
                    hooks.append(lora.base_layer.register_forward_pre_hook(
                        capture_weight(f"layer_{index:02d}.{projection}")))
        hooks.append(policy.text_model.norm.register_forward_hook(capture("final_norm")))
        device = torch.device("cuda", rank)
        ids = torch.tensor([policy.config.bos_token_id, 42, 43, 44, 45, 46, 47, 48],
                           device=device, dtype=torch.long)
        positions = torch.tensor(SELECTED_POSITIONS, device=device, dtype=torch.long)

        def forward():
            try:
                with torch.no_grad(), sdpa_kernel(backends=[SDPBackend.MATH]):
                    hidden = policy(ids.unsqueeze(0)).squeeze(0)
                    if list(captures) != names:
                        raise RuntimeError("Missing or reordered activation hooks")
                    if (expected_adapter_tensors != 110 or len(adapter_nonzero) != 110
                            or int(torch.stack(adapter_nonzero).sum()) != 0):
                        raise RuntimeError("LoRA B weights are not all zero")
                    if len(weights) != 4:
                        raise RuntimeError("Missing assembled frozen projection sentinels")
                    head = policy.lm_head.weight
                    if head is not policy.text_model.embed_tokens.weight:
                        raise RuntimeError("Embedding and head are not tied")
                    weights["tied_head_rows"] = {"shape": list(head.shape), "dtype": str(head.dtype),
                                                 "sha256": tensor_sha(head.index_select(0, ids))}
                    states = hidden.index_select(0, positions - 1)
                    logits = torch.nn.functional.linear(states, head).float()
                    raw = logits.gather(1, ids.index_select(0, positions).unsqueeze(1)).squeeze(1)
                    logits = torch.tanh(logits / softcap) * softcap
                    logprobs = torch.log_softmax(logits, dim=-1).gather(
                        1, ids.index_select(0, positions).unsqueeze(1)).squeeze(1)
                    trace = torch.stack([captures[name] for name in names]).contiguous()
                    if not torch.isfinite(trace).all() or not torch.isfinite(logprobs).all():
                        raise RuntimeError("Nonfinite activation or log probability")
                    return trace, raw.tolist(), logprobs.tolist()
            finally:
                for hook in hooks:
                    hook.remove()

        trace, raw, logprobs = synchronized_stage("forward", forward)
        activation_summaries = [
            {"name": name, "sha256": tensor_sha(value),
             "rms": value.float().square().mean().sqrt().item(),
             "max_abs": value.float().abs().max().item()}
            for name, value in zip(names, trace)]
        traces = [torch.empty_like(trace) for _ in range(6)]
        dist.all_gather(traces, trace)
        torch.cuda.synchronize(rank)
        gpu_free, _ = torch.cuda.mem_get_info(rank)
        local = {"rank": rank, "architecture": RANK_ARCH[rank], "gpu_identity": before["identity"],
                 "source_sha256_from_manifest_unverified": before["digest"],
                 "weight_sentinels": weights, "zero_lora_B_weight_tensors": expected_adapter_tensors,
                 "activation_summaries": activation_summaries,
                 "selected_raw_logits": raw, "selected_logprobs": logprobs,
                 "elapsed_seconds": round(time.monotonic() - started, 3),
                 "peak_cuda_allocated_gib": round(torch.cuda.max_memory_allocated(rank) / 2**30, 3),
                 "peak_cuda_reserved_gib": round(torch.cuda.max_memory_reserved(rank) / 2**30, 3),
                 "gpu_free_gib_before": round(before["gpu_before_gib"], 3),
                 "gpu_free_gib_after": round(gpu_free / 2**30, 3),
                 "host_available_gib_before": round(before["host_before_gib"], 3),
                 "host_available_gib_after": round(host_headroom_gib(), 3),
                 "process_peak_rss_gib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 / 2**30, 3),
                 "matmul_precision": torch.get_float32_matmul_precision(),
                 "cuda_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
                 "cuda_allow_bf16_reduced_precision_reduction": torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
                 "cuda_capability": list(torch.cuda.get_device_capability(rank)),
                 "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
                 "optimizer_step": False}
        records = [None] * 6
        dist.all_gather_object(records, local)
        if rank == 0:
            sentinels_match = all(record["weight_sentinels"] == records[0]["weight_sentinels"]
                                  for record in records[1:])
            result = {"event": "qat_arch_parity", "status": "pass" if sentinels_match else "failed",
                      "sequence_tokens": TOKENS,
                      "selected_positions": list(SELECTED_POSITIONS), "softcap": softcap,
                      "attention_backend": "sdpa_math", "rank": 32, "alpha": 64,
                      "base_frozen": True, "adapter_update": False, "optimizer_step": False,
                      "abs_screen_diagnostic_only": ABS_SCREEN,
                      "frozen_weight_sentinels_match": sentinels_match,
                      "ranks": records, "stage_names": names,
                      "pairs": pair_metrics(torch.stack(traces).cpu(), names)}
            with args.output.open("x") as output:
                json.dump(result, output, sort_keys=True)
                output.write("\n")
            print(json.dumps({"event": "qat_arch_parity", "status": result["status"],
                              "output": str(args.output.resolve()),
                              "output_sha256": hashlib.sha256(args.output.read_bytes()).hexdigest(),
                              "rank_count": len(records), "stage_count": len(names),
                              "frozen_weight_sentinels_match": sentinels_match}), flush=True)
            if not sentinels_match:
                raise RuntimeError("Frozen weight sentinels differ across ranks")
        return local
    finally:
        dist.destroy_process_group()


def synchronized_stage(label, operation):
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        run(args)
    except Exception as exc:
        print(json.dumps({"event": "qat_arch_parity", "status": "failed",
                          "rank": os.environ.get("RANK"), "error": str(exc)}), flush=True)
        raise


if __name__ == "__main__":
    main()
