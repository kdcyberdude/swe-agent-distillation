"""Guarded 1,025-token QAT root-FSDP math-SDPA diagnostic; no optimizer."""

import argparse
from datetime import timedelta
import json
import math
import os
from pathlib import Path
import resource
import sys
import time
import traceback

from qat_attention_root_probe import (check_collective_headroom, configure_gradient_checkpointing,
                                      inject_explicit_mask, mask_contract, phase)
from qat_backward_probe import dense_selected_reference, gradient_audit, stage
from qat_load_probe import host_headroom_gib, require_lease, source_digest, verify_rank_gpu
from qat_train import BASE, ROOT, init_qat_fsdp2_policy


LENGTH = 1025
SELECTED_POSITIONS = (1023, 1024)
MAX_SECONDS = 1800
CAP_GIB = {"5090": 21.0, "4090": 19.0}


def validate_args(args):
    if args.base.resolve() != BASE.resolve():
        raise ValueError("Only the exact local QAT checkpoint is permitted")
    if args.phase not in ("forward", "backward"):
        raise ValueError("Unknown phase")
    if not 1 <= args.max_seconds <= MAX_SECONDS:
        raise ValueError("max-seconds must be within 1..1800")
    if args.phase == "backward" and not args.forward_receipt:
        raise ValueError("Backward requires the independently reviewed forward receipt")
    if not args.output_dir:
        raise ValueError("An output directory for exclusive rank receipts is required")


def sampled_mask(mask, kind, *, is_causal=False, length=LENGTH):
    """Check the actual mask, or SDPA's implicit full causal path."""
    import torch

    if mask is None and kind == "full_attention":
        if is_causal is not True:
            raise RuntimeError("Full attention has no mask and no causal SDPA flag")
        return {str(query): {"representation": "implicit_sdpa_is_causal",
                             "first_allowed_key": 0, "last_allowed_key": query,
                             "allowed_key_count": query + 1, "key_0_allowed": True,
                             "key_1_allowed": True, "future_allowed_key_count": 0}
                for query in SELECTED_POSITIONS}
    if not isinstance(mask, torch.Tensor) or mask.ndim != 4 or tuple(mask.shape) != (1, 1, length, length):
        raise RuntimeError("Expected explicit dense sliding/causal [1,1,1025,1025] SDPA mask")
    rows = {}
    for query in SELECTED_POSITIONS:
        values = mask[0, 0, query].detach()
        if values.dtype == torch.bool:
            allowed = values
        elif values.is_floating_point():
            allowed = values == 0
            if not bool(((values == 0) | (values < -1e4)).all().item()):
                raise RuntimeError("Unexpected additive mask values")
        else:
            raise RuntimeError("Unsupported mask dtype")
        keys = torch.nonzero(allowed).flatten().cpu().tolist()
        first = max(0, query - 1024 + 1) if kind == "sliding_attention" else 0
        if keys != list(range(first, query + 1)):
            raise RuntimeError(f"Incorrect {kind} mask content at query {query}")
        rows[str(query)] = {"representation": "explicit_4d", "first_allowed_key": first, "last_allowed_key": query,
                            "allowed_key_count": len(keys), "key_0_allowed": 0 in keys,
                            "key_1_allowed": 1 in keys, "future_allowed_key_count": 0}
    return rows


def forward_receipt_gate(receipt, current_source_sha, rank=None):
    if (receipt.get("status") != "pass" or receipt.get("phase") != "forward" or
            receipt.get("sequence_tokens") != LENGTH or
            receipt.get("source_sha256_from_manifest_unverified") != current_source_sha or
            receipt.get("all_mask_layers_checked") != 60 or
            receipt.get("optimizer_step") is not False or
            receipt.get("max_abs_logprob_reference_delta", 1.0) > 0.02 or
            (rank is not None and receipt.get("rank") != rank)):
        raise RuntimeError("Forward receipt does not match the exact boundary contract")
    peak = receipt.get("peak_cuda_reserved_gib")
    if not isinstance(peak, (int, float)) or not math.isfinite(peak):
        raise RuntimeError("Forward receipt has no finite peak")
    # Backward reserves gradients and recompute work. This is a deliberately
    # conservative admission gate, not a guarantee that backward will fit.
    cap = receipt.get("allocator_guard", {}).get("allocator_cap_gib")
    if cap not in (19.0, 21.0) or peak + 4.0 > cap:
        raise RuntimeError("Forward peak leaves less than 4 GiB under this rank's allocator cap")


def collective_gate(dist, rank, label, min_gpu, min_host):
    row = phase(rank, label)
    row["host_free_gib"] = host_headroom_gib()
    rows = [None] * 6
    dist.all_gather_object(rows, row)
    check_collective_headroom(rows, minimum_gpu_gib=min_gpu, minimum_host_gib=min_host)


def run(args):
    validate_args(args)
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
        collective_gate(dist, rank, "before_allocator_cap", 18, 80)
        def cap_allocator():
            _, total = torch.cuda.mem_get_info(rank)
            total_gib = total / 2**30
            kind = "5090" if 31 <= total_gib <= 32 else "4090" if 23 <= total_gib <= 24 else None
            if kind is None:
                raise RuntimeError("Unexpected GPU capacity")
            torch.cuda.set_per_process_memory_fraction(CAP_GIB[kind] / total_gib, rank)
            return {"gpu_kind": kind, "allocator_cap_gib": CAP_GIB[kind]}
        guard = stage("allocator cap", cap_allocator)
        def preflight():
            return {"identity": verify_rank_gpu(rank), "source": source_digest(args.base)}
        source = stage("preflight", preflight)
        if args.phase == "backward":
            receipt = json.loads((args.forward_receipt / f"rank_{rank}.json").read_text())
            stage("forward receipt gate", lambda: forward_receipt_gate(receipt, source["source"], rank))
        sys.path.insert(0, str(ROOT / "benchmarks"))
        import resum_training as resum
        policy = stage("meta construction", lambda: resum.make_policy(
            args.base, rank=32, alpha=64, attention_backend="sdpa"))
        policy, _ = stage("QAT FSDP2 load", lambda: init_qat_fsdp2_policy(policy, args.base))
        collective_gate(dist, rank, "after_load", 7, 40)
        contract = mask_contract(policy.config)
        if policy.config.final_logit_softcapping != 30.0 or policy.config._attn_implementation != "sdpa":
            raise RuntimeError("Unexpected attention or logit configuration")
        policy.train()
        # No checkpointing in the admission forward; backward uses a separately
        # reviewed checkpointed route because saved math attention is quadratic.
        checkpointing = configure_gradient_checkpointing(policy, disabled=args.phase == "forward")
        device = torch.device("cuda", rank)
        ids = torch.arange(LENGTH, device=device, dtype=torch.long) % (policy.config.vocab_size - 1) + 1
        ids[0] = policy.config.bos_token_id
        input_mask = torch.ones((1, LENGTH), device=device, dtype=torch.long)
        positions = torch.tensor(SELECTED_POSITIONS, device=device)
        seen = []
        snapshots = {}
        text_seen = []
        handles = [policy.text_model.register_forward_pre_hook(
            inject_explicit_mask(ids.unsqueeze(0), input_mask, text_seen), with_kwargs=True)]
        for index, layer in enumerate(policy.text_model.layers):
            def capture(_module, _inputs, kwargs, *, index=index):
                kind = policy.config.layer_types[index]
                sample = sampled_mask(kwargs.get("attention_mask"), kind,
                                      is_causal=_module.is_causal)
                seen.append(index)
                if kind not in snapshots:
                    snapshots[kind] = {"layer_index": index, "positions": sample}
                if index in (0, 59):
                    phase(rank, f"attention_layer_{index}_enter")
            handles.append(layer.self_attn.register_forward_pre_hook(capture, with_kwargs=True))
        try:
            for param in policy.parameters():
                param.grad = None
            torch.cuda.reset_peak_memory_stats(rank)
            collective_gate(dist, rank, "before_root_forward", 7, 40)
            if time.monotonic() - started >= args.max_seconds:
                raise TimeoutError("Deadline before forward")
            tick = time.monotonic()
            with sdpa_kernel(backends=[SDPBackend.MATH]):
                hidden = policy(ids.unsqueeze(0)).squeeze(0)
                if hidden.shape != (LENGTH, policy.config.hidden_size) or text_seen != [True]:
                    raise RuntimeError("Unexpected root output or text-model invocation")
                if seen != list(range(60)) or set(snapshots) != {"sliding_attention", "full_attention"}:
                    raise RuntimeError("Incomplete attention-mask checks")
                phase(rank, "after_root_forward")
                selected = resum.selected_logprobs(hidden, policy.lm_head, ids, positions,
                                                    chunk_size=1, softcap=30.0)
                with torch.no_grad():
                    reference = dense_selected_reference(hidden.detach(), policy.lm_head, ids, positions, 30.0)
                delta = (selected.detach().float() - reference.float()).abs().max().item()
                if not bool(torch.isfinite(selected).all().item()) or delta > 0.02:
                    raise RuntimeError(f"Selected logprob reference error: {delta}")
                loss = -selected.float().mean()
                phase(rank, "after_selected_logprobs")
                forward_seconds = time.monotonic() - tick
                gradients = None
                if args.phase == "backward":
                    collective_gate(dist, rank, "before_backward", 3, 40)
                    loss.backward()
                    phase(rank, "after_backward")
                    gradients = gradient_audit(policy)
                else:
                    if any(param.grad is not None for param in policy.parameters()):
                        raise RuntimeError("Forward-only phase unexpectedly populated gradients")
            torch.cuda.synchronize(rank)
            collective_gate(dist, rank, "after_phase", 2, 40)
            if time.monotonic() - started >= args.max_seconds:
                raise TimeoutError("Probe exceeded 1,800-second deadline")
            return {"event": "qat_attention_1025_probe", "status": "pass", "phase": args.phase,
                    "rank": rank, "sequence_tokens": LENGTH, "selected_positions": SELECTED_POSITIONS,
                    "source_sha256_from_manifest_unverified": source["source"],
                    "gpu_identity": source["identity"], "allocator_guard": guard,
                    "attention_mask_contract": contract, "sampled_masks": snapshots,
                    "all_mask_layers_checked": len(seen), "gradient_checkpointing": checkpointing,
                    "selected_logprobs": selected.detach().float().cpu().tolist(),
                    "reference_logprobs": reference.detach().float().cpu().tolist(),
                    "max_abs_logprob_reference_delta": delta, "loss": loss.detach().float().item(),
                    "gradients": gradients, "forward_seconds": forward_seconds,
                    "elapsed_seconds": time.monotonic() - started,
                    "peak_cuda_reserved_gib": torch.cuda.max_memory_reserved(rank) / 2**30,
                    "process_peak_rss_gib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 / 2**30,
                    "optimizer_step": False, "full_65536_qualified": False}
        finally:
            for handle in handles:
                handle.remove()
    finally:
        dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument("--phase", choices=("forward", "backward"), required=True)
    parser.add_argument("--forward-receipt", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-seconds", type=int, default=MAX_SECONDS)
    args = parser.parse_args()
    try:
        result = run(args)
        args.output_dir.mkdir(parents=True, exist_ok=True)
        with (args.output_dir / f"rank_{result['rank']}.json").open("x") as handle:
            json.dump(result, handle, indent=2, sort_keys=True)
            handle.write("\n")
        print(json.dumps(result, sort_keys=True), flush=True)
    except Exception as exc:
        print(json.dumps({"event": "qat_attention_1025_probe", "status": "failed",
                          "rank": os.environ.get("RANK"), "phase": args.phase,
                          "error": str(exc), "traceback": traceback.format_exc(limit=8)}), flush=True)
        raise


if __name__ == "__main__":
    main()
