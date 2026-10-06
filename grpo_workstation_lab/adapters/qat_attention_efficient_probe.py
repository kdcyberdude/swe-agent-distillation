"""One leased eight-token FlexAttention root-policy forward/backward diagnostic."""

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

from qat_attention_root_probe import (collective_memory_gate, mask_contract,
                                      phase, selected_positions)
from qat_backward_probe import gradient_audit, stage
from qat_load_probe import require_lease, source_digest, verify_rank_gpu
from qat_train import BASE, ROOT, init_qat_fsdp2_policy


LENGTH = 8
MAX_SECONDS = 1800
REFERENCE_LOGPROBS = {
    "5090": (-18.833200454711914, -16.64078712463379),
    "4090": (-18.927379608154297, -16.81850814819336),
}
MEAN_ABS_LIMIT = 0.02
MAX_ABS_LIMIT = 0.10
ROOT_LOG_SHA256 = "754f5f6e82477e461fdb9a85cf440867e631b3dc91971d47fce4801df47db118"


def validate_args(args):
    if args.base.resolve() != BASE.resolve():
        raise ValueError("Only the exact local QAT checkpoint is permitted")
    if args.max_seconds < 1 or args.max_seconds > MAX_SECONDS:
        raise ValueError("max-seconds must be within 1..1800")


def compare_to_root(values, architecture):
    if len(values) != 2 or architecture not in REFERENCE_LOGPROBS:
        raise ValueError("Expected two scores and a known GPU architecture")
    deltas = [abs(value - target) for value, target in zip(values, REFERENCE_LOGPROBS[architecture])]
    return {"reference_logprobs": REFERENCE_LOGPROBS[architecture], "absolute_deltas": deltas,
            "mean_abs_delta": sum(deltas) / 2, "max_abs_delta": max(deltas),
            "mean_abs_limit": MEAN_ABS_LIMIT, "max_abs_limit": MAX_ABS_LIMIT,
            "provisional_screen_pass": sum(deltas) / 2 <= MEAN_ABS_LIMIT and max(deltas) <= MAX_ABS_LIMIT}


def check_masks(seen, expected_types):
    if len(seen) != 60 or [row["index"] for row in seen] != list(range(60)):
        raise RuntimeError("Incomplete or reordered attention hooks")
    for row, kind in zip(seen, expected_types):
        if row["layer_type"] != kind or row["mask_type"] != "BlockMask":
            raise RuntimeError(f"Flex mask mismatch at layer {row['index']}: {row}")


def inject_flex_mask(expected_ids, mask, seen, kernel_options):
    """Preserve Policy.forward's Flex kwargs while adding the explicit 2D mask."""
    def hook(_module, args, kwargs):
        import torch

        if (args or set(kwargs) != {"input_ids", "use_cache", "kernel_options"} or
                kwargs["use_cache"] is not False or
                kwargs["kernel_options"] != kernel_options or
                not torch.equal(kwargs["input_ids"], expected_ids)):
            raise RuntimeError("Unexpected root-to-Flex-text-model call")
        if seen:
            raise RuntimeError("Text model called more than once")
        seen.append(True)
        return args, {**kwargs, "attention_mask": mask}
    return hook


def run(args):
    validate_args(args)
    require_lease(args.base)
    import torch
    import torch.distributed as dist

    if not torch.cuda.is_available() or torch.cuda.device_count() != 6:
        raise RuntimeError("Expected exactly six visible CUDA devices")
    rank = int(os.environ["LOCAL_RANK"])
    architecture = "5090" if rank in (0, 1, 5) else "4090"
    torch.cuda.set_device(rank)
    started = time.monotonic()
    dist.init_process_group("nccl", timeout=timedelta(minutes=20))
    try:
        if dist.get_world_size() != 6:
            raise RuntimeError("Expected six process-group ranks")
        collective_memory_gate(dist, rank, "before_load", minimum_gpu_gib=18,
                               minimum_host_gib=80)

        def preflight():
            identity = verify_rank_gpu(rank)
            digest = source_digest(args.base)
            _, total = torch.cuda.mem_get_info(rank)
            total_gib = total / 2**30
            if architecture == "5090" and not 31 <= total_gib <= 32:
                raise RuntimeError("Unexpected 5090 capacity")
            if architecture == "4090" and not 23 <= total_gib <= 24:
                raise RuntimeError("Unexpected 4090 capacity")
            root_log = ROOT / "grpo_workstation_lab/experiments/Q0A8ROOT/unit.log"
            if hashlib.sha256(root_log.read_bytes()).hexdigest() != ROOT_LOG_SHA256:
                raise RuntimeError("Q0A8ROOT baseline log changed")
            return {"gpu_identity": identity, "source_sha256_from_manifest_unverified": digest,
                    "root_log_sha256": ROOT_LOG_SHA256}

        before = stage("preflight", preflight)
        def allocator_guard():
            _, total = torch.cuda.mem_get_info(rank)
            cap_gib = 21 if architecture == "5090" else 19
            torch.cuda.set_per_process_memory_fraction(cap_gib * 2**30 / total, rank)
            return cap_gib

        allocator_cap_gib = stage("allocator guard", allocator_guard)
        sys.path.insert(0, str(ROOT / "benchmarks"))
        import resum_training as resum
        from transformers.integrations import flex_attention as flex_module

        policy = stage("meta construction", lambda: resum.make_policy(
            args.base, rank=32, alpha=64, attention_backend="flex_attention"))
        policy, _ = stage("QAT FSDP2 load", lambda: init_qat_fsdp2_policy(policy, args.base))
        collective_memory_gate(dist, rank, "after_load", minimum_gpu_gib=7,
                               minimum_host_gib=40)
        topology = mask_contract(policy.config)
        if policy.config._attn_implementation != "flex_attention" or policy.config.final_logit_softcapping != 30.0:
            raise RuntimeError("Expected FlexAttention and Gemma4 softcap 30")
        if policy.config.attention_dropout != 0:
            raise RuntimeError("FlexAttention cannot train with attention dropout")
        policy.train()
        if policy.text_model.is_gradient_checkpointing:
            raise RuntimeError("Eight-token comparison requires checkpointing off")
        device = torch.device("cuda", rank)
        ids = torch.arange(LENGTH, device=device, dtype=torch.long) % (policy.config.vocab_size - 1) + 1
        ids[0] = policy.config.bos_token_id
        expected_ids = ids.unsqueeze(0)
        input_mask = torch.ones_like(expected_ids)
        positions = torch.tensor(selected_positions(LENGTH), device=device)
        seen = []
        text_seen = []
        kernel_calls = []
        handles = [policy.text_model.register_forward_pre_hook(
            inject_flex_mask(expected_ids, input_mask, text_seen, resum.FLEX_KERNEL_OPTIONS),
            with_kwargs=True)]
        for index, layer in enumerate(policy.text_model.layers):
            def capture(_module, _inputs, kwargs, *, index=index):
                seen.append({"index": index, "layer_type": policy.config.layer_types[index],
                             "mask_type": type(kwargs.get("attention_mask")).__name__})
            handles.append(layer.self_attn.register_forward_pre_hook(capture, with_kwargs=True))
        original_flex = flex_module.compile_friendly_flex_attention

        def flex_receipt(query, key, value, training=False, **kwargs):
            kernel_calls.append({"query_shape": list(query.shape),
                                 "mask_type": type(kwargs.get("block_mask")).__name__,
                                 "kernel_options": kwargs.get("kernel_options"),
                                 "training": training})
            return original_flex(query, key, value, training=training, **kwargs)

        flex_module.compile_friendly_flex_attention = flex_receipt
        try:
            torch.cuda.reset_peak_memory_stats(rank)
            collective_memory_gate(dist, rank, "before_forward", minimum_gpu_gib=7,
                                   minimum_host_gib=40)
            tick = time.monotonic()

            def forward():
                hidden = policy(expected_ids).squeeze(0)
                if text_seen != [True] or hidden.shape != (LENGTH, policy.config.hidden_size):
                    raise RuntimeError("Root path or explicit mask injection changed")
                check_masks(seen, policy.config.layer_types)
                if len(kernel_calls) != 60 or any(
                        row["mask_type"] != "BlockMask" or
                        row["kernel_options"] != resum.FLEX_KERNEL_OPTIONS or
                        not row["training"] for row in kernel_calls):
                    raise RuntimeError("Flex kernel path/options incomplete")
                if not torch.isfinite(hidden).all():
                    raise RuntimeError("Nonfinite hidden states")
                selected = resum.selected_logprobs(hidden, policy.lm_head, ids, positions,
                                                    chunk_size=1, softcap=30.0)
                if not torch.isfinite(selected).all():
                    raise RuntimeError("Nonfinite selected log probabilities")
                return -selected.float().mean(), selected.detach().float().tolist()

            loss, selected_values = stage("Flex forward", forward)
            phase(rank, "after_forward")
            forward_seconds = time.monotonic() - tick
            collective_memory_gate(dist, rank, "before_backward", minimum_gpu_gib=2,
                                   minimum_host_gib=40)
            stage("Flex backward", loss.backward)
            phase(rank, "after_backward")
            collective_memory_gate(dist, rank, "after_backward", minimum_gpu_gib=2,
                                   minimum_host_gib=40)
            backward_seconds = time.monotonic() - tick - forward_seconds
            audit = gradient_audit(policy)
            parity = compare_to_root(selected_values, architecture)
            if time.monotonic() - started > args.max_seconds:
                raise TimeoutError("Exceeded internal deadline")
            free, _ = torch.cuda.mem_get_info(rank)
            result = {"event": "qat_attention_efficient_probe", "rank": rank,
                      "status": "pass" if parity["provisional_screen_pass"] else "numerical_screen_failed",
                      "architecture": architecture, "source": before, "sequence_tokens": LENGTH,
                      "selected_positions": list(selected_positions(LENGTH)),
                      "attention_backend": "flex_attention", "mask_contract": topology,
                      "allocator_cap_gib": allocator_cap_gib,
                      "mask_types": {kind: "BlockMask" for kind in set(policy.config.layer_types)},
                      "flex_kernel_options": resum.FLEX_KERNEL_OPTIONS,
                      "kernel_call_count": len(kernel_calls), "selected_logprobs": selected_values,
                      "parity_to_Q0A8ROOT": parity, "loss": loss.detach().item(),
                      "gradient_audit": audit, "forward_seconds": forward_seconds,
                      "backward_seconds": backward_seconds,
                      "peak_cuda_allocated_gib": torch.cuda.max_memory_allocated(rank) / 2**30,
                      "peak_cuda_reserved_gib": torch.cuda.max_memory_reserved(rank) / 2**30,
                      "gpu_free_after_gib": free / 2**30,
                      "elapsed_seconds": time.monotonic() - started,
                      "process_peak_rss_gib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 / 2**30,
                      "optimizer_step": False, "long_context_qualified": False}
            return result
        finally:
            flex_module.compile_friendly_flex_attention = original_flex
            for handle in handles:
                handle.remove()
    finally:
        dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument("--max-seconds", type=int, default=MAX_SECONDS)
    args = parser.parse_args()
    try:
        result = run(args)
        print(json.dumps(result, sort_keys=True), flush=True)
        if result["status"] != "pass":
            raise RuntimeError("Flex selected-logprob numerical screen failed")
    except Exception as exc:
        print(json.dumps({"event": "qat_attention_efficient_probe", "rank": os.environ.get("RANK"),
                          "status": "failed", "error": str(exc),
                          "traceback": traceback.format_exc(limit=8)}), flush=True)
        raise


if __name__ == "__main__":
    main()
