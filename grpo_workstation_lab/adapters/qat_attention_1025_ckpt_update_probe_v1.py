"""Prospective 1025-token synthetic checkpointed update/export/resume diagnostic.

CKPTBACK0's frozen forward/backward path and receipt gate are reused at runtime.
The selected-score loss is synthetic, not a real K=6 GRPO objective.
"""

import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import random
import time

import qat_attention_1025_ckpt_back_probe_v1 as backward
import qat_attention_1025_probe as base
from qat_full_update import assert_frozen_base, frozen_base_fingerprints
from qat_load_probe import host_headroom_gib
from qat_optimizer_probe import (LEARNING_RATE, adapter_digest, assert_first_step,
                                 assert_optimizer_restored)


OUTPUT = backward.LAB / "experiments/Q0A1025CKPTUPDATE0"
CHECKPOINT = OUTPUT / "checkpoint"
PARTIAL = OUTPUT / "checkpoint.partial"
BACKWARD_MANIFEST_SHA256 = "a39721860af109f8f354ea5b1789b5f2f34d278de560ef44851d7a21f3a99347"
BACKWARD_SHA256 = (
    "5eb056ed8fefcf189e84fdb72c433ef42266f17166c4956e2676b633ae1f19d1",
    "00ac8384fc9c817a1b0e7d81d03ff060fc402571516f6435504826619248e449",
    "e4286b138e7a47fa501460e457173a58ec54a50b0403a1c55b4fd80890acdb4d",
    "f91922553723ccb7ffb40ca5f9bfc476086a00fd2210817547b1c2fa4e3bf870",
    "aa12ef1f03f28eddba05f1128754ed888a947cd148b1d45d98687fdbf26ab51e",
    "4aa0dc88d11e25176ef7609102b00ce560e43454e315f020979c9c7f6259acf8",
)


def validate_args(args):
    if (args.base.resolve() != backward.MODEL.resolve()
            or args.forward_receipt.resolve() != backward.FORWARD.resolve()
            or args.output_dir.resolve() != OUTPUT.resolve()
            or args.phase != "backward" or args.max_seconds != 900):
        raise ValueError("Only exact Q0A1025CKPTUPDATE0 arguments are permitted")
    if CHECKPOINT.exists() or PARTIAL.exists():
        raise FileExistsError("Update checkpoint or partial output already exists")
    if backward.sha256(backward.OUTPUT / "manifest.json") != BACKWARD_MANIFEST_SHA256:
        raise ValueError("CKPTBACK0 manifest changed")
    for rank, digest in enumerate(BACKWARD_SHA256):
        path = backward.OUTPUT / f"rank_{rank}.json"
        if backward.sha256(path) != digest:
            raise ValueError(f"CKPTBACK0 rank {rank} receipt changed")
        row = json.loads(path.read_text())
        if (row.get("rank") != rank or row.get("status") != "pass"
                or row.get("phase") != "backward" or row.get("optimizer_step") is not False
                or row.get("observed_is_gradient_checkpointing") is not True
                or row.get("forward_receipt_sha256") != backward.FORWARD_SHA256[rank]
                or row.get("source_sha256_from_manifest_unverified") != backward.MODEL_SHA256):
            raise ValueError(f"CKPTBACK0 rank {rank} receipt contract changed")


def phase_gate(rank, name, *, minimum_gpu_gib=3.0):
    import torch
    import torch.distributed as dist

    free = torch.cuda.mem_get_info(rank)[0] / 2**30
    reserved = torch.cuda.memory_reserved(rank) / 2**30
    host = host_headroom_gib()
    cap = backward.CAP_GIB["5090" if rank in (0, 1, 5) else "4090"]
    local = torch.tensor([free, cap - reserved, host], dtype=torch.float64, device=rank)
    dist.all_reduce(local, op=dist.ReduceOp.MIN)
    row = {"event": "update_phase", "phase": name, "rank": rank,
           "gpu_free_gib": free, "cuda_reserved_gib": reserved,
           "allocator_cap_gib": cap, "host_available_gib": host,
           "min_gpu_free_gib": local[0].item(), "min_cap_margin_gib": local[1].item(),
           "min_host_available_gib": local[2].item(), "monotonic_ns": time.monotonic_ns()}
    with (OUTPUT / f"memory_rank_{rank}.jsonl").open("a") as stream:
        stream.write(json.dumps(row, sort_keys=True) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    if (local[0] < minimum_gpu_gib or local[1] <= 0 or local[2] < 40
            or not bool(torch.isfinite(local).all().item())):
        raise RuntimeError(f"Unsafe {name} memory reserve or allocator margin")
    return row


def trace(rank, event):
    with (OUTPUT / f"trace_rank_{rank}.jsonl").open("a") as stream:
        stream.write(json.dumps({"rank": rank, "boundary": "backward_progress",
                                 "event": event, "monotonic_ns": time.monotonic_ns()}) + "\n")
        stream.flush()


def selected_1025(policy, rank):
    import torch
    import resum_training as resum

    ids = torch.arange(base.LENGTH, device=rank, dtype=torch.long) % (policy.config.vocab_size - 1) + 1
    ids[0] = policy.config.bos_token_id
    positions = torch.tensor(base.SELECTED_POSITIONS, device=rank)
    with torch.no_grad():
        hidden = policy(ids.unsqueeze(0)).squeeze(0)
        scores = resum.selected_logprobs(hidden, policy.lm_head, ids, positions,
                                         chunk_size=1, softcap=30.0)
    if not bool(torch.isfinite(scores).all().item()):
        raise RuntimeError("Nonfinite post-update selected scores")
    return scores.detach().float().cpu()


def repeatable_exact_mask(expected_ids, mask, seen):
    """Allow original 1025 forward plus two identical post-update score calls."""
    import torch

    calls = [0]

    def hook(_module, args, kwargs):
        if (calls[0] >= 3 or args or set(kwargs) != {"input_ids", "use_cache"}
                or kwargs["use_cache"] is not False
                or not torch.equal(kwargs["input_ids"], expected_ids)):
            raise RuntimeError("Unexpected root-to-text-model invocation in update probe")
        calls[0] += 1
        if calls[0] == 1:
            seen.append(True)
        return args, {**kwargs, "attention_mask": mask}

    return hook


def update_after_audit(policy, original_audit, rank):
    """Called once on every rank from CKPTBACK0's post-backward audit hook."""
    import torch
    import torch.distributed as dist
    import resum_training as resum

    gradients = original_audit(policy)
    trace(rank, "aggregate_gradient_audit_complete")
    phase_gate(rank, "before_adamw")
    assert_frozen_base(policy)
    frozen_before = frozen_base_fingerprints(policy)
    before = adapter_digest(policy)
    optimizer = torch.optim.AdamW((p for p in policy.parameters() if p.requires_grad), lr=LEARNING_RATE)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda _: 1.0)
    if optimizer.state or scheduler.last_epoch != 0:
        raise RuntimeError("Optimizer/scheduler did not start at step zero")
    norm = math.sqrt(sum(gradients[key] ** 2 for key in (
        "q_lora_B_grad_norm", "v_lora_B_grad_norm", "lora_A_grad_norm")))
    if not math.isfinite(norm) or norm <= 0:
        raise RuntimeError("Nonfinite or zero aggregate adapter gradient norm")
    scale = min(1.0, 1.0 / (norm + 1e-6))
    for parameter in policy.parameters():
        if parameter.requires_grad and parameter.grad is not None:
            parameter.grad.mul_(scale)
    optimizer.step()
    scheduler.step()
    assert_first_step(optimizer, scheduler)
    trace(rank, "adamw_scheduler_step_complete")
    assert_frozen_base(policy)
    if frozen_base_fingerprints(policy) != frozen_before:
        raise RuntimeError("Frozen base sentinel changed after step")
    after = adapter_digest(policy)
    if before == after:
        raise RuntimeError("Adapter unchanged after AdamW step")
    optimizer.zero_grad(set_to_none=True)
    policy.eval()
    torch.cuda.empty_cache()
    phase_gate(rank, "before_export", minimum_gpu_gib=2.0)
    exported = resum.save_adapter(policy, PARTIAL, rank=32, alpha=64, base=backward.MODEL)
    if exported != after:
        raise RuntimeError("Exported adapter digest differs from live update")
    torch.save({"optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state(rank),
                "python_rng": random.getstate(), "policy_version": "synthetic-1025-step-1",
                "base_sha256": backward.MODEL_SHA256,
                "ckptback0_receipt_sha256": BACKWARD_SHA256[rank]},
               PARTIAL / f"resume-rank{rank}.pt")
    dist.barrier()
    if rank == 0:
        os.replace(PARTIAL, CHECKPOINT)
    dist.barrier()
    trace(rank, "export_complete")
    phase_gate(rank, "before_reload", minimum_gpu_gib=2.0)
    state = torch.load(CHECKPOINT / f"resume-rank{rank}.pt", map_location="cpu", weights_only=False)
    if (state["policy_version"] != "synthetic-1025-step-1"
            or state["base_sha256"] != backward.MODEL_SHA256
            or state["ckptback0_receipt_sha256"] != BACKWARD_SHA256[rank]):
        raise RuntimeError("Saved optimizer/base/backward identity changed")
    expected_scores = selected_1025(policy, rank)
    trace(rank, "post_update_score_complete")
    first = next(p for n, p in policy.named_parameters() if n.endswith("lora_B.weight"))
    with torch.no_grad():
        first.add_(0.125)
    if adapter_digest(policy) == after:
        raise RuntimeError("Adapter perturbation did not change digest")
    resum.load_adapter(policy, CHECKPOINT)
    actual_scores = selected_1025(policy, rank)
    if not torch.equal(expected_scores, actual_scores):
        raise RuntimeError("Reloaded 1025-token selected scores differ")
    fresh_optimizer = torch.optim.AdamW((p for p in policy.parameters() if p.requires_grad), lr=LEARNING_RATE)
    fresh_scheduler = torch.optim.lr_scheduler.LambdaLR(fresh_optimizer, lr_lambda=lambda _: 1.0)
    fresh_optimizer.load_state_dict(state["optimizer"])
    fresh_scheduler.load_state_dict(state["scheduler"])
    torch.set_rng_state(state["torch_rng"])
    torch.cuda.set_rng_state(state["cuda_rng"], rank)
    random.setstate(state["python_rng"])
    assert_optimizer_restored(state["optimizer"], fresh_optimizer.state_dict())
    if (fresh_scheduler.state_dict() != state["scheduler"]
            or not torch.equal(torch.get_rng_state(), state["torch_rng"])
            or not torch.equal(torch.cuda.get_rng_state(rank), state["cuda_rng"])
            or random.getstate() != state["python_rng"]
            or adapter_digest(policy) != after
            or frozen_base_fingerprints(policy) != frozen_before):
        raise RuntimeError("Optimizer, scheduler, RNG, adapter, or frozen base differs after reload")
    trace(rank, "reload_verified")
    phase_gate(rank, "after_reload", minimum_gpu_gib=2.0)
    return gradients, {"adapter_sha256_before": before, "adapter_sha256_after": after,
                       "gradient_clip_scale": scale, "optimizer_step_count": 1,
                       "adapter_export_reload": True, "optimizer_scheduler_rng_resume": True,
                       "post_update_selected_logprobs": actual_scores.tolist(),
                       "reload_selected_logprobs_equal": True,
                       "base_sentinels_unchanged": True,
                       "ckptback0_receipt_sha256": BACKWARD_SHA256[rank]}


def run(args):
    validate_args(args)  # All historical receipts are checked before CUDA setup.
    rank = int(os.environ["LOCAL_RANK"])
    original_output = backward.OUTPUT
    original_audit = base.gradient_audit
    original_mask = base.inject_explicit_mask
    update = []

    def audited_update(policy):
        try:
            gradients, payload = update_after_audit(policy, original_audit, rank)
        except Exception as exc:
            with (OUTPUT / f"update_exception_rank_{rank}.json").open("x") as stream:
                json.dump({"rank": rank, "phase": "optimizer_export_resume", "status": "failed",
                           "exception_type": type(exc).__name__,
                           "reason": backward._SECRET.sub(r"\1=[REDACTED]", str(exc))[:1024],
                           "utc_time": datetime.now(timezone.utc).isoformat(),
                           "monotonic_ns": time.monotonic_ns(),
                           "ckptback0_receipt_sha256": BACKWARD_SHA256[rank]}, stream)
                stream.write("\n")
                stream.flush()
                os.fsync(stream.fileno())
            raise
        update.append(payload)
        return gradients

    backward.OUTPUT = OUTPUT
    base.gradient_audit = audited_update
    base.inject_explicit_mask = repeatable_exact_mask
    try:
        result = backward.run(args)
    finally:
        base.gradient_audit = original_audit
        base.inject_explicit_mask = original_mask
        backward.OUTPUT = original_output
    if len(update) != 1 or result.get("optimizer_step") is not False:
        raise RuntimeError("Inherited backward/update hook did not run exactly once")
    return {**result, **update[0], "event": "qat_attention_1025_ckpt_update_probe",
            "status": "pass_synthetic_only", "optimizer_step": True,
            "synthetic_fixture": True, "real_rollouts": 0,
            "qualified_for_real_grpo": False, "full_65536_qualified": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--phase", choices=("backward",), required=True)
    parser.add_argument("--forward-receipt", type=Path, required=True)
    parser.add_argument("--max-seconds", type=int, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    result = run(args)
    with (OUTPUT / f"rank_{result['rank']}.json").open("x") as stream:
        json.dump(result, stream, indent=2, sort_keys=True)
        stream.write("\n")


if __name__ == "__main__":
    main()
