"""Leased, synthetic K=6 short-context optimizer/export/resume diagnostic.

The fixed old log probabilities are a numerical fixture, not captured behavior
probabilities. A pass here cannot qualify a real rollout or SRE learning.
"""

import argparse
from contextlib import nullcontext
from datetime import timedelta
import hashlib
import json
import os
from pathlib import Path
import random
import resource
import sys
import time

from qat_backward_probe import stage
from qat_load_probe import host_headroom_gib, model_counts, require_lease, source_digest, verify_rank_gpu
from qat_train import BASE, ROOT, init_qat_fsdp2_policy
from qat_full_update import assert_frozen_base, frozen_base_fingerprints

sys.path.insert(0, str(ROOT / "benchmarks"))
import resum_training as resum

IDS = (2, 42, 43, 44, 45, 46, 47, 48)
POSITIONS = (5, 7)
REWARDS = (0., 1., 2., 3., 4., 5.)
OLD_LOGPROBS = ((-12.10, -6.55), (-12.13, -6.58), (-12.16, -6.61),
                (-12.19, -6.64), (-12.22, -6.67), (-12.25, -6.70))
LEARNING_RATE = 1e-5
MIN_FREE_BEFORE_PHASE_GIB = 3.0


def activation_storage_context(no_save_on_cpu: bool):
    """Keep Q0O's CPU saved-tensor default unless explicitly disabled."""
    if no_save_on_cpu:
        return nullcontext()
    import torch
    return torch.autograd.graph.save_on_cpu(pin_memory=False)


def fixture(base_sha256: str):
    """Six independent numerical records with the same eight-token context."""
    rollouts = []
    for rank, (reward, old) in enumerate(zip(REWARDS, OLD_LOGPROBS)):
        segment = resum.Segment(IDS, (False,) * 5 + (True, False, True),
                                (None,) * 5 + (old[0], None, old[1]), 0)
        rollouts.append(resum.Rollout(
            "synthetic-only", str(rank), "base", "gemma-4-31b-it-qat-w4a16-ct",
            "quantized", "synthetic-only", base_sha256, reward, "synthetic",
            (segment,)))
    return rollouts


def adapter_digest(policy):
    digest = hashlib.sha256()
    for name, value in sorted(resum.adapter_state(policy).items()):
        digest.update(name.encode())
        digest.update(value.contiguous().numpy().tobytes())
    return digest.hexdigest()


def selected(policy, device):
    import torch

    ids = torch.tensor(IDS, device=device)
    positions = torch.tensor(POSITIONS, device=device)
    with torch.no_grad():
        hidden = policy(ids.unsqueeze(0)).squeeze(0)
        values = resum.selected_logprobs(
            hidden, policy.lm_head, ids, positions, chunk_size=1,
            softcap=policy.config.final_logit_softcapping)
    return values.detach().float().cpu()


def gradient_norm(policy, device):
    import torch
    import torch.distributed as dist

    sums = torch.zeros(4, dtype=torch.float64, device=device)
    # q B, v B, all adapters, invalid or missing gradient count.
    for name, parameter in policy.named_parameters():
        if not parameter.requires_grad:
            if parameter.grad is not None:
                sums[3] += 1
            continue
        if not name.endswith(("lora_A.weight", "lora_B.weight")) or parameter.grad is None:
            sums[3] += 1
            continue
        grad = parameter.grad.to_local() if hasattr(parameter.grad, "to_local") else parameter.grad
        if not bool(torch.isfinite(grad).all().item()):
            sums[3] += 1
            continue
        squared = grad.float().square().sum().double()
        sums[2] += squared
        if name.endswith("lora_B.weight") and ".q_proj." in name:
            sums[0] += squared
        if name.endswith("lora_B.weight") and ".v_proj." in name:
            sums[1] += squared
    dist.all_reduce(sums, op=dist.ReduceOp.SUM)
    if sums[3] or bool((sums[:3] <= 0).any().item()):
        raise RuntimeError(f"Missing, nonfinite, or zero q/v LoRA gradients: {sums.tolist()}")
    return {"q_B": sums[0].sqrt().item(), "v_B": sums[1].sqrt().item(),
            "all": sums[2].sqrt().item()}


def assert_optimizer_restored(saved, loaded):
    import torch

    if saved["param_groups"] != loaded["param_groups"] or not saved["state"]:
        raise RuntimeError("Optimizer param groups or state missing on resume")
    if saved["state"].keys() != loaded["state"].keys():
        raise RuntimeError("Optimizer state keys changed on resume")
    for index in saved["state"]:
        if saved["state"][index].keys() != loaded["state"][index].keys():
            raise RuntimeError("Optimizer moment keys changed on resume")
        for key, old in saved["state"][index].items():
            new = loaded["state"][index][key]
            if isinstance(old, torch.Tensor):
                old = old.to_local() if hasattr(old, "to_local") else old
                new = new.to_local() if hasattr(new, "to_local") else new
                equal = torch.equal(old.cpu(), new.cpu())
            else:
                equal = old == new
            if not equal:
                raise RuntimeError(f"Optimizer state {index}/{key} changed on resume")


def assert_first_step(optimizer, scheduler):
    import torch

    parameters = optimizer.param_groups[0]["params"]
    if len(optimizer.state) != len(parameters) or scheduler.last_epoch != 1:
        raise RuntimeError("AdamW/scheduler did not complete exactly one step")
    for parameter in parameters:
        state = optimizer.state[parameter]
        if set(state) != {"step", "exp_avg", "exp_avg_sq"}:
            raise RuntimeError("AdamW first-step moments missing")
        if float(state["step"]) != 1:
            raise RuntimeError("AdamW step counter differs from one")
        for key in ("exp_avg", "exp_avg_sq"):
            value = state[key].to_local() if hasattr(state[key], "to_local") else state[key]
            if not bool(torch.isfinite(value).all().item()):
                raise RuntimeError(f"Nonfinite AdamW {key}")


def phase_headroom(label, device):
    """Abort between heavy phases when the least-free rank lacks headroom."""
    import torch
    import torch.distributed as dist

    free = torch.cuda.mem_get_info(device)[0] / 2**30
    host = host_headroom_gib()
    peak = torch.cuda.max_memory_reserved(device) / 2**30
    capacity = torch.cuda.get_device_properties(device).total_memory / 2**30
    peak_limit = 20.5 if capacity < 26 else 22.0
    local = torch.tensor([free, host, peak_limit - peak], dtype=torch.float64, device=device)
    dist.all_reduce(local, op=dist.ReduceOp.MIN)
    if local[0] < MIN_FREE_BEFORE_PHASE_GIB or local[1] < 60 or local[2] < 0:
        raise RuntimeError(f"Unsafe {label} headroom: local GPU free {free:.2f} GiB, "
                           f"minimum GPU/host/peak-margin {local.tolist()}")
    return {"phase": label, "gpu_free_gib": free, "host_available_gib": host,
            "cuda_peak_reserved_gib": peak, "peak_limit_gib": peak_limit}


def run(args):
    require_lease(args.base)
    if args.output.exists() or args.output.with_name(args.output.name + ".partial").exists():
        raise FileExistsError("Refusing to overwrite probe output or partial output")
    import torch
    import torch.distributed as dist
    from torch.nn.attention import SDPBackend, sdpa_kernel

    if not torch.cuda.is_available() or torch.cuda.device_count() != 6:
        raise RuntimeError("Expected exactly six visible CUDA devices")
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    started = time.monotonic()
    dist.init_process_group("nccl", timeout=timedelta(minutes=30))
    try:
        if dist.get_world_size() != 6:
            raise RuntimeError("Exactly six FSDP ranks required")

        def preflight():
            identity = verify_rank_gpu(rank)
            digest = source_digest(args.base)
            host = host_headroom_gib()
            gpu = torch.cuda.mem_get_info(rank)[0] / 2**30
            capacity = torch.cuda.get_device_properties(rank).total_memory / 2**30
            required_gpu = 22.5 if capacity < 26 else 24.0
            if host < 80 or gpu < required_gpu:
                raise RuntimeError(f"Insufficient pre-load headroom: host {host:.2f}, GPU {gpu:.2f} GiB")
            return identity, digest, host, gpu

        identity, base_sha, host_before, gpu_before = stage("preflight", preflight)
        policy = stage("meta construction", lambda: resum.make_policy(
            args.base, rank=32, alpha=64, attention_backend="sdpa"))
        torch.cuda.reset_peak_memory_stats(rank)
        policy, _ = stage("QAT FSDP2 load", lambda: init_qat_fsdp2_policy(policy, args.base))

        def postload():
            counts = model_counts(policy)
            if counts != {"frozen_base_parameters": 30_697_345_280,
                           "lora_parameters": 43_827_200, "lora_tensor_count": 220}:
                raise RuntimeError(f"Unexpected rank-32 q/v counts: {counts}")
            if torch.cuda.mem_get_info(rank)[0] / 2**30 < 5:
                raise RuntimeError("Less than 5 GiB free after model load")
            if policy.config._attn_implementation != "sdpa" or policy.config.final_logit_softcapping is None:
                raise RuntimeError("Expected Gemma4 SDPA with final logit softcap")
            assert_frozen_base(policy)
            if policy.text_model.is_gradient_checkpointing:
                raise RuntimeError("This Q0B-derived diagnostic requires gradient checkpointing off")
            return counts, frozen_base_fingerprints(policy)

        counts, base_before = stage("post-load checks", postload)
        policy.train()
        device = torch.device("cuda", rank)
        rollouts = fixture(base_sha)
        advantages = resum.rollout_advantages(rollouts)
        if not all(advantages[("synthetic-only", str(i))] != 0 for i in range(6)):
            raise RuntimeError("Synthetic fixture has zero advantage")
        optimizer = torch.optim.AdamW((p for p in policy.parameters() if p.requires_grad), lr=LEARNING_RATE)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda _: 1.0)
        if optimizer.state or scheduler.last_epoch != 0:
            raise RuntimeError("Optimizer or scheduler is not at initial state")
        stage_dir = args.output.with_name(args.output.name + ".partial")
        phase_headroom("before backward", device)

        def update():
            before = adapter_digest(policy)
            optimizer.zero_grad(set_to_none=True)
            rollout = rollouts[rank]
            with sdpa_kernel(backends=[SDPBackend.MATH]), activation_storage_context(args.no_save_on_cpu):
                loss = resum.segment_loss(
                    policy, rollout.segments[0], advantages[(rollout.task_id, rollout.rollout_id)],
                    compaction_action_count=rollout.action_count, compaction_count=6,
                    chunk_size=1, clip_epsilon=0.2, device=device)
            resum._train_collective_finite_loss(loss, device)
            (loss * 6).backward()  # FSDP averages rank gradients.
            norms = gradient_norm(policy, device)
            phase_headroom("before AdamW step", device)
            scale = min(1.0, 1.0 / (norms["all"] + 1e-6))
            for parameter in policy.parameters():
                if parameter.requires_grad and parameter.grad is not None:
                    parameter.grad.mul_(scale)
            optimizer.step()
            scheduler.step()
            assert_first_step(optimizer, scheduler)
            assert_frozen_base(policy)
            if frozen_base_fingerprints(policy) != base_before:
                raise RuntimeError("Frozen base sentinel changed")
            after = adapter_digest(policy)
            if after == before:
                raise RuntimeError("Adapter did not change after AdamW step")
            return loss.detach().item(), norms, before, after

        loss, norms, before_sha, after_sha = stage("synthetic optimizer step", update)
        optimizer.zero_grad(set_to_none=True)
        policy.eval()
        torch.cuda.empty_cache()
        phase_headroom("before export", device)

        def export():
            with sdpa_kernel(backends=[SDPBackend.MATH]):
                expected = selected(policy, device)
            adapter_sha = resum.save_adapter(policy, stage_dir, rank=32, alpha=64, base=args.base)
            if adapter_sha != after_sha:
                raise RuntimeError("Export digest differs from updated adapter")
            torch.save({"optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                        "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state(rank),
                        "python_rng": random.getstate(), "policy_version": "synthetic-step-1",
                        "base_sha256": base_sha}, stage_dir / f"resume-rank{rank}.pt")
            return expected

        expected = stage("export", export)
        dist.barrier()
        phase_headroom("before reload", device)

        def resume():
            # Force an actual adapter reload, then restore optimizer, scheduler,
            # RNG, and version from the saved rank-local state.
            state = torch.load(stage_dir / f"resume-rank{rank}.pt", map_location="cpu",
                               weights_only=False)
            if state["policy_version"] != "synthetic-step-1" or state["base_sha256"] != base_sha:
                raise RuntimeError("Saved policy/base identity mismatch")
            first = next(p for n, p in policy.named_parameters() if n.endswith("lora_B.weight"))
            with torch.no_grad():
                first.add_(0.125)
            resum.load_adapter(policy, stage_dir)
            fresh_optimizer = torch.optim.AdamW((p for p in policy.parameters() if p.requires_grad), lr=LEARNING_RATE)
            fresh_scheduler = torch.optim.lr_scheduler.LambdaLR(fresh_optimizer, lr_lambda=lambda _: 1.0)
            fresh_optimizer.load_state_dict(state["optimizer"])
            fresh_scheduler.load_state_dict(state["scheduler"])
            torch.set_rng_state(state["torch_rng"])
            torch.cuda.set_rng_state(state["cuda_rng"], rank)
            random.setstate(state["python_rng"])
            assert_optimizer_restored(state["optimizer"], fresh_optimizer.state_dict())
            if fresh_scheduler.state_dict() != state["scheduler"]:
                raise RuntimeError("Scheduler state changed on resume")
            if not torch.equal(torch.get_rng_state(), state["torch_rng"]) or not torch.equal(
                    torch.cuda.get_rng_state(rank), state["cuda_rng"]):
                raise RuntimeError("Torch RNG state changed on resume")
            if random.getstate() != state["python_rng"]:
                raise RuntimeError("Python RNG state changed on resume")
            if adapter_digest(policy) != after_sha:
                raise RuntimeError("Reloaded adapter tensors differ")
            with sdpa_kernel(backends=[SDPBackend.MATH]):
                actual = selected(policy, device)
            if not torch.equal(expected, actual):
                raise RuntimeError(f"Reloaded selected logprobs differ: {expected} vs {actual}")
            if frozen_base_fingerprints(policy) != base_before:
                raise RuntimeError("Frozen base sentinel changed during resume")
            return actual.tolist()

        logprobs = stage("resume verification", resume)
        if rank == 0:
            (stage_dir / "training_state.json").write_text(json.dumps({
                "status": "synthetic_diagnostic_only", "policy_version": "synthetic-step-1",
                "base_model": "gemma-4-31b-it-qat-w4a16-ct", "base_sha256_from_manifest": base_sha,
                "adapter_sha256": after_sha, "rank": 32, "alpha": 64, "world_size": 6,
                "group_size": 6, "tokens_per_trajectory": 8, "clip_epsilon": 0.2,
                "kl_coefficient": 0.0, "learning_rate": LEARNING_RATE,
                "old_logprobs": OLD_LOGPROBS, "rewards": REWARDS,
                "save_on_cpu": not args.no_save_on_cpu,
                "synthetic_fixture": True, "not_eligible_for_learning_claim": True,
            }, indent=2) + "\n")
        dist.barrier()
        if rank == 0:
            os.replace(stage_dir, args.output)
        dist.barrier()
        return {"event": "qat_optimizer_probe", "status": "pass_synthetic_only", "rank": rank,
                "gpu_identity": identity, "counts": counts, "loss": loss, "grad_norms": norms,
                "adapter_sha256_before": before_sha, "adapter_sha256_after": after_sha,
                "reload_logprobs": logprobs, "base_sentinels_unchanged": True,
                "optimizer_scheduler_rng_resume": True,
                "save_on_cpu": not args.no_save_on_cpu,
                "elapsed_seconds": round(time.monotonic() - started, 3),
                "peak_cuda_reserved_gib": round(torch.cuda.max_memory_reserved(rank) / 2**30, 3),
                "host_available_gib_before": round(host_before, 3),
                "host_available_gib_after": round(host_headroom_gib(), 3),
                "gpu_free_gib_before": round(gpu_before, 3),
                "process_peak_rss_gib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 / 2**30, 3)}
    finally:
        dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--no-save-on-cpu", action="store_true",
                        help="Keep saved autograd tensors on GPU (bounded diagnostic only)")
    args = parser.parse_args()
    try:
        result = run(args)
    except Exception as exc:
        print(json.dumps({"event": "qat_optimizer_probe", "status": "failed",
                          "rank": os.environ.get("RANK"), "error": str(exc)}), flush=True)
        raise
    print(json.dumps(result, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
