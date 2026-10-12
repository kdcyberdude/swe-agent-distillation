"""Fixed saved-call training replay on the real 31B QAT model and factory25.

This diagnostic repeats one original call per rank. It measures the original
full-model fallback configuration, not the shared-cache CURRENT full group.
No campaign checkpoint, optimizer file, or admission registry is written.
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
from datetime import timedelta
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
LAB = ROOT / "grpo_workstation_lab"
sys.path[:0] = [str(LAB / "adapters"), str(ROOT / "benchmarks")]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    import torch
    import torch.distributed as dist
    import resum_training as resum
    import resum_grpo_training_native_value_v6 as learner
    import qat_bf16_recomputed_policy_v25 as factory
    import qat_full_update as old
    from flops import MatrixArithmetic

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    numerical_flags = {"allow_tf32": torch.backends.cuda.matmul.allow_tf32,
                       "allow_bf16_reduced_precision_reduction": torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
                       "allow_fp16_reduced_precision_reduction": torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction}

    if os.environ.get("CUBLAS_WORKSPACE_CONFIG"):
        raise ValueError("Use the original factory25 fallback numerical flags")
    group = LAB / "experiments/FRESHHEADPP1THREEFASTAPI5ITER5"
    rollouts_path = group / "prepared_rollouts.json"
    source_sha = "1b9b1d622a93f02c0d33f98e502f233b5d707443af6ddc464ed0bf5498506c20"
    base = ROOT / "models/gemma-4-31b-it-qat-w4a16-ct"
    resume = LAB / "experiments/RESUMNATIVEK6UPDATE4/updated"
    learner.configure_policy_factory("qat_bf16_recomputed_policy_v25")
    learner.verify_preparation(rollouts_path, group / "preparation_proof.json", source_sha)
    rollouts = learner.validate_rollouts(rollouts_path, "native-p4", source_sha, 32768)
    learner.verify_native_values(group / "native_current_head_values_v1/native_current_values.json")
    if args.preflight:
        print(json.dumps({"status": "preflight_pass", "cuda_initialized": torch.cuda.is_initialized(),
                          "calls_per_rank": 1, "selected_lengths": [len(r.segments[0].input_ids) for r in rollouts],
                          "numerical_flags": numerical_flags,
                          "scope": __doc__}), flush=True)
        return
    rank = int(os.environ["LOCAL_RANK"])
    if os.environ.get("WORLD_SIZE") != "6" or len(os.environ["CUDA_VISIBLE_DEVICES"].split(",")) != 6:
        raise ValueError("This actual model loader requires exactly six selected GPUs")
    torch.set_num_threads(4)
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group("nccl", timeout=timedelta(minutes=15))
    model_started = time.perf_counter()
    policy = factory.make_policy(base)
    policy.text_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    policy, _ = factory.init_policy(policy, base)
    resum.load_adapter(policy, resume)
    torch.cuda.synchronize()
    setup_seconds = time.perf_counter() - model_started
    print(json.dumps({"event": "model_loaded", "rank": rank, "setup_seconds": setup_seconds}), flush=True)
    parameters = [p for p in policy.parameters() if p.requires_grad]
    initial = [p.detach().clone() for p in parameters]
    optimizer = torch.optim.AdamW(parameters, lr=1e-5)
    rollout = rollouts[rank]
    segment = rollout.segments[0]
    advantages = resum.rollout_advantages(rollouts)
    advantage = advantages[(rollout.task_id, rollout.rollout_id)]
    if not advantage:
        raise ValueError("Select a mixed-reward group with nonzero advantages")
    rows = []
    arithmetic = MatrixArithmetic()
    # One warmup followed by fixed-input timed repetitions. Adapter values are
    # restored before every repetition; optimizer moments remain local scratch.
    for repeat in range(args.repeats + 1):
        with torch.no_grad():
            for parameter, original in zip(parameters, initial):
                parameter.copy_(original)
        optimizer.zero_grad(set_to_none=True)
        dist.barrier()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        with arithmetic.native_scope() if repeat == 0 else nullcontext():
            arithmetic.phase = "forward"
            with old.activation_storage_context("cpu"):
                loss = learner.paper_segment_loss(policy, rollout, segment, advantage, device)
            torch.cuda.synchronize()
            forward_end = time.perf_counter()
            print(json.dumps({"event": "forward_complete", "rank": rank, "repetition": repeat,
                              "seconds": forward_end - started}), flush=True)
            resum._train_collective_finite_loss(loss, device)
            arithmetic.phase = "backward"
            (loss * 6).backward()
            torch.cuda.synchronize()
            backward_end = time.perf_counter()
        gradient_norm_squared = torch.zeros((), device=device, dtype=torch.float64)
        for parameter in parameters:
            gradient = parameter.grad
            if gradient is None:
                raise RuntimeError("Missing adapter gradient")
            local = gradient.to_local() if hasattr(gradient, "to_local") else gradient
            if not torch.isfinite(local).all():
                raise RuntimeError("Nonfinite adapter gradient")
            gradient_norm_squared += local.double().square().sum()
        dist.all_reduce(gradient_norm_squared)
        if gradient_norm_squared.item() <= 0:
            raise RuntimeError("Zero adapter gradient")
        old.assert_frozen_base(policy)
        norm = torch.sqrt(gradient_norm_squared)
        with torch.no_grad():
            for parameter in parameters:
                parameter.grad.mul_(min(1.0, 1.0 / float(norm)))
        validation_end = time.perf_counter()
        optimizer.step()
        torch.cuda.synchronize()
        ended = time.perf_counter()
        row = {"rank": rank, "repetition": repeat, "warmup": repeat == 0,
               "tokens": len(segment.input_ids), "actions": sum(segment.action_mask),
               "forward_seconds": forward_end - started,
               "backward_seconds": backward_end - forward_end,
               "gradient_validation_clip_seconds": validation_end - backward_end,
               "optimizer_seconds": ended - validation_end,
               "step_seconds": ended - started, "loss": float(loss.detach()),
               "global_adapter_grad_norm": float(norm),
               "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
               "peak_reserved_bytes": torch.cuda.max_memory_reserved()}
        rows.append(row)
        path = args.output / f"rank{rank}.json"
        path.write_text(json.dumps({"setup_seconds": setup_seconds, "rows": rows}, indent=2) + "\n")
        if rank == 0:
            print(json.dumps({"event": "fixed_call_training", **row}), flush=True)
    gathered = [None] * 6
    dist.all_gather_object(gathered, {"rank": rank, "setup_seconds": setup_seconds, "rows": rows,
                                    "arithmetic": arithmetic.report(policy, len(segment.input_ids))})
    if rank == 0:
        result = {"scope": __doc__, "model": str(base), "factory": "qat_bf16_recomputed_policy_v25",
                  "adapter_source": str(resume), "selected_uuids": os.environ["CUDA_VISIBLE_DEVICES"],
                  "torch": torch.__version__, "cuda": torch.version.cuda,
                  "nccl": list(torch.cuda.nccl.version()), "per_rank": gathered,
                  "inputs_sha256": hashlib.sha256(rollouts_path.read_bytes()).hexdigest(),
                  "benchmark_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  "flops_source_sha256": hashlib.sha256(Path(__file__).with_name("flops.py").read_bytes()).hexdigest(),
                  "numerical_flags": numerical_flags,
                  "campaign_mutations": 0, "complete_group_throughput_measured": False}
        useful_flops = sum(r["arithmetic"]["useful_model_training_flops_estimate"] for r in gathered)
        covered_executed_flops = sum(r["arithmetic"]["executed_covered_matrix_flops"] for r in gathered)
        nominal_peak = (3 * 209.5 + 3 * 165.2) * 1e12
        result["aggregate"] = [
            {"repetition": repeat,
             "tokens_per_second": sum(r["rows"][repeat]["tokens"] for r in gathered)
                / max(r["rows"][repeat]["step_seconds"] for r in gathered),
             "actions_per_second": sum(r["rows"][repeat]["actions"] for r in gathered)
                / max(r["rows"][repeat]["step_seconds"] for r in gathered),
             "worst_rank_step_seconds": max(r["rows"][repeat]["step_seconds"] for r in gathered),
             "useful_model_flops_estimate": useful_flops,
             "covered_executed_matrix_flops": covered_executed_flops,
             "estimated_model_flop_utilization_pct_of_nominal_dense_bf16":
                100 * useful_flops / max(r["rows"][repeat]["step_seconds"] for r in gathered) / nominal_peak,
             "covered_matrix_flop_utilization_pct_of_nominal_dense_bf16":
                100 * covered_executed_flops / max(r["rows"][repeat]["step_seconds"] for r in gathered) / nominal_peak}
            for repeat in range(1, args.repeats + 1)]
        (args.output / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
