"""Unqualified BF16 rank32, K6 update/resume entry with CPU activation storage.

GPU execution requires a separate parent admission binding this exact source,
prepared real rollouts, prerequisites, runtime contract and independent review.
"""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import time

import torch
import torch.distributed as dist

import qat_bf16_recomputed_policy_v1 as factory
import qat_full_update as old
from qat_serial_segment_schedule_v1 import serialized_segment_schedule

ROOT, BASE = old.ROOT, old.BASE
ADMISSIONS = ROOT / "grpo_workstation_lab/orchestration/recomputed_serial_learner_admissions_v1.json"
SOURCE_RECORD = ROOT / "grpo_workstation_lab/reports/qat_recomputed_serial_update_v1_cpu_candidate.json"
CONTRACT = {"kind": "qat_recomputed_serial_update_v1", "base_model": BASE.name,
            "adapter_dtype": "bfloat16", "rank": 32, "alpha": 64, "group_size": 6,
            "world_size": 6, "activation_storage": "cpu", "schedule": "one_real_per_round",
            "clip_epsilon": 0.2, "kl_coefficient": 0.0, "grad_clip_norm": 1.0}


def validate_rollouts(path, policy_version, base_sha256, maximum_segment_tokens):
    if maximum_segment_tokens not in (32768, 65536):
        raise ValueError("Select the explicit 32768 or 65536 training ceiling")
    records = json.loads(path.read_text())
    if not isinstance(records, list) or len(records) != 6:
        raise ValueError("Exactly six complete real rollouts are required")
    rollouts = [old.resum.Rollout.from_dict(x) for x in records]
    if len({r.rollout_id for r in rollouts}) != 6 or len({r.task_id for r in rollouts}) != 1:
        raise ValueError("K6 requires distinct attempts of one task")
    if {(r.policy_version, r.policy_base, r.policy_precision, r.base_checkpoint_sha256)
            for r in rollouts} != {(policy_version, BASE.name, "quantized", base_sha256)}:
        raise ValueError("Mixed QAT policy provenance")
    if len({r.policy_checkpoint for r in rollouts}) != 1 or any(
            r.reward not in (0., 1.) or r.reward_source == "synthetic" for r in rollouts):
        raise ValueError("One immutable policy and genuine binary verifier rewards required")
    contract = json.loads((ROOT / "grpo_workstation_lab/configs/evaluation_contract.json").read_text())
    train_ids = {t["instance_id"] for c in contract["partitions"]["train"] for t in c["tasks"]}
    if rollouts[0].task_id not in train_ids:
        raise ValueError("Task is outside the frozen training partition")
    if sum(len(r.segments) for r in rollouts) > 256:
        raise ValueError("A bounded update permits at most 256 segments")
    for record, rollout in zip(records, rollouts):
        budgets = record.get("request_token_counts")
        if not isinstance(budgets, list) or len(budgets) != len(rollout.segments):
            raise ValueError("Prepared request input/output token counts are required")
        for segment, counts in zip(rollout.segments, budgets):
            if not isinstance(counts, dict) or set(counts) != {"input_tokens", "output_tokens"}:
                raise ValueError("Request token count fields differ")
            prompt, generated = counts["input_tokens"], counts["output_tokens"]
            if (type(prompt) is not int or type(generated) is not int or
                    not 1 <= prompt <= 32768 or not 1 <= generated <= 32768 or
                    prompt + generated != len(segment.input_ids) or
                    len(segment.input_ids) > maximum_segment_tokens or
                    any(segment.action_mask[:prompt]) or segment.action_count > generated):
                raise ValueError("Request exceeds the input/output or combined training ceiling")
    return rollouts


def verify_preparation(rollouts_path, proof_path, base_sha256):
    if rollouts_path.resolve() != (proof_path.parent / "prepared_rollouts.json").resolve():
        raise ValueError("Prepared rollout path differs")
    proof = json.loads(proof_path.read_text())
    if (proof.get("schema_version") != 1 or proof.get("kind") != "qat_recomputed_serial_preparation_v1"
            or proof.get("source_model_sha256") != base_sha256 or
            proof.get("output_sha256") != old.file_sha256(rollouts_path) or
            proof.get("learner_compatible") is not True or not proof.get("source_hashes")):
        raise ValueError("A new source-compatible preparation proof is required")
    for path, digest in proof["source_hashes"].items():
        if old.file_sha256(Path(path)) != digest:
            raise ValueError(f"Prepared source changed: {path}")
    return proof


def runtime_contract(args):
    return {**CONTRACT, "base_sha256": args.base_sha256, "policy_version": args.policy_version,
            "next_policy_version": args.next_policy_version, "learning_rate": args.learning_rate,
            "maximum_segment_tokens": args.maximum_segment_tokens,
            "backward_only": args.backward_only, "prepared_sha256": old.file_sha256(args.rollouts),
            "provenance_sha256": old.file_sha256(args.provenance),
            "resume_state_sha256": (old.file_sha256(args.resume / "training_state.json")
                                    if args.resume else None)}


def require_execution_admission(args):
    if (os.environ.get("QAT_LAB_GPU_LEASE") != "1" or
            os.environ.get("CUDA_VISIBLE_DEVICES") != "0,1,2,3,4,5" or
            os.environ.get("CUDA_DEVICE_ORDER") != "PCI_BUS_ID" or
            not re.fullmatch(r"[0-9a-f]{32}", os.environ.get("INVOCATION_ID", ""))):
        raise ValueError("Original parent-issued six-GPU lease identity is required")
    source = json.loads(SOURCE_RECORD.read_text())["source_sha256"]
    if not source or any(old.file_sha256(ROOT / p) != h for p, h in source.items()):
        raise ValueError("Candidate source changed")
    registry = json.loads(ADMISSIONS.read_text())
    record = registry.get("admissions", {}).get(str(args.output.resolve()))
    if (registry.get("kind") != "recomputed_serial_learner_admissions_v1" or
            not isinstance(record, dict) or record.get("status") != "approved" or
            record.get("source_sha256") != source or record.get("runtime_contract") != runtime_contract(args)):
        raise ValueError("No matching new parent learner admission")
    needed = {"tiled_cuda", "natural_policy_parity", "resources"}
    if not args.backward_only:
        needed.add("backward32k")
    links = record.get("prerequisites", {})
    if set(links) != needed or any(not isinstance(x, dict) or set(x) != {"path", "sha256"}
                                  or old.file_sha256(Path(x["path"])) != x["sha256"] for x in links.values()):
        raise ValueError("Required independently reviewed raw prerequisites changed")
    link = record.get("independent_review", {})
    if set(link) != {"path", "sha256"} or old.file_sha256(Path(link["path"])) != link["sha256"]:
        raise ValueError("New independent review is missing or changed")
    review = json.loads(Path(link["path"]).read_text())
    if (review.get("kind") != "qat_recomputed_serial_update_v1_review" or review.get("status") != "pass"
            or review.get("source_sha256") != source or review.get("runtime_contract") != runtime_contract(args)
            or review.get("prerequisite_sha256") != {k: v["sha256"] for k, v in links.items()}):
        raise ValueError("Review does not bind this source, input and execution mode")
    state = json.loads((ROOT / "grpo_workstation_lab/orchestration/state.json").read_text())
    lease = next((x for x in state["active_lab_jobs"] if x["id"] == record.get("run_id")), None)
    manifest = Path(record.get("launcher_manifest_path", ""))
    unit = record.get("unit", "")
    live = dict(line.split("=", 1) for line in subprocess.check_output(
        ["systemctl", "--user", "show", unit, "-p", "MainPID", "-p", "ActiveState", "-p", "InvocationID"],
        text=True).splitlines())
    if (lease is None or lease["unit"] != record.get("unit") or
            lease["gpu_uuids"] != [g["uuid"] for g in json.loads(
                (ROOT / "grpo_workstation_lab/inventory/hardware.json").read_text())["gpus"][:6]] or
            old.file_sha256(manifest) != record.get("launcher_manifest_sha256") or
            live.get("ActiveState") != "active" or live.get("MainPID") != lease["main_pid_at_launch"] or
            live.get("InvocationID") != os.environ["INVOCATION_ID"] or
            live.get("InvocationID") != record.get("invocation_id") or
            not Path("/proc/self/cgroup").read_text().strip().endswith("/" + lease["unit"])):
        raise ValueError("Original lease/cgroup/launcher ownership differs")
    return record


def backward_segment(policy, rollout, segment, advantage, device):
    """Return only a number, releasing this segment's graph before the next call."""
    with old.activation_storage_context("cpu"):
        loss = old.episode_segment_loss(policy, rollout, segment, advantage, device)
    if dist.is_initialized():
        old.resum._train_collective_finite_loss(loss, device)
    elif not torch.isfinite(loss):
        raise RuntimeError("Nonfinite segment loss")
    scalar = loss.detach().item()
    (loss * 6).backward()
    return scalar


def adapter_checksum(weights):
    digest = hashlib.sha256()
    for name, value in sorted(weights.items()):
        if value.dtype != torch.bfloat16:
            raise ValueError("BF16 adapter export dtype differs")
        digest.update(name.encode())
        digest.update(value.contiguous().view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def save_adapter(policy, output, base):
    from safetensors.torch import save_file

    weights = old.resum.adapter_state(policy)
    checksum = adapter_checksum(weights)
    if not dist.is_initialized() or dist.get_rank() == 0:
        output.mkdir(exist_ok=True)
        path = output / "adapter_model.safetensors"
        save_file(weights, path)
        (output / "adapter_config.json").write_text(json.dumps({
            "base_model_name_or_path": str(base.resolve()), "bias": "none", "inference_mode": True,
            "lora_alpha": 64, "lora_dropout": 0., "peft_type": "LORA", "r": 32,
            "target_modules": ["q_proj", "v_proj"], "task_type": "CAUSAL_LM"}, indent=2) + "\n")
        (output / "adapter_manifest.json").write_text(json.dumps({
            "tensor_sha256": checksum, "safetensors_file_sha256": old.file_sha256(path),
            "adapter_dtype": "bfloat16"}, indent=2) + "\n")
    if dist.is_initialized():
        dist.barrier()
    return checksum


def save_rank_state(optimizer, output, rank, device):
    torch.save(optimizer.state_dict(), output / f"optimizer-rank{rank}.pt")
    torch.save({"cpu": torch.get_rng_state(), "cuda": (torch.cuda.get_rng_state(device)
               if torch.device(device).type == "cuda" else None)}, output / f"rng-rank{rank}.pt")
    return {name: old.file_sha256(output / f"{name}-rank{rank}.pt") for name in ("optimizer", "rng")}


def verify_resume(path, policy_version, policy_checkpoint, base_sha256, prepared_sha256):
    metadata = json.loads((path / "training_state.json").read_text())
    applied = metadata.get("applied_prepared_sha256")
    if (metadata.get("contract") != CONTRACT or metadata.get("base_sha256") != base_sha256 or
            metadata.get("policy_version") != policy_version or
            metadata.get("adapter_sha256") != policy_checkpoint or
            not isinstance(applied, list) or len(applied) != metadata.get("updates_completed") or
            len(set(applied)) != len(applied) or any(not re.fullmatch(r"[0-9a-f]{64}", x) for x in applied) or
            prepared_sha256 in applied or
            metadata.get("source_sha256") != json.loads(SOURCE_RECORD.read_text())["source_sha256"] or
            type(metadata.get("updates_completed")) is not int or metadata["updates_completed"] < 1):
        raise ValueError("Resume identity or already-consumed group differs")
    old.resum.verify_adapter_manifest(path, policy_checkpoint)
    files = metadata.get("rank_state_sha256")
    if not isinstance(files, dict) or set(files) != {str(i) for i in range(6)}:
        raise ValueError("All six rank optimizer/RNG states are required")
    for rank, hashes in files.items():
        if not isinstance(hashes, dict) or set(hashes) != {"optimizer", "rng"}:
            raise ValueError("Resume rank state fields differ")
        for name, digest in hashes.items():
            if old.file_sha256(path / f"{name}-rank{rank}.pt") != digest:
                raise ValueError("Resume optimizer/RNG state changed")
    return metadata


def restore_resume(policy, optimizer, path, rank, device):
    requested_rates = [group["lr"] for group in optimizer.param_groups]
    old.resum.load_adapter(policy, path)
    optimizer.load_state_dict(torch.load(path / f"optimizer-rank{rank}.pt", map_location=device,
                                         weights_only=True))
    if [group["lr"] for group in optimizer.param_groups] != requested_rates:
        raise ValueError("Resume learning rate differs from the frozen request")
    states = torch.load(path / f"rng-rank{rank}.pt", map_location="cpu", weights_only=True)
    torch.set_rng_state(states["cpu"])
    if torch.device(device).type == "cuda":
        if states["cuda"] is None:
            raise ValueError("CUDA resume RNG state missing")
        torch.cuda.set_rng_state(states["cuda"], device)


def audit_rollout_parity(policy, schedule, device):
    """Every real action, serialized across ranks, before an optimizer step."""
    was_training = policy.training
    policy.eval()
    total = torch.zeros(3, dtype=torch.float64, device=device)
    maximum = torch.zeros((), dtype=torch.float64, device=device)
    try:
        with torch.no_grad():
            for _, segment, _, real in schedule:
                ids = torch.tensor(segment.input_ids, dtype=torch.long, device=device)
                positions = torch.tensor([i for i, active in enumerate(segment.action_mask) if active],
                                         dtype=torch.long, device=device)
                hidden = policy(ids.unsqueeze(0)).squeeze(0)
                scores = old.resum.selected_logprobs(hidden, policy.lm_head, ids, positions,
                    chunk_size=128, softcap=policy.config.final_logit_softcapping)
                expected = torch.tensor([segment.old_logprobs[i] for i in positions.tolist()], device=device)
                delta = (scores.float() - expected.float()).abs()
                if real:
                    total += torch.stack((delta.double().sum(), delta.new_tensor(delta.numel()).double(),
                                          (~torch.isfinite(delta)).double().sum()))
                    maximum = torch.maximum(maximum, delta.double().max())
                del hidden, scores, expected, delta, ids, positions
    finally:
        policy.train(was_training)
    dist.all_reduce(total, op=dist.ReduceOp.SUM)
    dist.all_reduce(maximum, op=dist.ReduceOp.MAX)
    mean, maximum_value = (total[0] / total[1]).item(), maximum.item()
    if total[2].item() or not math.isfinite(mean) or mean > .02 or maximum_value > .10:
        raise RuntimeError(f"All-action policy parity failed: mean={mean}, max={maximum_value}")
    return {"mean_abs_error": mean, "max_abs_error": maximum_value, "actions": int(total[1].item()),
            "mean_limit": .02, "max_limit": .10, "scope": "all real actions, all prepared segments"}


def update(args):
    if args.base.resolve() != BASE.resolve():
        raise ValueError("QAT checkpoint substitution is not permitted")
    verify_preparation(args.rollouts, args.provenance, args.base_sha256)
    rollouts = validate_rollouts(args.rollouts, args.policy_version, args.base_sha256, args.maximum_segment_tokens)
    stage = args.output.with_name(args.output.name + ".partial")
    if args.output.exists() or stage.exists():
        raise FileExistsError("Refusing to overwrite update/checkpoint artifacts")
    prepared_sha = old.file_sha256(args.rollouts)
    metadata = (verify_resume(args.resume, args.policy_version, rollouts[0].policy_checkpoint,
                             args.base_sha256, prepared_sha) if args.resume else None)
    if args.resume is None and args.policy_version != "base":
        raise ValueError("A non-base policy requires --resume")
    advantages = old.resum.rollout_advantages(rollouts)
    if not any(advantages.values()):
        print(json.dumps({"event": "zero_variance_skip", "optimizer_steps": 0,
                          "prepared_sha256": prepared_sha}), flush=True)
        return
    if args.preflight:
        policy = factory.make_policy(args.base)
        print(json.dumps({"status": "cpu_preflight_only", "runtime_contract": runtime_contract(args),
                          "meta_parameters": sum(p.numel() for p in policy.parameters()),
                          "cuda_initialized": torch.cuda.is_initialized(), "gpu_admitted": False}), flush=True)
        return
    admission = require_execution_admission(args)
    rank = int(os.environ["LOCAL_RANK"])
    identity = old.verify_rank_device_identity(rank)
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl")
    try:
        if dist.get_world_size() != 6:
            raise ValueError("Exactly six ranks required")
        digest = [old.file_sha256(args.base / "model.safetensors") if rank == 0 else None]
        dist.broadcast_object_list(digest, src=0)
        if digest[0] != args.base_sha256:
            raise ValueError("Real QAT checkpoint bytes differ")
        policy = factory.make_policy(args.base)
        policy.text_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        policy, _ = factory.init_policy(policy, args.base)
        device = torch.device("cuda", rank)
        optimizer = torch.optim.AdamW((p for p in policy.parameters() if p.requires_grad), lr=args.learning_rate)
        if args.resume:
            restore_resume(policy, optimizer, args.resume, rank, device)
        base_before = old.frozen_base_fingerprints(policy)
        before = adapter_checksum(old.resum.adapter_state(policy))
        schedule = serialized_segment_schedule(rollouts, advantages, rank=rank, world_size=6)
        parity = audit_rollout_parity(policy, schedule, device)
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
        started = time.monotonic()
        losses = []
        for rollout, segment, advantage, real in schedule:
            scalar = backward_segment(policy, rollout, segment, advantage, device)
            if real:
                losses.append(scalar)
        torch.cuda.synchronize(device)
        elapsed = time.monotonic() - started
        old.assert_frozen_base(policy)
        base_after_backward = old.frozen_base_fingerprints(policy)
        if base_after_backward != base_before:
            raise RuntimeError("Frozen base sentinels changed during backward")
        gradients = [p.grad for p in policy.parameters() if p.requires_grad]
        local_sq = torch.zeros((), dtype=torch.float64, device=device)
        finite = torch.tensor(int(all(g is not None for g in gradients)), device=device)
        for gradient in gradients:
            if gradient is not None:
                value = gradient.to_local() if hasattr(gradient, "to_local") else gradient
                local_sq += value.double().square().sum()
                finite *= int(torch.isfinite(value).all())
        dist.all_reduce(finite, op=dist.ReduceOp.MIN)
        dist.all_reduce(local_sq, op=dist.ReduceOp.SUM)
        norm = local_sq.sqrt().item()
        if not finite.item() or not math.isfinite(norm) or norm <= 0:
            raise RuntimeError("Missing/nonfinite/zero adapter gradient")
        output = {"schema_version": 1, "contract": CONTRACT, "rank": rank, **identity,
                  "worker_pid": os.getpid(), "worker_start_ticks": int(Path("/proc/self/stat").read_text()
                      .rsplit(")", 1)[1].split()[19]), "invocation_id": os.environ["INVOCATION_ID"],
                  "worker_cgroup": Path("/proc/self/cgroup").read_text().strip(),
                  "backward_seconds": elapsed, "allocator_peak_bytes": torch.cuda.max_memory_allocated(device),
                  "rounds": len(schedule), "real_segments": len(losses), "losses": losses,
                  "maximum_real_segment_tokens": max(len(s.input_ids) for r in rollouts for s in r.segments),
                  "grad_norm": norm, "parity": parity, "optimizer_steps": 0,
                  "frozen_base_sentinels": base_after_backward,
                  "runtime_contract": runtime_contract(args), "source_sha256": admission["source_sha256"]}
        if args.backward_only:
            if rank == 0:
                stage.mkdir()
            dist.barrier()
            (stage / f"backward-rank{rank}.json").write_text(json.dumps(output, indent=2) + "\n")
        else:
            scale = min(1., 1. / (norm + 1e-6))
            for gradient in gradients:
                gradient.mul_(scale)
            optimizer.step()
            old.assert_frozen_base(policy)
            if old.frozen_base_fingerprints(policy) != base_before:
                raise RuntimeError("Frozen base sentinels changed")
            checksum = save_adapter(policy, stage, args.base)
            if checksum == before:
                raise RuntimeError("BF16 adapter did not change")
            optimizer.zero_grad(set_to_none=True)
            del gradients
            old.resum._prepare_adapter_reload(optimizer, device)
            if not old.resum.verify_adapter_reload(policy, stage, rank=rank):
                raise RuntimeError("Export/reload changed adapter output")
            hashes = save_rank_state(optimizer, stage, rank, device)
            gathered = [None] * 6
            dist.all_gather_object(gathered, hashes)
            if rank == 0:
                (stage / "training_state.json").write_text(json.dumps({
                    "schema_version": 1, "contract": CONTRACT, "base_sha256": args.base_sha256,
                    "policy_version": args.next_policy_version, "source_policy_version": args.policy_version,
                    "adapter_sha256": checksum, "rank_state_sha256": dict(zip(map(str, range(6)), gathered)),
                    "updates_completed": (metadata["updates_completed"] if metadata else 0) + 1,
                    "applied_prepared_sha256": (metadata["applied_prepared_sha256"] if metadata else []) + [prepared_sha],
                    "runtime_contract": runtime_contract(args), "source_sha256": admission["source_sha256"],
                    "status": "update_export_reload_complete_gpu_resume_evaluation_still_required"}, indent=2) + "\n")
            output.update(optimizer_steps=1, adapter_sha256=checksum)
            (stage / f"update-rank{rank}.json").write_text(json.dumps(output, indent=2) + "\n")
        dist.barrier()
        if rank == 0:
            os.replace(stage, args.output)
        dist.barrier()
        print(json.dumps({"event": "backward_complete" if args.backward_only else "update_complete",
                          "rank": rank, "output": str(args.output), "optimizer_steps": output["optimizer_steps"]}), flush=True)
    finally:
        dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=BASE)
    for name in ("rollouts", "provenance", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--resume", type=Path)
    for name in ("policy-version", "next-policy-version", "base-sha256"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--maximum-segment-tokens", type=int, choices=(32768, 65536), default=32768)
    parser.add_argument("--backward-only", action="store_true")
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    if (args.policy_version == args.next_policy_version or not math.isfinite(args.learning_rate)
            or args.learning_rate <= 0 or not re.fullmatch(r"[0-9a-f]{64}", args.base_sha256)):
        parser.error("Require a new policy version, positive finite LR and exact base SHA256")
    update(args)


if __name__ == "__main__":
    main()
