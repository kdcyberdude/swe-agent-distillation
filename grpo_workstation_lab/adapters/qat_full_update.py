"""Experimental six-rank, one-group QAT-effective-weight GRPO update.

GPU execution requires a parent-issued lease. This path has CPU/static checks
only until its first leased full-model load, logprob parity, and memory gate.
"""

import argparse
from contextlib import nullcontext
import ctypes
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmarks"))
import resum_training as resum
from qat_train import BASE, ROOT, init_qat_fsdp2_policy, plan_full_model


def _pci_bus_id(value: str) -> str:
    match = re.fullmatch(r"([0-9a-fA-F]{4,8}):([0-9a-fA-F]{2}):([0-9a-fA-F]{2})\.([0-7])", value.strip())
    if match is None:
        raise ValueError(f"Invalid CUDA/NVML PCI bus ID: {value!r}")
    domain, bus, device, function = match.groups()
    return f"{int(domain, 16):08X}:{bus.upper()}:{device.upper()}.{function}"


def assert_rank_identity(rank: int, cuda_bus: str, live_uuid: str, inventory: dict) -> dict:
    if not 0 <= rank < 6:
        raise ValueError(f"Unexpected local CUDA rank {rank}")
    expected = next((g for g in inventory["gpus"] if g["index"] == rank), None)
    if expected is None or expected.get("lab_allocatable") is not True:
        raise ValueError(f"Physical GPU {rank} is not allocated to this lab")
    if _pci_bus_id(cuda_bus) != _pci_bus_id(expected["pci_bus_id"]) or live_uuid != expected["uuid"]:
        raise RuntimeError(f"CUDA local rank {rank} maps to PCI {cuda_bus}, UUID {live_uuid}; "
                           f"expected physical GPU {rank}, PCI {expected['pci_bus_id']}, UUID {expected['uuid']}")
    return {"local_rank": rank, "physical_index": rank, "pci_bus_id": _pci_bus_id(cuda_bus),
            "gpu_uuid": live_uuid}


def verify_rank_device_identity(rank: int) -> dict:
    """Resolve actual local CUDA ordinal to PCI bus, then independently to NVML UUID."""
    if os.environ.get("CUDA_DEVICE_ORDER") != "PCI_BUS_ID":
        raise RuntimeError("CUDA_DEVICE_ORDER=PCI_BUS_ID is required before importing CUDA")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "0,1,2,3,4,5":
        raise RuntimeError("CUDA_VISIBLE_DEVICES must be exactly 0,1,2,3,4,5")
    cudart = ctypes.CDLL("libcudart.so.13")
    get_bus = cudart.cudaDeviceGetPCIBusId
    get_bus.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
    get_bus.restype = ctypes.c_int
    buffer = ctypes.create_string_buffer(32)
    status = get_bus(buffer, len(buffer), rank)
    if status != 0:
        raise RuntimeError(f"cudaDeviceGetPCIBusId({rank}) failed with CUDA status {status}")
    cuda_bus = _pci_bus_id(buffer.value.decode("ascii"))
    query = subprocess.run(["nvidia-smi", "--query-gpu=pci.bus_id,uuid",
                            "--format=csv,noheader"], capture_output=True, text=True, check=True)
    live = {}
    for line in query.stdout.splitlines():
        bus, uuid = (part.strip() for part in line.split(",", 1))
        live[_pci_bus_id(bus)] = uuid
    if cuda_bus not in live:
        raise RuntimeError(f"CUDA PCI bus {cuda_bus} has no matching live NVML GPU")
    inventory = json.loads((ROOT / "grpo_workstation_lab/inventory/hardware.json").read_text())
    identity = assert_rank_identity(rank, cuda_bus, live[cuda_bus], inventory)
    print(json.dumps({"event": "preload_gpu_identity", **identity}), flush=True)
    return identity


def validate_rollouts(path: Path, policy_version: str, base_sha256: str):
    records = json.loads(path.read_text())
    if not isinstance(records, list) or len(records) != 6:
        raise ValueError("Exactly six complete rollouts of one task are required")
    rollouts = [resum.Rollout.from_dict(record) for record in records]
    if len({(r.task_id, r.rollout_id) for r in rollouts}) != 6 or len({r.task_id for r in rollouts}) != 1:
        raise ValueError("K=6 requires six distinct attempts of the same task")
    if {(r.policy_version, r.policy_base, r.policy_precision, r.base_checkpoint_sha256)
            for r in rollouts} != {(policy_version, "gemma-4-31b-it-qat-w4a16-ct", "quantized", base_sha256)}:
        raise ValueError("Mixed or non-QAT policy provenance")
    if len({r.policy_checkpoint for r in rollouts}) != 1 or any(r.reward_source == "synthetic" for r in rollouts):
        raise ValueError("One real grader and one immutable policy checkpoint required")
    contract = json.loads((ROOT / "grpo_workstation_lab/configs/evaluation_contract.json").read_text())
    train_ids = {task["instance_id"] for cluster in contract["partitions"]["train"] for task in cluster["tasks"]}
    if rollouts[0].task_id not in train_ids:
        raise ValueError("Task is outside the frozen QAT lab training partition")
    if sum(len(r.segments) for r in rollouts) > 256 or any(
            len(s.input_ids) > 8192 for r in rollouts for s in r.segments):
        raise ValueError("First update is bounded to 256 segments and 8192 tokens per segment")
    return rollouts


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_preparation(rollouts: Path, proof_path: Path, source_sha256: str) -> dict:
    if rollouts.resolve() != (proof_path.parent / "prepared_rollouts.json").resolve():
        raise ValueError("Rollouts must be the provenance-bound prepared file")
    proof = json.loads(proof_path.read_text())
    if proof.get("schema_version") != 1 or proof.get("source_model_sha256") != source_sha256:
        raise ValueError("QAT preparation provenance differs")
    if file_sha256(rollouts) != proof.get("output_sha256"):
        raise ValueError("Prepared rollout bytes changed")
    for source, expected in proof["source_hashes"].items():
        if file_sha256(Path(source)) != expected:
            raise ValueError(f"Prepared source changed: {source}")
    if not proof.get("learner_compatible"):
        raise ValueError("Preparation is an evaluation record only; learner/server source identity gate remains")
    if proof.get("reward_variance", 0) <= 0:
        raise ValueError("All six rewards match; no informative GRPO update")
    if (proof.get("kind") != "real5_positive_learner_handoff_v3" or
            proof.get("optimizer_admission") is not True or
            proof.get("independent_update_launch_authorized") is not True):
        raise ValueError("An independently admitted v3 live handoff is required")
    # This registry is written by the parent after an independent review, not
    # supplied by the handoff caller. No record means no learner admission.
    registry_path = ROOT / "grpo_workstation_lab/orchestration/real5_learner_admissions_v1.json"
    if not registry_path.is_file():
        raise ValueError("Parent learner admission registry is absent")
    registry = json.loads(registry_path.read_text())
    if registry.get("schema_version") != 1 or registry.get("kind") != "real5_learner_admissions_v1":
        raise ValueError("Parent learner admission registry differs")
    record = registry.get("admissions", {}).get(str(proof_path.resolve()))
    if (not isinstance(record, dict) or record.get("status") != "approved" or
            record.get("proof_sha256") != file_sha256(proof_path) or
            record.get("prepared_sha256") != file_sha256(rollouts) or
            record.get("source_model_sha256") != source_sha256 or
            record.get("group_sha256") != proof.get("binary_bridge_group_sha256")):
        raise ValueError("No matching parent-approved learner admission")
    evidence = record.get("independently_reviewed_raw_evidence")
    if (not isinstance(evidence, dict) or
            set(evidence) != {"identity", "parity", "backward", "resources"} or
            any(not isinstance(link, dict) or set(link) != {"path", "sha256"} or
                file_sha256(Path(link["path"])) != link["sha256"] for link in evidence.values())):
        raise ValueError("Independently reviewed raw evidence changed or is incomplete")
    review_link = record.get("independent_review")
    if (not isinstance(review_link, dict) or set(review_link) != {"path", "sha256"} or
            file_sha256(Path(review_link["path"])) != review_link["sha256"]):
        raise ValueError("Independent review record is absent or changed")
    review = json.loads(Path(review_link["path"]).read_text())
    if (review.get("kind") != "real5_learner_independent_review_v1" or
            review.get("status") != "pass" or
            review.get("proof_sha256") != record["proof_sha256"] or
            review.get("raw_evidence_sha256") !=
            {kind: link["sha256"] for kind, link in evidence.items()}):
        raise ValueError("Independent review verdict does not bind raw evidence")
    return proof


FROZEN_SAMPLES = (
    "text_model.layers.0.self_attn.q_proj.base_layer.weight",
    "text_model.layers.58.self_attn.v_proj.base_layer.weight",
    "text_model.layers.59.input_layernorm.weight",
)


def frozen_base_fingerprints(policy) -> dict[str, str]:
    """Small rank-local sentinels; no full tensor gather or model copy."""
    import torch

    state = policy.state_dict()
    result = {}
    for name in FROZEN_SAMPLES:
        value = state[name]
        local = value.to_local() if hasattr(value, "to_local") else value
        flat = local.detach().reshape(-1)
        indices = sorted({0, max(0, flat.numel() // 2), max(0, flat.numel() - 1)})
        samples = []
        for index in indices:
            samples.append(flat[index:index + min(4096, flat.numel() - index)].to("cpu").contiguous())
        digest = hashlib.sha256()
        for sample in samples:
            digest.update(sample.view(torch.uint16).numpy().tobytes())
        result[name] = digest.hexdigest()
    return result


def assert_frozen_base(policy) -> None:
    for name, parameter in policy.named_parameters():
        if name.endswith(("lora_A.weight", "lora_B.weight")):
            if not parameter.requires_grad:
                raise RuntimeError(f"LoRA matrix unexpectedly frozen: {name}")
        elif parameter.requires_grad or parameter.grad is not None:
            raise RuntimeError(f"Base parameter trainable or has gradient: {name}")


def episode_segment_loss(policy, rollout, segment, advantage, device):
    return resum.segment_loss(policy, segment, advantage,
                              compaction_action_count=rollout.action_count,
                              compaction_count=6, chunk_size=128,
                              clip_epsilon=0.2, device=device)


def activation_storage_context(mode: str):
    if mode == "gpu":
        return nullcontext()
    if mode == "cpu":
        import torch
        return torch.autograd.graph.save_on_cpu(pin_memory=False)
    raise ValueError(f"Unsupported activation storage: {mode}")


def update(args):
    if os.environ.get("QAT_LAB_GPU_LEASE") != "1":
        raise RuntimeError("GPU work requires QAT_LAB_GPU_LEASE=1 from the parent scheduler")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "0,1,2,3,4,5":
        raise RuntimeError("First FSDP qualification requires leased physical GPUs 0–5")
    if os.environ.get("CUDA_DEVICE_ORDER") != "PCI_BUS_ID":
        raise RuntimeError("CUDA_DEVICE_ORDER=PCI_BUS_ID is required for the six-GPU allocation")
    stage = args.output.with_name(args.output.name + ".partial")
    if args.output.exists() or stage.exists():
        raise FileExistsError("Refusing to overwrite an update/checkpoint directory")
    verify_preparation(args.rollouts, args.provenance, args.base_sha256)
    source_plan = plan_full_model(args.base)
    rollouts = validate_rollouts(args.rollouts, args.policy_version, args.base_sha256)
    advantages = resum.rollout_advantages(rollouts)
    if not any(x != 0 for x in advantages.values()):
        raise ValueError("The six rewards have zero GRPO advantage")
    import torch
    import torch.distributed as dist

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    rank = int(os.environ["LOCAL_RANK"])
    verify_rank_device_identity(rank)
    print(json.dumps({"event": "qat_activation_storage", "rank": rank,
                      "mode": args.activation_storage}), flush=True)
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl")
    try:
        if dist.get_world_size() != 6:
            raise ValueError("Exactly six FSDP ranks required")
        digest = [file_sha256(args.base / "model.safetensors") if rank == 0 else None]
        dist.broadcast_object_list(digest, src=0)
        if digest[0] != args.base_sha256:
            raise ValueError("Collected QAT source SHA256 differs from local safetensors")
        policy = resum.make_policy(args.base, rank=32, alpha=64, attention_backend="sdpa")
        policy.text_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        policy, _ = init_qat_fsdp2_policy(policy, args.base)
        device = torch.device("cuda", rank)
        assert_frozen_base(policy)
        base_before = frozen_base_fingerprints(policy)
        parity = resum.audit_old_logprobs(policy, rollouts, device=device, chunk_size=128,
                                          mean_limit=args.parity_mean_tolerance,
                                          max_limit=args.parity_max_tolerance)
        optimizer = torch.optim.AdamW((p for p in policy.parameters() if p.requires_grad), lr=args.learning_rate)
        before = hashlib.sha256()
        for name, value in sorted(resum.adapter_state(policy).items()):
            before.update(name.encode())
            before.update(value.contiguous().numpy().tobytes())
        interval_count = len({(r.task_id, r.rollout_id, s.resum_segment_index)
                              for r in rollouts for s in r.segments})
        schedule = resum.segment_schedule(rollouts, advantages, rank=rank, world_size=6)
        optimizer.zero_grad(set_to_none=True)
        losses = []
        for rollout, segment, advantage, real in schedule:
            with activation_storage_context(args.activation_storage):
                loss = episode_segment_loss(policy, rollout, segment, advantage, device)
            resum._train_collective_finite_loss(loss, device)
            (loss * 6).backward()
            if real:
                losses.append(loss.detach().item())
        assert_frozen_base(policy)
        local_sq = sum((p.grad.to_local().float().square().sum() if hasattr(p.grad, "to_local")
                        else p.grad.float().square().sum())
                       for p in policy.parameters() if p.requires_grad and p.grad is not None)
        dist.all_reduce(local_sq, op=dist.ReduceOp.SUM)
        norm = local_sq.sqrt()
        if not torch.isfinite(norm) or norm.item() <= 0:
            raise RuntimeError("No finite nonzero LoRA gradient")
        scale = min(1.0, 1.0 / (norm.item() + 1e-6))
        for p in policy.parameters():
            if p.requires_grad and p.grad is not None:
                p.grad.mul_(scale)
        all_losses = [None] * 6
        dist.all_gather_object(all_losses, losses)
        optimizer.step()
        assert_frozen_base(policy)
        base_after = frozen_base_fingerprints(policy)
        if base_after != base_before:
            raise RuntimeError("Frozen base sentinel changed during optimizer step")
        adapter_sha = resum.save_adapter(policy, stage, rank=32, alpha=64, base=args.base)
        if adapter_sha == before.hexdigest():
            raise RuntimeError("Rank-32 adapter did not change")
        torch.save(optimizer.state_dict(), stage / f"optimizer-rank{rank}.pt")
        dist.barrier()
        resum._prepare_adapter_reload(optimizer, device)
        if not resum.verify_adapter_reload(policy, stage, rank=rank):
            raise RuntimeError("Export/reload changed updated adapter output")
        if rank == 0:
            (stage / "training_state.json").write_text(json.dumps({
                "base_model": "gemma-4-31b-it-qat-w4a16-ct", "base_sha256": digest[0],
                "base_config_sha256": source_plan["config_sha256"],
                "prepared_provenance_sha256": file_sha256(args.provenance),
                "source_policy_version": args.policy_version, "policy_version": args.next_policy_version,
                "source_policy_checkpoint": rollouts[0].policy_checkpoint,
                "adapter_sha256": adapter_sha, "world_size": 6, "rank": 32, "alpha": 64,
                "group_size": 6, "task_id": rollouts[0].task_id, "rollout_ids": [r.rollout_id for r in rollouts],
                "clip_epsilon": 0.2, "kl_coefficient": 0.0, "learning_rate": args.learning_rate,
                "grad_clip_norm": 1.0, "compaction_intervals": interval_count,
                "activation_storage": args.activation_storage,
                "parity": parity, "segment_losses_by_rank": all_losses, "grad_norm": norm.item(),
                "frozen_base_sentinels": base_after,
                "status": "short_context_diagnostic_resume_not_tested",
            }, indent=2) + "\n")
        dist.barrier()
        if rank == 0:
            os.replace(stage, args.output)
        dist.barrier()
        print(json.dumps({"rank": rank, "event": "qat_short_update", "adapter_sha256": adapter_sha,
                          "grad_norm": norm.item(), "segments": len(losses)}), flush=True)
    finally:
        dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument("--rollouts", type=Path, required=True)
    parser.add_argument("--provenance", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--policy-version", required=True)
    parser.add_argument("--next-policy-version", required=True)
    parser.add_argument("--base-sha256", required=True)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--activation-storage", choices=("gpu", "cpu"), default="gpu",
                        help="Where autograd saves activations; CPU offload is opt-in")
    parser.add_argument("--parity-mean-tolerance", type=float, default=0.1)
    parser.add_argument("--parity-max-tolerance", type=float, default=0.5)
    args = parser.parse_args()
    if args.policy_version != "base" or args.next_policy_version == args.policy_version:
        parser.error("First diagnostic must update base to a new policy version")
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("Learning rate must be finite and positive")
    if not all(math.isfinite(x) and x >= 0 for x in
               (args.parity_mean_tolerance, args.parity_max_tolerance)):
        parser.error("Parity tolerances must be finite and nonnegative")
    if len(args.base_sha256) != 64 or any(c not in "0123456789abcdef" for c in args.base_sha256):
        parser.error("Base SHA256 must be a lowercase 64-character digest")
    update(args)


if __name__ == "__main__":
    main()
