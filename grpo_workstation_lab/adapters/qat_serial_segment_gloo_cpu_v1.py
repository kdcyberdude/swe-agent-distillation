"""Six CPU workers validate serialized segment gradients; no model update."""

import argparse
import copy
from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import torch
import torch.distributed as dist

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from qat_serial_segment_schedule_v1 import serialized_segment_schedule
import qat_full_update as updater
import grpo_workstation_lab.tests.test_qat_loss_entry_cpu_integration_v1 as fixture


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    request = manifest["resource_request"]
    assert request["physical_gpu_indices"] == request["gpu_uuids"] == []
    assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
    assert os.environ["QAT_LAB_GPU_LEASE"] == "0"
    assert int(os.environ["WORLD_SIZE"]) == 6
    assert os.environ.get("INVOCATION_ID")
    pins = manifest["source_sha256"]
    assert all(sha(ROOT / name) == digest for name, digest in pins.items())
    torch.set_num_threads(1)
    assert not torch.cuda.is_initialized()
    started = time.monotonic()
    dist.init_process_group("gloo", timeout=timedelta(seconds=30))
    try:
        rank, world = dist.get_rank(), dist.get_world_size()
        torch.manual_seed(2026093040)
        policy = fixture.TinyPolicy()
        reference = copy.deepcopy(policy).double()
        rollouts = fixture.group(reference)
        advantages = updater.resum.rollout_advantages(rollouts)
        schedule = serialized_segment_schedule(rollouts, advantages, rank=rank, world_size=world)
        parameters = {name: p for name, p in policy.named_parameters() if p.requires_grad}
        totals = {name: torch.zeros_like(p) for name, p in parameters.items()}
        loss_sum = 0.
        real_counts = []
        for rollout, segment, advantage, real in schedule:
            policy.zero_grad(set_to_none=True)
            loss = updater.episode_segment_loss(policy, rollout, segment, advantage, "cpu") * 6
            loss.backward()
            for name, p in parameters.items():
                assert p.grad is not None and torch.isfinite(p.grad).all(), name
                dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
                totals[name].add_(p.grad / 6)
            scalar = loss.detach().double()
            dist.all_reduce(scalar, op=dist.ReduceOp.SUM)
            loss_sum += scalar.item() / 6
            count = torch.tensor(int(real))
            dist.all_reduce(count, op=dist.ReduceOp.SUM)
            assert count.item() == 1
            real_counts.append(count.item())
        expected = fixture.reference(reference, rollouts)
        expected.backward()
        errors = {}
        gradient_hash = hashlib.sha256()
        for name, p in reference.named_parameters():
            if p.requires_grad:
                torch.testing.assert_close(totals[name].double(), p.grad, atol=3e-5, rtol=3e-5, msg=name)
                errors[name] = (totals[name].double() - p.grad).abs().max().item()
                gradient_hash.update(name.encode())
                gradient_hash.update(totals[name].numpy().tobytes())
            else:
                assert p.grad is None, name
        assert all(p.grad is None for p in policy.parameters() if not p.requires_grad)
        assert any(value.abs().max() > 0 for value in totals.values())
        assert abs(loss_sum - expected.item()) <= 2e-6
        assert not torch.cuda.is_initialized()
        assert all(sha(ROOT / name) == digest for name, digest in pins.items())
        proc = Path(f"/proc/{os.getpid()}")
        receipt = {
            "status": "cpu_collective_reference_pass", "utc": datetime.now(timezone.utc).isoformat(),
            "scope": "synthetic CPU FP32 rank32 LoRA; no CUDA/FSDP/optimizer/model values",
            "pid": os.getpid(), "start_ticks": int((proc / "stat").read_text().rsplit(")", 1)[1].split()[19]),
            "cgroup": (proc / "cgroup").read_text().strip(), "invocation_id": os.environ["INVOCATION_ID"],
            "rank": rank, "world_size": world, "backend": dist.get_backend(), "torch_version": torch.__version__,
            "cuda_visible_devices": os.environ["CUDA_VISIBLE_DEVICES"], "cuda_initialized": torch.cuda.is_initialized(),
            "manifest_sha256": sha(args.manifest), "source_sha256": pins,
            "rounds": len(schedule), "real_segments_local": sum(x[3] for x in schedule),
            "real_segments_per_round_global": real_counts, "padding_segments_local": sum(not x[3] for x in schedule),
            "loss": loss_sum, "reference_loss": expected.item(), "absolute_loss_error": abs(loss_sum - expected.item()),
            "max_absolute_gradient_errors": errors, "gradient_sha256": gradient_hash.hexdigest(),
            "gradient_l2_norm": sum(v.double().square().sum().item() for v in totals.values()) ** .5,
            "frozen_base_gradients_none": True, "optimizer_steps": 0, "elapsed_seconds": time.monotonic() - started,
        }
        with (Path(request["artifact_root"]) / f"rank{rank}.json").open("x") as output:
            json.dump(receipt, output, indent=2)
            output.write("\n")
        print(json.dumps({"rank": rank, "status": receipt["status"], "gradient_sha256": receipt["gradient_sha256"]}), flush=True)
        dist.barrier()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
