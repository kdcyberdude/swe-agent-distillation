"""Source-bound worker wrapper; the frozen learner retains its numerical code."""

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import sys

import torch

import qat_recomputed_serial_execution_v1 as control
import qat_recomputed_serial_update_v1 as learner

sys.path.insert(0, str(control.LAB / "orchestration"))
import recomputed_serial_execution_v1 as parent


@contextmanager
def measured_calls(out, rank, worker):
    original_init, original_backward = learner.factory.init_policy, learner.backward_segment
    rounds = 0

    def event(phase, **values):
        gpu = ({"allocated_bytes": torch.cuda.memory_allocated(rank),
                "reserved_bytes": torch.cuda.memory_reserved(rank),
                "physical_free_bytes": torch.cuda.mem_get_info(rank)[0]}
               if torch.cuda.is_initialized() else {"cuda_initialized": False})
        with (out / f"worker_phases_rank{rank}.jsonl").open("a") as stream:
            stream.write(json.dumps({"utc": parent.utc(), "phase": phase, "worker": worker, **gpu, **values}) + "\n")

    def initialize(policy, base):
        event("before_model_load")
        result = original_init(policy, base)
        event("model_load_complete")
        return result

    def backward(policy, rollout, segment, advantage, device):
        nonlocal rounds
        event("before_segment_backward", round=rounds, sequence_tokens=len(segment.input_ids), advantage=advantage)
        if rounds == 0:
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as trace:
                scalar = original_backward(policy, rollout, segment, advantage, device)
            counts = {e.key: e.count for e in trace.key_averages()}
            if torch.cuda.is_initialized():
                import gemma_tiled_kernel_probe_v1 as kernel
                kernel.require_tiled_trace(counts, (len(segment.input_ids) + 1023) // 1024)
            parent.create(out / f"first_backward_trace_rank{rank}.json", {
                "worker": worker, "sequence_tokens": len(segment.input_ids), "operator_counts": counts,
                "cuda_initialized": torch.cuda.is_initialized(), "scope": "First scoped segment forward/recompute/backward only"})
        else:
            scalar = original_backward(policy, rollout, segment, advantage, device)
        event("segment_backward_complete", round=rounds, sequence_tokens=len(segment.input_ids), scalar_loss=scalar)
        rounds += 1
        return scalar

    learner.factory.init_policy, learner.backward_segment = initialize, backward
    try:
        yield
    finally:
        learner.factory.init_policy, learner.backward_segment = original_init, original_backward


def execute(path):
    manifest = control.validate(path, execution=True)
    args, out = control.args_for(manifest), Path(manifest["resource_request"]["artifact_root"])
    owner = parent.owner_from_start(path, manifest)
    parent.own(owner)
    ready = control.load(out / "parent_ready.json")
    control.require(ready["owner"] == owner and ready["manifest_sha256"] == control.sha(path)
        and ready["monitor_ready_sha256"] == control.sha(out / "monitor_ready.json"), "Worker readiness receipt differs")
    parent.own(control.load(out / "monitor_ready.json")["monitor_owner"])
    learner.require_execution_admission(args)
    rank, pid = int(os.environ["LOCAL_RANK"]), os.getpid()
    control.require(rank in range(6), "Worker rank outside the six-GPU lease")
    worker = {"rank": rank, "worker_pid": pid, "worker_start_ticks": parent.process(pid)["ticks"],
        "gpu_uuid": control.UUIDS[rank], "invocation_id": owner["invocation_id"],
        "manifest_sha256": control.sha(path), "package_source_sha256": manifest["package_source_sha256"]}
    control.require(rank in range(6) and owner["control_group"] in parent.process(pid)["cgroup"]
        and torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction is True,
        "Worker rank/cgroup or original BF16 reduction permission differs")
    parent.create(out / f"worker_start_rank{rank}.json", worker)
    learner.old.verify_rank_device_identity(rank)
    torch.cuda.set_device(rank)
    properties = torch.cuda.get_device_properties(rank)
    cap = manifest["resource_request"]["per_gpu_allocator_cap_gib_by_index"][rank] * 1024**3
    torch.cuda.set_per_process_memory_fraction(cap / properties.total_memory, rank)
    try:
        with measured_calls(out, rank, worker):
            learner.update(args)
    except Exception as error:
        parent.create(out / f"worker_exit_rank{rank}.json", {"worker": worker,
            "status": "failed", "error": f"{type(error).__name__}: {error}", "utc": parent.utc()})
        raise
    parent.create(out / f"worker_exit_rank{rank}.json", {"worker": worker, "status": "complete", "utc": parent.utc()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    execute(parser.parse_args().manifest.resolve())
