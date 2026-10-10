"""CPU-only held packet for a single forward-prefetch correctness screen."""
import ast
from datetime import datetime, timezone
import hashlib
import importlib.util
import inspect
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
PREFIX = "sft31-current-P2P-two-buffer-prefetch-resume-20261010-"


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


def pin(path):
    path = Path(path).resolve()
    return {"path": str(path), "bytes": path.stat().st_size,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def main():
    worker = load(HERE / (PREFIX + "worker-v1.py"), "held_new_prefetch_worker_preparation")
    controller = load(HERE / (PREFIX + "controller-v1.py"), "held_new_prefetch_controller_preparation")
    binding = load(worker.BINDING, "held_new_prefetch_binding_preparation")
    pristine = load(worker.PRIOR, "untouched_centered_admission_preparation")
    earned = pristine.admission(pristine.AP)
    old_prerequisites = json.loads((HERE / "sft31-current-attention-centered-BF16-training-resume-20261010-prepare-original6-v1.json").read_text())["original6_prerequisites"]
    prerequisites = {"centered_Adam1_runtime": old_prerequisites["centered_Adam1_metadata"],
                     "centered_Adam1_finite": old_prerequisites["centered_Adam1_finite"],
                     "CPU_pipeline_proof": pin(HERE / (PREFIX + "proof-v1.json")),
                     "source_ordering_audit": pin(HERE / (PREFIX + "ordering-audit-v1.json"))}
    proof = json.loads(Path(prerequisites["CPU_pipeline_proof"]["path"]).read_text())
    worker.require(proof["passed"] is True, "Actual source-only proof prerequisite")
    files = [Path(__file__).resolve(), worker.ENTRY, HERE / (PREFIX + "controller-v1.py"),
             worker.BINDING, worker.CANDIDATE, HERE / (PREFIX + "proof-v1.py"),
             HERE / (PREFIX + "guide-v1.md"), pristine.AP]
    files += [Path(ref["path"]) for ref in prerequisites.values()]
    # Installed FSDP sources are archived alongside the exact candidate.
    installed = worker.ROOT / "benchmarks/.venv/lib/python3.12/site-packages/torch"
    files += [installed / name for name in (
        "distributed/distributed_c10d.py", "distributed/fsdp/_fully_shard/_fsdp_state.py",
        "distributed/fsdp/_fully_shard/_fsdp_param_group.py", "distributed/fsdp/_fully_shard/_fsdp_collectives.py")]
    pins = {ref["path"]: ref["sha256"] for ref in map(pin, files)}
    inherited_map = dict(earned["source_sha256"])
    worker.require(all(path not in inherited_map or inherited_map[path] == digest for path, digest in pins.items()),
                   "No inherited pin may be silently overwritten")
    source_map = {**inherited_map, **pins}
    for path, digest in source_map.items():
        worker.require(worker.sha(path) == digest, "Fresh complete source closure")
    outer = worker.raw_outer_source(inspect.getsource(worker.original.run))
    main_route = worker.route_main_source(inspect.getsource(worker.original.load_prior().main))
    controller_body = controller.controller_source()
    for source in (outer, main_route, controller_body): ast.parse(source)
    worker.require(not any(name in sys.modules for name in ("torch", "triton", "numpy")),
                   "Preparation imports no framework and creates no CUDA context")
    plan = {**earned,
        "schema": "held_forward_only_P2P_two_buffer_centered_Adam1_v1",
        "prepared_utc": datetime.now(timezone.utc).isoformat(), "default_off": True, "dispatch_allowed": False,
        "job_label": "sft31_current_forward_P2P_two_buffer_prefetch_Adam1_resume_20261010_v1",
        "decision": "Verify forward direct-GPU packed-weight overlap, all-rank raw collective order, represented-byte integrity, slot lifetime and original genuine Adam1 before any matched performance or sustained promotion.",
        "scope": "Existing centered learner arithmetic; warm/reset/original batch0/Adam1; forward raw-next prefetch, unchanged synchronous backward. Source-only preparation is not fit or ordering runtime proof.",
        "hold_reason": "Fresh root source review/admission and live exclusive six-GPU allocation required.",
        "source_sha256": source_map,
        "raw_resident": {**earned["raw_resident"], "cap_bytes_per_rank": worker.CAP},
        "two_buffer_prefetch": {"root_admitted": False, "source_review_passed": False,
            "phase": "forward_only", "raw_cap_bytes_per_rank": worker.CAP,
            "extra_buffer_bytes": 300367872, "CPU_tensor_staging": False,
            "backward_prefetch": False, "native_peer_atomics_required": False,
            "existing_transition_joins_preserved": True, "target_sustained_seconds": 600,
            "target_average_useful_MFU_percent": 25, "performance_or_quality_qualified": False},
        "prefetch_prerequisites": prerequisites,
        "root_binding": {"AP_path": str(worker.AP), "MF_path": str(HERE / (PREFIX + "queue-manifest-v1.json")),
            "source_closure": "AP=prepare.source_sha256+PREP+rootreview; MF=AP.source_sha256+AP"},
        "held_commands": {"controller": [str(worker.ROOT / "benchmarks/.venv/bin/python"),
            str(HERE / (PREFIX + "controller-v1.py")), "--run", "--plan", str(worker.AP), "--output", "{output}"]},
        "source_preparation_verification": {"framework_imports": 0, "GPU_calls": 0,
            "worker_outer_source_sha256": hashlib.sha256(outer.encode()).hexdigest(),
            "worker_main_source_sha256": hashlib.sha256(main_route.encode()).hexdigest(),
            "controller_source_sha256": hashlib.sha256(controller_body.encode()).hexdigest(),
            "new_binding_path": str(worker.base.worker.worker.BINDING),
            "new_run_entry": str(worker.run.__globals__["ENTRY"]),
            "inherited_resource_limits_preserved": True,
            "design_180_210_second_proposal_replaced_by_earned_240_300_second_envelope": True}}
    plan.pop("root_source_admission")
    future = dict(earned["future_queue_schema"])
    future.update(command=plan["held_commands"]["controller"], label=plan["job_label"], decision=plan["decision"])
    plan["future_queue_schema"] = future
    worker.write(worker.PREP, plan)
    print(json.dumps({"held_packet": pin(worker.PREP), "source_files": len(source_map),
                      "source_logical_bytes": sum(Path(p).stat().st_size for p in source_map),
                      "GPU_calls": 0, "framework_imports": 0}))


if __name__ == "__main__": main()
