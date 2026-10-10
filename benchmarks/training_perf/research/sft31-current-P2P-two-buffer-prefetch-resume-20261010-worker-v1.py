"""Default-off centered Adam1 learner; forward raw-weight prefetch only."""
import argparse
import importlib.util
from pathlib import Path
from types import FunctionType

HERE = Path(__file__).resolve().parent
PREFIX = "sft31-current-P2P-two-buffer-prefetch-resume-20261010-"
ENTRY = Path(__file__).resolve()
PREP, AP = (HERE / (PREFIX + name) for name in ("prepare-v1.json", "admitted-v1.json"))
PRIOR = HERE / "sft31-current-attention-centered-BF16-training-resume-20261010-worker-v1.py"
BINDING = HERE / (PREFIX + "binding-v1.py")
CANDIDATE = HERE / (PREFIX + "candidate-v1.py")
CAP = 3346366464


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


base = load(PRIOR, "private_centered_forward_prefetch_Adam1")
ROOT, original = base.ROOT, base.original
require, read, sha, write, routed = base.require, base.read, base.sha, base.write, base.routed
# This namespace belongs to this new worker only. Frozen files remain untouched.
base.worker.worker.BINDING = BINDING
training_source, raw_outer_source, route_main_source = base.training_source, base.raw_outer_source, base.route_main_source
raw_route_init, raw_route_context = base.raw_route_init, base.raw_route_context
raw_frozen_weight_flag, raw_enable_host_input_cache = base.raw_frozen_weight_flag, base.raw_enable_host_input_cache
raw_init_memory_finish, raw_training_ready = base.raw_init_memory_finish, base.raw_training_ready
strict_training_step = base.strict_training_step
layer_shard_phase, layer_shard_storage_guard = base.layer_shard_phase, base.layer_shard_storage_guard


def admission(path):
    require(Path(path).resolve() == AP, "Exact new forward-prefetch Adam1 plan")
    prep, plan = read(PREP), read(path)
    require(set(plan) == set(prep) | {"root_source_admission"}
            and prep["default_off"] is True and prep["dispatch_allowed"] is False
            and plan["default_off"] is False and plan["dispatch_allowed"] is True,
            "Fresh root admission; preparation cannot dispatch")
    mutable = {"default_off", "dispatch_allowed", "source_sha256", "hold_reason", "two_buffer_prefetch"}
    require(all(plan[k] == value for k, value in prep.items() if k not in mutable),
            "Protected workload, resources, arithmetic and evidence")
    require(plan["two_buffer_prefetch"] == {**prep["two_buffer_prefetch"],
            "root_admitted": True, "source_review_passed": True}, "Only reviewed pipeline switches")
    review = plan["root_source_admission"]
    require(sha(review["path"]) == review["sha256"] and review["source_review_passed"] is True
            and review["all_qualification_held"] is True, "Exact root source review")
    paths = (ENTRY, HERE / (PREFIX + "controller-v1.py"), BINDING, CANDIDATE)
    require(all(review["reviewed_source_sha256"][str(p)] == sha(p) for p in paths),
            "Reviewed actual worker/controller/binding/owner")
    require(plan["source_sha256"] == {**prep["source_sha256"], str(PREP): sha(PREP),
            review["path"]: review["sha256"]}, "Exact source closure; queue adds AP only")
    for name, digest in plan["source_sha256"].items():
        require(sha(name) == digest, "Changed source dependency: " + name)
    pristine = load(PRIOR, "pristine_centered_Adam1_admission_only")
    earned = pristine.admission(pristine.AP)
    changed = {"schema", "prepared_utc", "default_off", "dispatch_allowed", "job_label", "decision",
               "hold_reason", "source_sha256", "root_source_admission", "root_binding", "held_commands",
               "future_queue_schema", "source_check", "source_preparation_verification", "scope",
               "raw_resident", "two_buffer_prefetch", "prefetch_prerequisites"}
    require(all(plan[k] == value for k, value in earned.items() if k not in changed),
            "Original centered warm/reset/batch0/Adam1, precision, objective and bounds preserved")
    require(plan["raw_resident"] == {**earned["raw_resident"], "cap_bytes_per_rank": CAP},
            "Only one extra bounded packed raw-layer buffer")
    require(plan["budget"] == earned["budget"] and plan["endpoint_updates"] == {"candidate": 1},
            "Inherited actual six-GPU allocation and bounded one-update screen")
    prerequisite = plan["prefetch_prerequisites"]
    runtime = base.pinned(prerequisite["centered_Adam1_runtime"], "Actual centered Adam1 runtime")
    finite = base.pinned(prerequisite["centered_Adam1_finite"], "Actual centered Adam1 finite state")
    proof = base.pinned(prerequisite["CPU_pipeline_proof"], "Source-only slot/order/error proof")
    require(runtime["runtime_metadata_closure_passed"] is True and runtime["source_archive_closure"]["passed"] is True
            and finite["tensor_integrity_passed"] is True and finite["actual_productive_updates"] == 1,
            "Closed actual centered learner prerequisite; no quality inheritance")
    require(proof["passed"] is True, "Pipeline CPU proof must pass before GPU admission")
    require(plan["two_buffer_prefetch"]["phase"] == "forward_only"
            and plan["two_buffer_prefetch"]["raw_cap_bytes_per_rank"] == CAP
            and plan["two_buffer_prefetch"]["CPU_tensor_staging"] is False,
            "Exact forward-only direct-P2P diagnostic contract")
    return plan


_run_namespace = {**vars(base), **globals()}
queued_leases = FunctionType(base.queued_leases.__code__, _run_namespace, "queued_leases")
_run_namespace["queued_leases"] = queued_leases
run = FunctionType(base.run.__code__, _run_namespace, "run")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", action="store_true"); parser.add_argument("--plan", type=Path)
    parser.add_argument("--mode", choices=("candidate",)); parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not args.run:
        print('{"default_off":true,"framework_imports":0,"GPU_calls":0}')
        return
    require(args.plan == AP and args.mode and args.output, "Exact new bounded worker")
    run(args.mode, args.output)


if __name__ == "__main__":
    main()
