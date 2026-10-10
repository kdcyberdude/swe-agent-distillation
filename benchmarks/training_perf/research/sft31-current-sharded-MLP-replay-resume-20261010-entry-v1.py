"""Default-off inner-MLP-checkpoint bypass on the frozen sharded Adam1 worker."""
import argparse
from contextlib import contextmanager
import importlib.util
import inspect
from pathlib import Path
from types import FunctionType

HERE = Path(__file__).resolve().parent
PREFIX = "sft31-current-sharded-MLP-replay-resume-20261010-"
ENTRY = Path(__file__).resolve()
PREP, AP = HERE / (PREFIX + "preparation-v1.json"), HERE / (PREFIX + "admitted-plan-v1.json")
PRIOR = HERE / "sft31-current-P2P-layer-sharded-owner-resume-20261010-training-entry-v4.py"


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


worker = load(PRIOR, "frozen_sharded_GPU_activation_Adam1")
ROOT, original = worker.ROOT, worker.original
require, read, sha, write = worker.require, worker.read, worker.sha, worker.write
training_source, raw_outer_source = worker.training_source, worker.raw_outer_source
raw_route_init, raw_frozen_weight_flag = worker.raw_route_init, worker.raw_frozen_weight_flag
raw_enable_host_input_cache, raw_init_memory_finish = worker.raw_enable_host_input_cache, worker.raw_init_memory_finish
strict_training_step = worker.strict_training_step
layer_shard_phase, layer_shard_storage_guard = worker.layer_shard_phase, worker.layer_shard_storage_guard
route_main_source = worker.route_main_source
MLP_INSTALL = None


def admission(path):
    require(Path(path).resolve() == AP, "Exact NEW inner-MLP replay Adam1 plan")
    prep, plan = read(PREP), read(path)
    require(set(plan) == set(prep) | {"root_source_admission"}
            and prep["default_off"] is True and prep["dispatch_allowed"] is False
            and plan["default_off"] is False and plan["dispatch_allowed"] is True,
            "Independent root admission; held MLP preparation cannot execute")
    mutable = {"default_off", "dispatch_allowed", "source_sha256", "hold_reason", "layer_sharded_binding", "inner_mlp_replay"}
    require(all(plan[k] == value for k, value in prep.items() if k not in mutable),
            "Protected new recipe, objective, bounds and qualification holds")
    for key in ("layer_sharded_binding", "inner_mlp_replay"):
        require(plan[key] == {**prep[key], "root_admitted": True, "source_review_passed": True},
                "Only exact reviewed binding switches may change")
    review = plan["root_source_admission"]
    worker.base.pinned_record(review, "Independent inner-MLP source review")
    require(review["source_review_passed"] is True and review["all_qualification_held"] is True,
            "Source-only review cannot promote training/performance qualification")
    paths = (ENTRY, HERE / (PREFIX + "controller-v1.py"), HERE / (PREFIX + "candidate-v1.py"),
             HERE / (PREFIX + "installer-v1.py"), worker.BINDING, worker.INSTALLER)
    require(all(review["reviewed_source_sha256"][str(p)] == sha(p) for p in paths),
            "Exact new worker/controller/MLP fork/helper and unchanged raw/attention bindings")
    require(plan["source_sha256"] == {**prep["source_sha256"], str(PREP): sha(PREP),
                                     review["path"]: review["sha256"]}, "Exact AP closure; MF adds AP only")
    for name, digest in plan["source_sha256"].items():
        require(sha(name) == digest, "Frozen inner-MLP dependency changed: " + name)
    earned = worker.admission(worker.AP)
    altered = {"schema", "prepared_utc", "job_label", "decision", "hold_reason", "source_sha256",
               "root_binding", "held_commands", "future_queue_schema", "source_check",
               "source_preparation_verification", "scope", "inner_mlp_replay", "replay_prerequisites",
               "active_performance_target", "root_source_admission"}
    require(all(plan[k] == value for k, value in earned.items() if k not in altered),
            "Actual admitted sharded V4 workload/flags/tensor source/codec/CPU and GPU caps unchanged")
    runtime = worker.base.pinned_record(review["previous_runtime_metadata_closure"], "Actual prior V4 runtime closure")
    finite = worker.base.pinned_record(review["previous_finite_state_closure"], "Actual prior V4 finite Adam1 closure")
    prior = plan["replay_prerequisites"]
    require(runtime["runtime_metadata_closure_passed"] is True and finite["tensor_integrity_passed"] is True
            and review["previous_runtime_metadata_closure"] == prior["previous_runtime_metadata_closure"]
            and review["previous_finite_state_closure"] == prior["previous_finite_state_closure"]
            and runtime["postrun_source_archive_closure"] == prior["previous_postrun_source_closure"]
            and finite["actual_V4_runtime_metadata_closure"] == review["previous_runtime_metadata_closure"]
            and finite["job_label"] == earned["job_label"] and finite["passed"] is True
            and finite["actual_scan_logical_payload_bytes"] == 351104240 and all(finite["gates"].values())
            and all(value is False for value in runtime["qualification"].values())
            and all(value is False for value in finite["qualification"].values()),
            "Actual previous fit/runtime and one-pass finite state precede a new replay experiment")
    return plan


def raw_training_ready(policy):
    worker.raw_training_ready(policy)
    require(MLP_INSTALL is not None, "Private replay context exists before training-ready callback")
    MLP_INSTALL(policy)


@contextmanager
def raw_route_context(native, output, rank, mode, plan):
    global MLP_INSTALL
    require(MLP_INSTALL is None, "One actual private MLP installation context")
    helper = load(HERE / (PREFIX + "installer-v1.py"), "private_inner_MLP_replay_installation")
    with worker.raw_route_context(native, output, rank, mode, plan):
        try:
            with helper.installation(output, rank, mode, plan, write) as install:
                MLP_INSTALL = install
                yield
        finally:
            MLP_INSTALL = None


_run_namespace = {**vars(worker), **globals()}
queued_leases = FunctionType(worker.queued_leases.__code__, _run_namespace, "queued_leases")
_run_namespace["queued_leases"] = queued_leases
run = FunctionType(worker.run.__code__, _run_namespace, "run")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", action="store_true"); parser.add_argument("--plan", type=Path)
    parser.add_argument("--mode", choices=("candidate",)); parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not args.run:
        print('{"default_off":true,"framework_imports":0,"GPU_calls":0}')
        return
    require(args.plan == AP and args.mode and args.output, "Exact held MLP replay entry")
    run(args.mode, args.output)


if __name__ == "__main__": main()
