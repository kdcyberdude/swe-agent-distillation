"""Default-off original Adam1 learner with private centered attention dispatch."""
import argparse
from contextlib import contextmanager
import importlib.util
import inspect
from pathlib import Path
from types import FunctionType

HERE = Path(__file__).resolve().parent
PREFIX = "sft31-current-attention-centered-BF16-training-resume-20261010-"
ENTRY = Path(__file__).resolve()
PREP, AP = HERE / (PREFIX + "prepare-short-v1.json"), HERE / (PREFIX + "admitted-short-v1.json")
INSTALLER = HERE / (PREFIX + "installer-v1.py")
PRIOR = HERE / "sft31-current-sharded-MLP-replay-resume-20261010-entry-v1.py"


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


worker = load(PRIOR, "private_current_MLP_centered_attention_Adam1")
ROOT, original = worker.ROOT, worker.original
require, read, sha, write = worker.require, worker.read, worker.sha, worker.write
routed = worker.worker.routed
raw = worker.worker.base
raw.STRICT_HELPER = INSTALLER
# The old private loader only transforms its old installer path. This NEW path
# is loaded directly, so the native backward class and old Scope stay untouched.
CONTEXT_SEAMS = (
    ('record["complete_backward_calls"] == record["False5_complete_backward_returns"] == 120',
     'record["regions_restored"] == 360 and record["manual_mm_ledger"]["BF16_input_mm"] == 64320'),
    ('"60 original attention layers times warmup plus one productive backward"',
     '"New manual warm/reset/Adam1:240FW/120VJP/360restores/64320mm"'),
    ('"strict_scopes": records', '"manual_attention_scopes": records'),
    ('GPU-accum-update1-backward-rank', 'centered-attention-update1-backward-rank'),
    ('Observer-free layer-sharded raw replica32 GPU-activation/update1 fit diagnostic; tested GPU final casts; absolute accuracy, pilot and speed qualification held',
     'Observer-free centered BF16 local/global common-forward learner diagnostic; numerical, pilot and speed qualification held'))
CONTEXT_ANCESTOR = routed(worker.worker._context_source,
    ((worker.worker._context_before, worker.worker._context_after),))
CONTEXT_SOURCE = routed(CONTEXT_ANCESTOR, CONTEXT_SEAMS)
exec(compile(CONTEXT_SOURCE, str(ENTRY) + ":private_manual_attention_cleanup", "exec"), vars(raw))

training_source, raw_outer_source = worker.training_source, worker.raw_outer_source
raw_route_init, raw_route_context = worker.raw_route_init, worker.raw_route_context
raw_frozen_weight_flag, raw_enable_host_input_cache = worker.raw_frozen_weight_flag, worker.raw_enable_host_input_cache
raw_init_memory_finish, raw_training_ready = worker.raw_init_memory_finish, worker.raw_training_ready
strict_training_step = worker.strict_training_step
layer_shard_phase, layer_shard_storage_guard = worker.layer_shard_phase, worker.layer_shard_storage_guard
WORKSPACE_SEAM = (
    "    import torch\n",
    "    require(os.environ.get('CUBLAS_WORKSPACE_CONFIG')==':4096:8','Pre-CUDA centered BF16 workspace')\n    import torch\n")


def route_main_source(source):
    return routed(worker.route_main_source(source), (WORKSPACE_SEAM,))


def pinned(ref, label):
    path = Path(ref["path"])
    require(path.stat().st_size == ref["bytes"] and sha(path) == ref["sha256"], label + " exact metadata pin")
    return read(path)


def validate_plan(prep, plan, earned, review):
    require(set(plan) == set(prep) | {"root_source_admission"}
            and prep["default_off"] is True and prep["dispatch_allowed"] is False
            and plan["default_off"] is False and plan["dispatch_allowed"] is True,
            "Independent root admission; held centered preparation cannot execute")
    mutable = {"default_off", "dispatch_allowed", "source_sha256", "hold_reason",
               "layer_sharded_binding", "inner_mlp_replay", "centered_attention"}
    require(all(plan[k] == value for k, value in prep.items() if k not in mutable),
            "Protected current original Adam1 workload, objective, resource and quality requirements")
    for key in ("layer_sharded_binding", "inner_mlp_replay", "centered_attention"):
        require(plan[key] == {**prep[key], "root_admitted": True, "source_review_passed": True},
                "Only exact reviewed private installation switches may change")
    altered = mutable | {"schema", "prepared_utc", "job_label", "decision", "root_binding", "held_commands",
        "future_queue_schema", "source_check", "source_preparation_verification", "scope",
        "attention_prerequisites", "active_performance_target", "root_source_admission"}
    require(set(prep) - set(earned) == {"centered_attention", "attention_prerequisites"}
            and all(plan[k] == value for k, value in earned.items() if k not in altered),
            "Actual admitted current MLP/P2P/GPUactivation learner unchanged except attention dispatch")
    require(review["source_review_passed"] is True and review["all_qualification_held"] is True,
            "Root source review cannot promote quality or performance")
    require(review["attention_prerequisites"] == plan["attention_prerequisites"],
            "Actual local/global operation and current learner prerequisite pins")
    require(plan["endpoint_updates"] == {"candidate": 1} and plan["phase"] == "training"
            and plan["budget"] == earned["budget"] and plan["worker_arguments_by_arm"] == earned["worker_arguments_by_arm"],
            "Original warm/reset/one genuine update, examples, optimizer and limits")


def admission(path):
    require(Path(path).resolve() == AP, "Exact NEW centered attention short learner plan")
    prep, plan = read(PREP), read(path)
    review = plan["root_source_admission"]
    require(sha(review["path"]) == review["sha256"], "Pinned independent root source review")
    paths = (ENTRY, HERE / (PREFIX + "controller-v1.py"), INSTALLER, HERE / (PREFIX + "candidate-v1.py"))
    require(all(review["reviewed_source_sha256"][str(p)] == sha(p) for p in paths),
            "Reviewed actual worker/controller/manual installer and core")
    require(plan["source_sha256"] == {**prep["source_sha256"], str(PREP): sha(PREP),
            review["path"]: review["sha256"]}, "Exact AP source closure; MF adds AP only")
    for name, digest in plan["source_sha256"].items():
        require(sha(name) == digest, "Frozen learner source changed: " + name)
    # Pristine historical namespaces are required: the execution namespace has
    # a NEW installer, whose review key must never be substituted into old APIs.
    pristine = load(PRIOR, "untouched_earned_MLP_admission_namespace")
    earned = pristine.admission(pristine.AP)
    validate_plan(prep, plan, earned, review)
    prerequisites = plan["attention_prerequisites"]
    local = pinned(prerequisites["local_operation"], "Earned local operation")
    global_ = pinned(prerequisites["global_operation"], "Earned global operation")
    runtime = pinned(prerequisites["current_MLP_runtime"], "Current learner metadata")
    finite = pinned(prerequisites["current_MLP_actual_finite"], "Current learner finite state")
    require(local["local_operation_precision_screen_passed"] is True and local["passed"] is True
            and global_["all_actual_source_runtime_closure_passed"] is True
            and global_["all8_predeclared_BF16_precision_screens_passed"] is True
            and global_["all8_exact_repeat_diagnostics_passed"] is True,
            "Both retained operation gates precede new full learner arithmetic")
    require(runtime["runtime_metadata_closure_passed"] is True and finite["passed"] is True
            and finite["tensor_integrity_passed"] is True,
            "Closed current all6 learner fit/cleanup and finite Adam1 prerequisite")
    require(all(value is False for value in runtime["qualification"].values()),
            "Current timing remains diagnostic, no inherited learner quality")
    return plan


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
    require(args.plan == AP and args.mode and args.output, "Exact held centered attention Adam1 worker")
    run(args.mode, args.output)


if __name__ == "__main__": main()
