"""Default-off synchronous layer-shards/GPU-activation original Adam1 fit screen."""
import argparse
from contextlib import contextmanager
import importlib.util
import inspect
import os
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
PREFIX = "sft31-current-P2P-layer-sharded-owner-resume-20261010-"
ENTRY = Path(__file__).resolve()
PREP, AP = HERE / (PREFIX + "training-worker-preparation-v4.json"), HERE / (PREFIX + "training-admitted-plan-v4.json")
INHERITED = HERE / "sft31-current-GPU-accum-full-update1-resume-20261010-entry-v1.py"
BINDING = HERE / (PREFIX + "training-binding-v2.py")
INSTALLER = HERE / "sft31-current-GPU-resident-backward-resume-20261010-installer-v1.py"
GATES = HERE / "sft31-current-GPU-return-original6-resume-20261010-gates-v1.py"


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


base = load(INHERITED, "private_earned_GPU_accum_update1_for_layer_shards")
original, ROOT = base.original, base.ROOT
require, read, sha, write, routed = base.require, base.read, base.sha, base.write, base.routed
ACTIVE = base.ACTIVE
raw_route_init = base.raw_route_init
raw_frozen_weight_flag = base.raw_frozen_weight_flag
raw_enable_host_input_cache = base.raw_enable_host_input_cache
raw_init_memory_finish = base.raw_init_memory_finish
strict_training_step = base.strict_training_step
raw_training_ready = base.raw_training_ready
INSTALLER_SEAMS = (
    ('{"warmup": 120, "productive": 720}', '{"warmup": 120, "productive": 120}'),
    ('["complete_backward_calls"] == 420', '["complete_backward_calls"] == 120'),
    ('["False5_complete_backward_returns"] == 420', '["False5_complete_backward_returns"] == 120'),
    ('["regions_restored_before_accumulation"] == 840', '["regions_restored_before_accumulation"] == 240'),
    ('replica32 warmup/reset/sixupdate counts', 'replica32 warmup/reset/update1 counts'))
_base_load = base.load


def installer_source(source):
    current = routed(source, INSTALLER_SEAMS)
    require(routed(current, tuple((after, before) for before, after in reversed(INSTALLER_SEAMS))) == source,
            "Complete installer inverse; only productive endpoint/count declarations change")
    return current


def private_load(path, name):
    if Path(path) != INSTALLER:
        return _base_load(path, name)
    namespace = {"__file__": str(INSTALLER), "__name__": name}
    exec(compile(installer_source(INSTALLER.read_text()), str(INSTALLER) + ":private_Adam1_counts", "exec"), namespace)
    return SimpleNamespace(**namespace)


base.STRICT_HELPER, base.load = INSTALLER, private_load
_context_source = inspect.getsource(base.raw_route_context)
_context_before = "Observer-free raw replica32 GPU-accum update1 diagnostic; original final CPU casts; absolute accuracy, pilot and speed qualification held"
_context_after = "Observer-free layer-sharded raw replica32 GPU-activation/update1 fit diagnostic; tested GPU final casts; absolute accuracy, pilot and speed qualification held"
exec(compile(routed(_context_source, ((_context_before, _context_after),)),
             str(ENTRY) + ":private_truthful_update1_receipt", "exec"), vars(base))


def training_source(source, mode):
    current = routed(base.training_source(source, mode),
                     (("    torch.set_num_threads(2)", "    torch.set_num_threads(4)"),))
    current = load(BINDING, "frozen_layer_shard_source_seams").training_source(current)
    return routed(current, (('    if args.trajectory and args.model == "31b" and (args.activation_storage != "cpu" or not 1 <= args.repeats <= 12):\n        raise ValueError("31B continuous qualification requires CPU activation storage and at most twelve updates")', '    if not (args.trajectory and args.model == "31b" and args.activation_storage == "gpu" and args.repeats == 1):\n        raise ValueError("Private layer-shard GPU activation fit requires trajectory31b/gpu/repeats1")\n    _layer_shard_storage_guard(args.activation_storage)'),))


def route_main_source(source):
    marker = "    namespace['_strict_training_step']=_strict_training_step"
    return routed(base.route_main_source(source), (
        (marker, marker + "\n    namespace['_layer_shard_phase']=_layer_shard_phase\n    namespace['_layer_shard_storage_guard']=_layer_shard_storage_guard"),
        ("len(os.sched_getaffinity(0))==12", "len(os.sched_getaffinity(0))==24"),
        ("os.environ.get('OMP_NUM_THREADS')=='2'", "os.environ.get('OMP_NUM_THREADS')=='4'"),
        ("Exclusive all6/update1 CPU12 math2", "Exclusive all6/layer-shard update1 CPU24 math4")))


def raw_outer_source(source):
    marker = "    globals_['_strict_training_step']=_strict_training_step"
    return routed(base.raw_outer_source(source), ((marker, marker +
        "\n    globals_['_layer_shard_phase']=_layer_shard_phase\n    globals_['_layer_shard_storage_guard']=_layer_shard_storage_guard"),))


def admission(path):
    require(Path(path).resolve() == AP, "Exact NEW layer-shard Adam1 plan")
    prep, plan = read(PREP), read(path)
    require(set(plan) == set(prep) | {"root_source_admission"}
            and prep["default_off"] is True and prep["dispatch_allowed"] is False
            and plan["default_off"] is False and plan["dispatch_allowed"] is True,
            "Explicit independent root admission; held preparation cannot execute")
    mutable = {"default_off", "dispatch_allowed", "source_sha256", "hold_reason", "layer_sharded_binding"}
    require(all(plan[k] == value for k, value in prep.items() if k not in mutable),
            "Protected workload, GPU activation, raw codec, output and hard resource envelope")
    require(plan["layer_sharded_binding"] == {**prep["layer_sharded_binding"],
            "root_admitted": True, "source_review_passed": True}, "Only reviewed binding switches may change")
    review = plan["root_source_admission"]
    base.pinned_record(review, "Independent new worker and concrete binding review")
    require(review["source_review_passed"] is True and review["all_qualification_held"] is True
            and all(review["reviewed_source_sha256"][str(p)] == sha(p)
                    for p in (ENTRY, HERE / (PREFIX + "training-controller-v4.py"), BINDING, INSTALLER)),
            "Exact independent entry/controller/binding/installer source review")
    require(plan["source_sha256"] == {**prep["source_sha256"], str(PREP): sha(PREP),
            review["path"]: review["sha256"]}, "Exact AP source closure; MF adds AP only")
    for name, digest in plan["source_sha256"].items():
        require(sha(name) == digest, "Frozen layer-shard dependency changed: " + name)
    pristine = load(INHERITED, "untouched_earned_F_admission_namespace")
    earned = pristine.admission(pristine.AP)
    altered = mutable | {"root_source_admission", "budget", "raw_resident", "worker_arguments_by_arm",
        "schema", "job_label", "prepared_utc", "decision", "held_commands", "future_queue_schema",
        "resource_proposal", "status", "source_check", "source_preparation_verification", "scope", "qualification_policy",
        "source_registry_scope", "GPU_ready", "root_binding", "GPU_return_update1", "binding_prerequisites"}
    require(all(plan[k] == value for k, value in earned.items() if k not in altered),
            "Actual earned warmup/reset/batch0/Adam1/220LoRA/objective prerequisites unchanged")
    require(plan["qualification_policy"] == {**earned["qualification_policy"], "quality": 'New combined architecture. Actual finite/state/reducedgradient diagnostics required; actual one-update success does not qualify numericalaccuracy, pilot, fullsix, time-to-quality or sustainedhardware.'},
            "Only exact truthful combined-architecture quality declaration differs; all qualification gates unchanged")
    require(plan["budget"] == {**earned["budget"], "CPU_threads": 24, "worker_threads": 4}
            and plan["raw_resident"] == {**earned["raw_resident"], "cap_bytes_per_rank": 3045998592},
            "Only declared CPU allocation and raw storage cap differ")
    expected_argv = list(earned["worker_arguments_by_arm"]["candidate"])
    expected_argv[expected_argv.index("--activation-storage") + 1] = "gpu"
    require(plan["worker_arguments_by_arm"] == {"candidate": expected_argv},
            "Only activation storage argument changes; checkpoint replay remains original")
    require(review["GPU_return_architecture_prerequisites"] == plan["GPU_return_update1"]["architecture_prerequisites"],
            "Fresh actual two-card direct-return prerequisites are protected")
    load(GATES, "frozen_actual_return_architecture_gates").validate(
        {**plan, "GPU_return_original6": plan["GPU_return_update1"]}, base.pinned_record, require, sha)
    inventory = base.pinned_record(plan["binding_prerequisites"]["actual_inventory_binding_support"],
                                   "Actual source/lease/scalar CPU layer order prerequisite")
    require(inventory["status"] == "OBSERVED_CPU_LAYER_ORDER_COMPATIBLE_NEXT_BINDING_ONLY"
            and inventory["passed"] is True and inventory["metadata_only_runtime"]["passed"] is True
            and inventory["all6_prior_chronology_complete_clean_compatible"] is True
            and all(row["all6_collapsed_frontiers_identical"] is True for row in inventory["crossrank"].values()),
            "Observed CPU order supports only the new bounded collective correctness screen")
    return plan


def layer_shard_phase(phase, repetition, batch):
    require(ACTIVE and ACTIVE["scope"].protocol is not None, "Installed original layer protocol before phase")
    ACTIVE["scope"].protocol.phase(phase, repetition, batch)


def layer_shard_storage_guard(value):
    require(ACTIVE and ACTIVE["scope"] is not None and ACTIVE["mode"] == "candidate"
            and ACTIVE["rank"] in range(6), "Admitted actual all-six candidate activation storage scope")
    plan = ACTIVE["plan"]
    require(plan["default_off"] is False and plan["dispatch_allowed"] is True
            and plan["root_source_admission"]["source_review_passed"] is True
            and plan["root_source_admission"]["all_qualification_held"] is True
            and plan["phase"] == "training" and plan["endpoint_updates"] == {"candidate": 1},
            "Exact reviewed source-only fit admission before any framework/model initialization")
    binding = plan["layer_sharded_binding"]
    require(value == binding["activation_storage"] == "gpu" and binding["root_admitted"] is True
            and binding["source_review_passed"] is True and binding["rank_group"] == list(range(6))
            and binding["new_group_timeout_seconds"] == 120
            and os.environ.get("WORLD_SIZE") == "6" and os.environ.get("LOCAL_RANK") == str(ACTIVE["rank"])
            and os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") == plan["GPU_UUIDs"],
            "GPU activation allowed only for the actual reviewed physical0-5 one-update UUID/rank cohort")
    ACTIVE["scope"].storage_guard(value)


@contextmanager
def raw_route_context(native, output, rank, mode, plan):
    require(mode == "candidate", "One new layer-shard candidate only")
    import torch.distributed as dist
    binding = load(BINDING, "frozen_actual_layer_shard_scope_factory")
    prior_loader = base.base.load_helper
    base.base.load_helper = lambda: SimpleNamespace(**binding.make_scope_module(dist, plan["layer_sharded_binding"]))
    try:
        with base.raw_route_context(native, output, rank, mode, plan):
            yield
    finally:
        base.base.load_helper = prior_loader


def queued_leases(output, plan, plan_path, mode):
    scope = {**vars(original), **globals()}
    exec(compile(inspect.getsource(original.queued_leases), str(ENTRY) + ":actual_layer_shard_leases", "exec"), scope)
    return scope["queued_leases"](output, plan, plan_path, mode)


def run(mode, output):
    require(mode == "candidate", "One genuine original update1; no native rerun")
    scope = {**vars(original), **globals(), "initializer_only_source": lambda source: training_source(source, mode),
        "_raw_route_init": raw_route_init, "_raw_route_context": raw_route_context,
        "_raw_frozen_weight_flag": raw_frozen_weight_flag, "_raw_enable_host_input_cache": raw_enable_host_input_cache,
        "_raw_init_memory_finish": raw_init_memory_finish, "_raw_training_ready": raw_training_ready,
        "_strict_training_step": strict_training_step, "_layer_shard_phase": layer_shard_phase,
        "_layer_shard_storage_guard": layer_shard_storage_guard}
    exec(compile(raw_outer_source(inspect.getsource(original.run)), str(ENTRY) + ":actual_layer_shard_nested_initializer", "exec"), scope)
    scope["run"](mode, output)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", action="store_true"); parser.add_argument("--plan", type=Path)
    parser.add_argument("--mode", choices=("candidate",)); parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not args.run:
        print('{"default_off":true,"framework_imports":0,"GPU_calls":0}')
        return
    require(args.plan == AP and args.mode and args.output, "Exact held layer-shard entry")
    run(args.mode, args.output)


if __name__ == "__main__": main()
