"""Held original six updates; current grouped best versus raw frozen ownership."""
import argparse
import ast
from contextlib import contextmanager
import importlib.util
import inspect
from pathlib import Path

HERE = Path(__file__).resolve().parent
PREFIX = "sft31-current-raw-resident-original6-training-resume-20261009-"
ENTRY = Path(__file__).resolve()
PREP, AP = HERE / (PREFIX + "preparation-v1.json"), HERE / (PREFIX + "admitted-plan-v1.json")
BASE = HERE / "sft31-current-raw-resident-training-resume-20261009-entry-v3.py"
BINDING = HERE / "sft31-current-grouped-training-binding-resume-20261009-helper-v1.py"


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


base = load(BASE, "frozen_raw_init_source_routes")
original, ROOT = base.original, base.ROOT
require, read, sha, write, routed = base.require, base.read, base.sha, base.write, base.routed
ACTIVE = base.ACTIVE
raw_route_init = base.raw_route_init
raw_frozen_weight_flag = base.raw_frozen_weight_flag
raw_enable_host_input_cache = base.raw_enable_host_input_cache
raw_init_memory_finish = base.raw_init_memory_finish  # Namespace compatibility only; never called by this route.


def training_source(source, mode):
    current = base.training_source(source, mode, "training")
    return routed(current, ((original.AFTER, original.AFTER + "\n        _raw_training_ready(policy)"),))


def route_main_source(source):
    current = base.route_main_source(source)
    before = "    namespace.update(_raw_frozen_weight_flag=_raw_frozen_weight_flag,_raw_enable_host_input_cache=_raw_enable_host_input_cache,_raw_init_memory_finish=_raw_init_memory_finish)"
    return routed(current, ((before, before + "\n    namespace['_raw_training_ready']=_raw_training_ready"),))


def raw_outer_source(source):
    current = base.raw_outer_source(source)
    before = "    globals_.update(_raw_route_context=_raw_route_context,_raw_frozen_weight_flag=_raw_frozen_weight_flag,_raw_enable_host_input_cache=_raw_enable_host_input_cache,_raw_init_memory_finish=_raw_init_memory_finish)"
    return routed(current, ((before, before + "\n    globals_['_raw_training_ready']=_raw_training_ready"),))


def pinned_record(ref, label):
    require(sha(ref["path"]) == ref["sha256"], label + " pin")
    return read(ref["path"])


def admission(path):
    require(Path(path).resolve() == AP, "Exact held original6 raw-owner plan")
    prep, plan = read(PREP), read(path)
    require(set(plan) == set(prep) | {"root_source_admission"}
            and prep["default_off"] is True and prep["dispatch_allowed"] is False
            and plan["default_off"] is False and plan["dispatch_allowed"] is True, "Explicit primary admission")
    require(all(plan[k] == v for k, v in prep.items() if k not in
                ("default_off", "dispatch_allowed", "source_sha256", "hold_reason")),
            "Protected current-best control and original6 workload/resources")
    root = plan["root_source_admission"]
    pinned_record(root, "Independent route/admission review")
    refs = [root["one_gate_prerequisite"], root["init_memory_prerequisite"]]
    require(plan["source_sha256"] == {**prep["source_sha256"], str(PREP): sha(PREP),
            root["path"]: root["sha256"], **{r["path"]: r["sha256"] for r in refs}},
            "Exact held source closure plus actual prerequisites")
    for name, digest in plan["source_sha256"].items():
        require(sha(name) == digest, "Frozen original6 source changed: " + name)
    qualified = pinned_record(plan["current_qualified_control"], "Current grouped best")
    require(qualified["performance_qualified"] is True and qualified["training_quality_qualified"] is True
            and qualified["initializer_exact_state_proof_reused"]["all_six_state_and_aliases_exact"] is True
            and qualified["initializer_exact_state_proof_reused"]["managed_frozen_projections"] == 410,
            "Comparable current best must remain qualified")
    operation = pinned_record(root["one_gate_prerequisite"], "Corrected actual one-gate")
    require(root["corrected_one_gate_revision"] >= 3 and operation["status"] ==
            "ONE_GATE_RAW_OWNER_AUTOGRAD_REGRESSION_AND_META_INVERSE_PASS_ABSOLUTE_ACCURACY_HELD"
            and operation["actual410_deregistered_220_LoRA_preserved_meta_only"] is True
            and operation["represented_weight_complete_byte_exact"] is True,
            "Corrected actual one-gate regression/lifetime gate must pass first; historical accuracy holds remain")
    # The already qualified grouped-control initializer/full-training evidence is reused above.
    # Only the new candidate needs an actual raw-residency initialization gate.
    record = pinned_record(root["init_memory_prerequisite"], "Actual candidate six-rank initialization")
    require(record["status"] == "INIT_AND_RAW_RESIDENCY_ONLY_PASS_TRAINING_PEAK_UNKNOWN"
            and len(record["records"]) == 6, "Original frozen candidate init gate status")
    rows = record["records"]
    require({row["rank"] for row in rows} == set(range(6)), "All six actual candidate init ranks")
    for row in rows:
        rank = row["rank"]
        require(row["mode"] == "candidate" and row["phase"] == "init_only" and row["actual_training_updates"] == 0
                and row["trainable_parameter_objects"] == 220 and row["head_alias"] is True
                and row["native_registered_weights"] == 0 and row["raw_owner_bytes"] == 16473784320
                and row["allocator_cap_bytes"] == (plan["budget"]["GPU_memory_MiB"][str(rank)] - 1024) * 2 ** 20
                and row["allocator_peak_bytes"] <= row["allocator_cap_bytes"]
                and row["UUID"].removeprefix("GPU-").lower() == plan["GPU_UUIDs"][rank].removeprefix("GPU-").lower(),
                "Actual candidate init ownership, LoRA, alias, physical allocation and memory prerequisite")
    require(plan["phase"] == "training" and plan["endpoint_updates"] == {"control": 6, "candidate": 6}
            and plan["worker_arguments_by_arm"]["control"] == plan["worker_arguments_by_arm"]["candidate"]
            and plan["grouped_forward_reuse"]["both_arms"] is True,
            "Original matching six updates with current qualified grouped output reuse in both arms")
    return plan


@contextmanager
def raw_route_context(native, output, rank, mode, plan):
    require(not ACTIVE, "One actual nested original training namespace")
    helper = base.load_helper()
    binding = load(BINDING, "qualified_grouped_binding_for_raw_comparison")
    completed, grouped = False, None
    try:
        with helper.route_context(native, output, rank, mode, plan, write) as scope:
            # Restore the sibling and MLP hooks before closing the raw owner/prepared hook.
            with binding.training_binding(native, True) as (grouped, install):
                ACTIVE.update(helper=helper, scope=scope, mode=mode, plan=plan,
                              output=output, rank=rank, group_install=install, training_ready=False)
                yield
                require(ACTIVE["training_ready"], "Original initializer callback was executed")
        completed = True
    finally:
        ACTIVE.clear()
        write(output / f"raw-original6-grouped-binding-rank{rank}.json", {
            "mode": mode, "rank": rank, "phase": "training", "completed": completed,
            "binding_sha256": sha(BINDING), "grouped_forward_reuse_both_arms": True, "stats": grouped,
            "original_percall_BF16_input_VJP": True, "no_automatic_quality_or_performance_promotion": True})


def raw_training_ready(policy):
    require(ACTIVE and ACTIVE["plan"]["phase"] == "training" and not ACTIVE["training_ready"],
            "One shared after-original-init before-warmup training callback")
    ACTIVE["group_install"](policy)
    if ACTIVE["mode"] == "candidate":
        ACTIVE["scope"].preload_all_raw()
    ACTIVE["training_ready"] = True
    write(ACTIVE["output"] / f"raw-original6-ready-rank{ACTIVE['rank']}.json", {
        "phase": "training", "mode": ACTIVE["mode"], "rank": ACTIVE["rank"],
        "grouped_MLP_bindings": 60, "raw_owner_bytes": ACTIVE["scope"].owner.raw_bytes if ACTIVE["scope"] else 0,
        "warmup_and_measured_training_not_yet_executed": True,
        "useful_FLOP_denominator_scope": "Original represented model; registration changes are storage ownership only"})


def queued_leases(output, plan, plan_path, mode):
    scope = {**vars(original), **globals()}
    exec(compile(inspect.getsource(original.queued_leases), str(ENTRY) + ":original_lease_route", "exec"), scope)
    return scope["queued_leases"](output, plan, plan_path, mode)


def run(mode, output):
    scope = {**vars(original), **globals(), "initializer_only_source": lambda source: training_source(source, mode),
             "_raw_route_init": raw_route_init, "_raw_route_context": raw_route_context,
             "_raw_frozen_weight_flag": raw_frozen_weight_flag, "_raw_enable_host_input_cache": raw_enable_host_input_cache,
             "_raw_init_memory_finish": raw_init_memory_finish, "_raw_training_ready": raw_training_ready}
    exec(compile(raw_outer_source(inspect.getsource(original.run)), str(ENTRY) + ":actual_original6_raw_factory_route", "exec"), scope)
    scope["run"](mode, output)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", action="store_true"); parser.add_argument("--plan", type=Path)
    parser.add_argument("--mode", choices=("control", "candidate")); parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not args.run:
        print('{"default_off":true,"framework_imports":0,"GPU_calls":0}')
        return
    require(args.plan == AP and args.mode and args.output, "Exact held original6 entry")
    run(args.mode, args.output)


if __name__ == "__main__":
    main()
