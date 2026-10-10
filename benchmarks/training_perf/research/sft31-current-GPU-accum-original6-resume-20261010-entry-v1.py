"""Default-off observer-free GPU-accum replica32 original-six trajectory."""
import argparse
import ast
from contextlib import contextmanager
import importlib.util
import inspect
from pathlib import Path

HERE = Path(__file__).resolve().parent
PREFIX = "sft31-current-GPU-accum-original6-resume-20261010-"
ENTRY = Path(__file__).resolve()
PREP, AP = HERE / (PREFIX + "preparation-v1.json"), HERE / (PREFIX + "admitted-plan-v1.json")
BASE = HERE / "sft31-current-raw-resident-training-resume-20261009-entry-v3.py"
BINDING = HERE / "sft31-current-grouped-training-binding-resume-20261009-helper-v1.py"
STRICT_HELPER = HERE / (PREFIX + "installer-v1.py")
STRICT_SCOPES = []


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
    current = routed(current, ((original.AFTER, original.AFTER + "\n        _raw_training_ready(policy)"),))
    before = "        if quality_fixture and repetition == 1:\n"
    marker = '        if repetition == 1:\n            _strict_training_step(repetition, batch_index, schedule.hashes[batch_index], initial_adapter_sha256, data["global_target_tokens"])\n'
    return routed(current, ((before, marker + before),))


def route_main_source(source):
    current = base.route_main_source(source)
    before = "    namespace.update(_raw_frozen_weight_flag=_raw_frozen_weight_flag,_raw_enable_host_input_cache=_raw_enable_host_input_cache,_raw_init_memory_finish=_raw_init_memory_finish)"
    return routed(current, ((before, before + "\n    namespace['_raw_training_ready']=_raw_training_ready\n    namespace['_strict_training_step']=_strict_training_step"),
        ("Declared600s held raw-resident rank", "Declared240s held GPU-accum original6 rank"),
        ("signal.alarm(600)", "signal.alarm(240)")))


def raw_outer_source(source):
    current = base.raw_outer_source(source)
    before = "    globals_.update(_raw_route_context=_raw_route_context,_raw_frozen_weight_flag=_raw_frozen_weight_flag,_raw_enable_host_input_cache=_raw_enable_host_input_cache,_raw_init_memory_finish=_raw_init_memory_finish)"
    return routed(current, ((before, before + "\n    globals_['_raw_training_ready']=_raw_training_ready\n    globals_['_strict_training_step']=_strict_training_step"),))


def pinned_record(ref, label):
    require(sha(ref["path"]) == ref["sha256"], label + " pin")
    return read(ref["path"])


def gpu_accum_architecture_gates(plan):
    architecture = plan["GPU_accum_original6"]["architecture_prerequisites"]
    require(set(architecture) == {"SM89", "SM120"}, "Both executed GPU-accum architecture gates")
    candidate = plan["GPU_accum_original6"]["candidate"]
    require(candidate["sha256"] == "f0e5311a225675c592e5d456afb7d960566bbffcd98968fb18270541b671d0b9"
            and sha(candidate["path"]) == candidate["sha256"], "Exact executed GPU accumulator body")
    for kind, card in (("SM89", 3), ("SM120", 0)):
        closed = pinned_record(architecture[kind], "Actual GPU-accum " + kind)
        require(closed["schema"] == "root_R32_GPU_accumulation_actual_closure_v1"
                and closed["status"] == "CLOSED_" + kind + "_CPU_GPU_ALL16_OUTPUTS_EXACT_PAIR_REPEAT_OPERATION_DIAGNOSTIC_ALL_QUALIFICATION_HELD"
                and closed["runtime_source_archive_queue_lease_cleanup_closure_passed"] is True
                and closed["actual_CPU_GPU_pair_and_repeat_diagnostics_passed"] is True
                and closed["full_operations"] == 8 and closed["learner_updates"] == 0
                and closed["final_allocator_bytes"] == 0
                and all(value is False for value in closed["qualification"].values())
                and any(row["path"] == candidate["path"] and row["sha256"] == candidate["sha256"]
                        for row in closed["source_registry"]), "Actual executed source/pair/repeat/lifecycle gate")
        receipt = pinned_record(closed["actual_receipt"], "Actual closed " + kind + " receipt")
        manifest = pinned_record(closed["MF"], "Actual executed " + kind + " manifest")
        require(receipt["exit_code"] == 0 and manifest["gpus"] == [card], "Actual C0 physical architecture allocation")
    return True

def admission(path):
    require(Path(path).resolve() == AP, "Exact held GPU-accum original6 plan")
    prep, plan = read(PREP), read(path)
    require(set(plan) == set(prep) | {"root_source_admission"}
            and prep["default_off"] is True and prep["dispatch_allowed"] is False
            and plan["default_off"] is False and plan["dispatch_allowed"] is True, "Explicit primary admission")
    require(all(plan[k] == v for k, v in prep.items() if k not in
                ("default_off", "dispatch_allowed", "source_sha256", "hold_reason")),
            "Protected current-best control and original6 workload/resources")
    root = plan["root_source_admission"]
    pinned_record(root, "Independent route/admission review")
    refs = [root["one_gate_prerequisite"], root["init_memory_prerequisite"], root["GPU_accum_update1_prerequisite"], root["GPU_accum_update1_tensor_integrity"]]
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
    gpu_accum_architecture_gates(plan)
    update1 = pinned_record(root["GPU_accum_update1_prerequisite"], "Actual GPU-accum full update1 runtime")
    require(update1["schema"] == "GPU_accum_update1_metadata_runtime_closure_v1"
            and update1["status"] == "CLOSED_GPU_ACCUM_UPDATE1_METADATA_RUNTIME_PASS_TENSOR_INTEGRITY_PENDING"
            and update1["runtime_metadata_closure_passed"] is True and len(update1["per_rank"]) == 6
            and all(row["rank"] == rank and row["initial220_exact"] is True
                    and row["reduced_gradient_hash_equal_diagnostic"] is True
                    and row["global_norm_equal_diagnostic"] is True and row["optimizer_step_from_trajectory"] == 1
                    and row["total_exported_tensor_descriptors"] == 880 and row["state_descriptor_geometry_equal"] is True
                    and 0 < row["peak_allocated_bytes"] <= row["peak_reserved_bytes"] <=
                        (plan["budget"]["GPU_memory_MiB"][str(rank)]-1024)*2**20
                    for rank, row in enumerate(update1["per_rank"]))
            and all(value is False for value in update1["qualification"].values()),
            "Actual allsix GPU accumulator source/lease/workload/gradient/lifetime/memory screen; no finite or quality inheritance")
    integrity = pinned_record(root["GPU_accum_update1_tensor_integrity"], "Actual fresh GPU-accum update1 tensor integrity")
    require(integrity["schema"] == "GPU_accum_update1_single_pass_tensor_integrity_v1"
            and integrity["status"] == "CLOSED_GPU_ACCUM_UPDATE1_FINITE_ADAM1_AND_TERMINAL_SHARDS_PASS_ALL_QUALIFICATION_HELD"
            and integrity["metadata_closure"] == root["GPU_accum_update1_prerequisite"]
            and integrity["tensor_integrity_passed"] is True and integrity["all1320_Adam_step_scalars_exactly1"] is True
            and integrity["all_Adam_second_moments_nonnegative"] is True
            and integrity["terminal_matches_ordered_six_local_parameter_shards"] is True
            and integrity["single_full_payload_pass"] is True and integrity["logical_payload_bytes"] == 351104240
            and len(integrity["fresh_rank_states"]) == 6
            and all(value is False for value in integrity["qualification"].values()),
            "Actual independently fresh finite/fullterminal/Adam1/geometry/shard correspondence; no oldstate or quality inheritance")
    require(plan["phase"] == "training" and plan["endpoint_updates"] == {"candidate": 6}
            and set(plan["worker_arguments_by_arm"]) == {"candidate"}
            and plan["grouped_forward_reuse"]["both_arms"] is True,
            "Original matching six updates with current qualified grouped output reuse in both arms")
    require(root["replica32_cost_screen_passed"] is True,
            "Held replica original6 requires the actual favorable replica32 cost screen; no speed qualification")
    require(root["source_review_passed"] is True and root["reviewed_source_sha256"][str(ENTRY)] == sha(ENTRY)
            and root["reviewed_source_sha256"][str(STRICT_HELPER)] == sha(STRICT_HELPER),
            "Independent exact GPU-accum original6 source approval")
    strict = plan["strict_attention_backward"]
    native = pinned_record(strict["native_update1"], "Actual strict native update1 closure")
    raw = pinned_record(strict["raw_update1"], "Actual strict raw update1 closure")
    paired = pinned_record(strict["paired_values"], "Actual strict same-observer represented values")
    require(native["status"] == "CLOSED_STRICT_CONTROL_Q59_Q58_FIXTURE_RUNTIME_ELIGIBLE"
            and raw["status"] == "CLOSED_STRICT_CANDIDATE_Q59_Q58_FIXTURE_RUNTIME_ELIGIBLE"
            and native["actual_CUDA_fixture_eligible"] and raw["actual_CUDA_fixture_eligible"]
            and all(native["gates"].values()) and all(raw["gates"].values()),
            "Both actual strict original update1 runtime prerequisites")
    require(paired["status"] == "CLOSED_PAIRED_BOUNDARY_VALUE_DIAGNOSTICS_COMPLETE_ALL_QUALIFICATION_HELD"
            and paired["logical_payload_bytes"] == 996815776 and len(paired["metrics"]) == 28
            and all(v["finite"] and v["unequal_BF16_coordinates"] == 0 for v in paired["metrics"].values()),
            "Actual independent strict28-boundary one-pass prerequisite; no quality inheritance")
    require(len(native["per_rank"]) == len(raw["per_rank"]) == 6 and all(
        a["rank"] == b["rank"] == rank and a["commoninitial220_sha256"] == b["commoninitial220_sha256"]
        and a["productive_gradient_sha256"] == b["productive_gradient_sha256"]
        and a["productive_gradient_norm"] == b["productive_gradient_norm"]
        for rank, (a, b) in enumerate(zip(native["per_rank"], raw["per_rank"]))),
        "Actual six-rank strict update1/commoninitial/reduced-gradient/clip norm joins")
    replica = plan["GPU_accum_original6"]["prerequisites"]
    closed = pinned_record(replica["actual_update1_closure"], "Actual replica32 full update1 closure")
    paired32 = pinned_record(replica["independent_paired_values"], "Actual replica32 independent28 values")
    cpu_receipt = pinned_record(replica["independent_paired_receipt"], "Actual replica32 CPU reader receipt")
    require(closed["status"] == "CLOSED_REPLICA32_RAW_Q59_Q58_UPDATE1_RUNTIME_ELIGIBLE_VALUES_PENDING"
            and closed["closure_passed"] is True and closed["actual_CUDA_fixture_eligible"] is True
            and all(closed["gates"].values()) and len(closed["per_rank"]) == 6,
            "Actual allsix replica source, lease, commoninitial, update1, scope, registry, counts and cap closure")
    require(paired32["status"] == "CLOSED_REPLICA_UPDATE1_BOUNDARY_DIAGNOSTICS_ALL_QUALIFICATION_HELD"
            and len(paired32["metrics"]) == 28 and all(v["finite"] and v["unequal_BF16_coordinates"] == 0
            for v in paired32["metrics"].values()) and cpu_receipt["exit_code"] == 0
            and cpu_receipt["output"] == replica["independent_paired_values"]
            and all(value is False for value in paired32["qualification"].values()),
            "Earned independent actual28-value correspondence only; all qualifications remain held")
    require(len(paired32["state_diagnostics"]) == 6 and all(
        a["rank"] == b["rank"] == rank and a["commoninitial220_sha256"] == b["commoninitial220_sha256"]
        and a["productive_gradient_sha256"] == b["productive_gradient_sha256"]
        and a["productive_gradient_norm"] == b["productive_gradient_norm"]
        and a["strict_counts"] == {"warmup": 120, "productive": 120} and a["backward_calls"] == 120
        and a["Adamstep1_scalars"] == 220 and a["strict_scope_registry_nativeclass_restored"]
        for rank, (a, b) in enumerate(zip(closed["per_rank"], raw["per_rank"]))),
        "Actual same initial220/gradient/globalnorm and replica32 update1 lifecycle prerequisite")
    require(plan["GPU_accum_original6"]["expected_per_rank"] == {
        "strict_region_counts": {"warmup": 120, "productive": 720},
        "regions_restored_before_accumulation": 840, "complete_backward_calls": 420,
        "False5_complete_backward_returns": 420} and plan["budget"]["queue_seconds"] == 300,
        "Exact original sixupdate private GPU scope counts and deadline")
    return plan


@contextmanager
def _original_raw_route_context(native, output, rank, mode, plan):
    require(not ACTIVE, "One actual nested original training namespace")
    helper = base.load_helper()
    binding = load(BINDING, "qualified_grouped_binding_for_raw_comparison")
    completed, grouped, primary = False, None, None
    try:
        with helper.route_context(native, output, rank, mode, plan, write) as scope:
            # Restore the sibling and MLP hooks before closing the raw owner/prepared hook.
            with binding.training_binding(native, True) as (grouped, install):
                ACTIVE.update(helper=helper, scope=scope, mode=mode, plan=plan,
                              output=output, rank=rank, group_install=install, training_ready=False)
                yield
                require(ACTIVE["training_ready"], "Original initializer callback was executed")
        completed = True
    except BaseException as error:
        primary = error
        raise
    finally:
        ACTIVE.clear()
        try:
            write(output / f"GPU-accum-original6-grouped-binding-rank{rank}.json", {
                "mode": mode, "rank": rank, "phase": "training", "completed": completed,
                "binding_sha256": sha(BINDING), "grouped_forward_reuse_both_arms": True, "stats": grouped,
                "original_percall_BF16_input_VJP": True, "no_automatic_quality_or_performance_promotion": True})
        except BaseException as secondary:
            if primary is None:
                raise
            try:
                note = "Grouped receipt cleanup secondary: " + repr(secondary)[:4096]
                primary.add_note(note)
            except BaseException:
                note = "Grouped receipt cleanup secondary: " + type(secondary).__name__
            try:
                import sys
                sys.stderr.write(note + "\n")
            except BaseException:
                pass


@contextmanager
def raw_route_context(native, output, rank, mode, plan):
    completed, primary = False, None
    try:
        with _original_raw_route_context(native, output, rank, mode, plan):
            yield
        completed = True
    except BaseException as error:
        primary = error
        raise
    finally:
        records, errors = [], []
        for scope in reversed(STRICT_SCOPES):
            try:
                record = scope.finish(completed)
                require(not completed or record["complete_backward_calls"] == record["False5_complete_backward_returns"] == 420,
                        "60 original attention layers times warmup plus six productive backwards")
                records.append(record)
            except BaseException as secondary:
                errors.append({"type": type(secondary).__name__, "message": str(secondary)})
        STRICT_SCOPES.clear()
        result = {"rank": rank, "mode": mode, "completed_original6_export": completed,
                  "strict_scopes": records, "cleanup_errors": errors,
                  "all_owned_class_and_flags_restored": not errors and len(records) == 1,
                  "primary_failure_retained": primary is not None,
                  "training_updates_expected": 6, "observer_instrumentation": False,
                  "scope": "Observer-free GPU-accum replica32 original6 diagnostic; original final CPU casts, absolute accuracy, pilot and speed qualification held"}
        try:
            write(output / f"GPU-accum-original6-backward-rank{rank}.json", result)
        except BaseException as secondary:
            errors.append({"type": type(secondary).__name__, "message": str(secondary)})
        if errors and primary is None:
            raise RuntimeError("Strict original6 cleanup/count contract failed: " + repr(errors))


def raw_training_ready(policy):
    require(ACTIVE and ACTIVE["plan"]["phase"] == "training" and not ACTIVE["training_ready"],
            "One shared after-original-init before-warmup training callback")
    ACTIVE["group_install"](policy)
    if ACTIVE["mode"] == "candidate":
        ACTIVE["scope"].preload_all_raw()
    ACTIVE["training_ready"] = True
    require(not STRICT_SCOPES, "One strict helper installation after original init/preload")
    strict = load(STRICT_HELPER, "qualified_strict_attention_backward_helper")
    STRICT_SCOPES.append(strict.install(policy, ACTIVE["rank"], ACTIVE["mode"], root_admitted=True))
    write(ACTIVE["output"] / f"GPU-accum-original6-ready-rank{ACTIVE['rank']}.json", {
        "phase": "training", "mode": ACTIVE["mode"], "rank": ACTIVE["rank"],
        "grouped_MLP_bindings": 60, "raw_owner_bytes": ACTIVE["scope"].owner.raw_bytes if ACTIVE["scope"] else 0,
        "warmup_and_measured_training_not_yet_executed": True,
        "useful_FLOP_denominator_scope": "Original represented model; registration changes are storage ownership only"})


def strict_training_step(repetition, batch_index, batch_sha, initial_sha, targets):
    require(ACTIVE and len(STRICT_SCOPES) == 1 and repetition == 1 and batch_index == 0 and targets == 417,
            "Original first productive marker after existing adapter reset/digest guard")
    STRICT_SCOPES[0].set_step(repetition, batch_index, batch_sha, initial_sha, targets)


def queued_leases(output, plan, plan_path, mode):
    scope = {**vars(original), **globals()}
    exec(compile(inspect.getsource(original.queued_leases), str(ENTRY) + ":original_lease_route", "exec"), scope)
    return scope["queued_leases"](output, plan, plan_path, mode)


def run(mode, output):
    require(mode == "candidate", "No native rerun in the candidate-only original6 packet")
    scope = {**vars(original), **globals(), "initializer_only_source": lambda source: training_source(source, mode),
             "_raw_route_init": raw_route_init, "_raw_route_context": raw_route_context,
             "_raw_frozen_weight_flag": raw_frozen_weight_flag, "_raw_enable_host_input_cache": raw_enable_host_input_cache,
             "_raw_init_memory_finish": raw_init_memory_finish, "_raw_training_ready": raw_training_ready,
             "_strict_training_step": strict_training_step}
    exec(compile(raw_outer_source(inspect.getsource(original.run)), str(ENTRY) + ":actual_original6_raw_factory_route", "exec"), scope)
    scope["run"](mode, output)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", action="store_true"); parser.add_argument("--plan", type=Path)
    parser.add_argument("--mode", choices=("candidate",)); parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not args.run:
        print('{"default_off":true,"framework_imports":0,"GPU_calls":0}')
        return
    require(args.plan == AP and args.mode and args.output, "Exact held original6 entry")
    run(args.mode, args.output)


if __name__ == "__main__":
    main()
