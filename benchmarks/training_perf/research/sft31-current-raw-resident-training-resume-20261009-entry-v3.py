"""Default-off six-rank raw-resident route. No automatic dispatch."""
import argparse
import ast
from contextlib import contextmanager
import importlib.util
import inspect
from pathlib import Path

import sft31_row_only_cached6_isolated_perf_rank_resume_20261009_v1 as original

HERE, ROOT, require, read, sha, write = original.HERE, original.ROOT, original.require, original.read, original.sha, original.write
PREFIX = "sft31-current-raw-resident-training-resume-20261009-"
PREP, AP = HERE / (PREFIX + "preparation-v3.json"), HERE / (PREFIX + "admitted-plan-v3.json")
ENTRY = Path(__file__).resolve()
HELPER = HERE / (PREFIX + "helper-v1.py")
ACTIVE = {}


def load_helper():
    spec = importlib.util.spec_from_file_location("private_raw_training_route", HELPER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def routed(source, seams):
    changed = source
    for before, after in seams:
        require(changed.count(before) == 1 and after not in changed, "Unique original raw route seam")
        changed = changed.replace(before, after, 1)
    inverse = changed
    for before, after in reversed(seams):
        inverse = inverse.replace(after, before, 1)
    require(inverse == source, "Entire original source byte inverse")
    ast.parse(changed)
    return changed


def training_source(source, mode, phase="training"):
    changed = original.initializer_only_source(source)
    require(mode in ("control", "candidate") and phase in ("training", "init_only"), "Explicit held route phase")
    if mode == "candidate":
        changed = routed(changed, (
        ("            native_cache.enable_native_marlin_cpu_input_layout_cache()", "            _raw_enable_host_input_cache(native_cache)"),
        ("int(module.weight.requires_grad)", "int(_raw_frozen_weight_flag(module))"),
        ))
    if phase == "init_only":
        before = original.AFTER
        changed = routed(changed, ((before, before + "\n        _raw_init_memory_finish(policy)\n        return"),))
    return changed


def route_main_source(source):
    changed = original.route_main_source(source)
    namespace = "    namespace['_row_only_init_policy']=_row_only_init_policy"
    return routed(changed, (
        (namespace, namespace + "\n    namespace.update(_raw_frozen_weight_flag=_raw_frozen_weight_flag,_raw_enable_host_input_cache=_raw_enable_host_input_cache,_raw_init_memory_finish=_raw_init_memory_finish)"),
        ("        # Control executes the exact original source with no numerical/cache fork.\n        executed=source if args.mode=='control' else instrument_source(source)\n        exec(compile(executed,namespace['__file__'],'exec'),namespace)\n",
         "        # Control preserves the qualified CPU layout route; candidate owns raw weights.\n        with _raw_route_context(native,args.output,rank,args.mode,plan):\n            executed=instrument_source(source)\n            exec(compile(executed,namespace['__file__'],'exec'),namespace)\n"),
        ("TimeoutError('Declared1200s endpoint child')", "TimeoutError('Declared600s held raw-resident rank')"),
        ("    signal.alarm(1200)\n", "    signal.alarm(600)\n"),
    ))


def raw_outer_source(source):
    return routed(source, (
        ("        require(mode=='candidate','Row-only constructor is candidate-only')",
         "        if mode=='candidate':\n            return _raw_route_init(factory,policy,base)\n        require(mode=='control','Unchanged qualified control row-only initializer')"),
        ("    source=route_main_source(inspect.getsource(prior.main));tree=ast.parse(source)",
         "    globals_.update(_raw_route_context=_raw_route_context,_raw_frozen_weight_flag=_raw_frozen_weight_flag,_raw_enable_host_input_cache=_raw_enable_host_input_cache,_raw_init_memory_finish=_raw_init_memory_finish)\n    source=route_main_source(inspect.getsource(prior.main));tree=ast.parse(source)"),
    ))


def admission(path):
    require(Path(path).resolve() == AP, "Exact held raw-resident plan")
    prep, plan = read(PREP), read(path)
    require(set(plan) == set(prep) | {"root_source_admission"}
            and prep["default_off"] is True and prep["dispatch_allowed"] is False
            and plan["default_off"] is False and plan["dispatch_allowed"] is True, "Explicit root admission")
    require(all(plan[k] == v for k, v in prep.items() if k not in ("default_off", "dispatch_allowed", "source_sha256", "hold_reason")),
            "Protected original workload/quality/schedule/resources")
    root = plan["root_source_admission"]
    require(sha(root["path"]) == root["sha256"], "Actual independent root source review pin")
    require(plan["source_sha256"] == {**prep["source_sha256"], str(PREP): sha(PREP), root["path"]: root["sha256"]}, "Exact root-admitted source closure")
    for path, digest in plan["source_sha256"].items():
        require(sha(path) == digest, "Frozen raw-resident source changed: " + path)
    proof = root["one_gate_prerequisite"]
    require(sha(proof["path"]) == proof["sha256"], "Actual one-gate prerequisite pin")
    record = read(proof["path"])
    require(record["status"] == "ONE_GATE_RAW_OWNER_AUTOGRAD_REGRESSION_AND_META_INVERSE_PASS_ABSOLUTE_ACCURACY_HELD"
            and record["actual410_deregistered_220_LoRA_preserved_meta_only"] is True
            and record["represented_weight_complete_byte_exact"] is True,
            "Actual one-gate raw-owner operation must pass first; historical accuracy holds remain")
    require(plan["phase"] == "init_only", "This frozen entry admits initialization/memory only; training needs a later frozen proof-backed revision")
    require(plan["endpoint_updates"] == {"control": 6, "candidate": 6}
            and plan["worker_arguments_by_arm"]["control"] == plan["worker_arguments_by_arm"]["candidate"],
            "Original matched six-update schedule")
    return plan


@contextmanager
def raw_route_context(native, output, rank, mode, plan):
    require(not ACTIVE, "One nested original training namespace")
    helper = load_helper()
    try:
        with helper.route_context(native, output, rank, mode, plan, write) as scope:
            ACTIVE.update(helper=helper, scope=scope, mode=mode, plan=plan, output=output, rank=rank)
            yield
    finally:
        ACTIVE.clear()


def raw_route_init(factory, policy, base):
    require(ACTIVE.get("mode") == "candidate" and ACTIVE["scope"] is not None, "Public candidate installer in active executed namespace")
    return ACTIVE["scope"].init_policy(factory, policy, base)


def raw_frozen_weight_flag(module):
    require(ACTIVE.get("mode") == "candidate", "Candidate FLOP guard scope")
    return ACTIVE["helper"].frozen_native_weight_flag(module)


def raw_enable_host_input_cache(native):
    require(ACTIVE.get("mode") == "candidate" and not native._CPU_INPUT_LAYOUT_CACHE_ENABLED
            and not native._CPU_INPUT_LAYOUT_CACHE and not native._CPU_CACHE,
            "Raw candidate must not enable or retain CPU input layouts")


def raw_init_memory_finish(policy):
    require(ACTIVE and ACTIVE["plan"]["phase"] == "init_only", "Admitted init-only early-exit gate")
    import torch
    import torch.distributed as dist
    plan, rank, mode = ACTIVE["plan"], ACTIVE["rank"], ACTIVE["mode"]
    if mode == "candidate":
        ACTIVE["scope"].preload_all_raw()
    torch.cuda.synchronize()
    props = torch.cuda.get_device_properties(rank)
    cap = (plan["budget"]["GPU_memory_MiB"][str(rank)] - 1024) * 2 ** 20
    record = {"phase": "init_only", "mode": mode, "rank": rank, "actual_training_updates": 0,
        "allocator_allocated_bytes": torch.cuda.memory_allocated(rank),
        "allocator_peak_bytes": torch.cuda.max_memory_allocated(rank), "allocator_cap_bytes": cap,
        "registered_parameter_objects_remaining": len(tuple(policy.named_parameters())),
        "parameter_count_scope": "Registration/storage ownership only; unchanged represented model",
        "logical_native_frozen_elements": sum(n * k for n, k in ACTIVE["scope"].owner.shapes.values()) if mode == "candidate" else None,
        "trainable_parameter_objects": sum(p.requires_grad for p in policy.parameters()),
        "native_registered_weights": sum(getattr(m, "weight", None) is not None for m in policy.modules()
                                         if hasattr(m, "_actor_native_marlin_spec")),
        "raw_owner_bytes": ACTIVE["scope"].owner.raw_bytes if mode == "candidate" else 0,
        "head_alias": policy.lm_head.weight is policy.text_model.embed_tokens.weight,
        "UUID": str(props.uuid), "activation_optimizer_training_peak_fit": "unknown",
        "no_training_numerical_quality_or_performance_qualification": True}
    require(record["trainable_parameter_objects"] == 220 and record["head_alias"]
            and record["native_registered_weights"] == (0 if mode == "candidate" else 410)
            and record["allocator_peak_bytes"] <= cap, "Original init/residency gate failed")
    records = [None] * 6
    dist.all_gather_object(records, record)
    require(all(r["allocator_peak_bytes"] <= r["allocator_cap_bytes"] for r in records), "Six-rank init owner envelope exceeded")
    write(ACTIVE["output"] / f"raw-resident-init-memory-rank{rank}.json", {"status": "INIT_AND_RAW_RESIDENCY_ONLY_PASS_TRAINING_PEAK_UNKNOWN", "rank": rank, "records": records})
    dist.barrier()
    dist.destroy_process_group()


def queued_leases(output, plan, plan_path, mode):
    scope = {**vars(original), **globals()}
    exec(compile(inspect.getsource(original.queued_leases), str(ENTRY) + ":original_lease_route", "exec"), scope)
    return scope["queued_leases"](output, plan, plan_path, mode)


def run(mode, output):
    scope = {**vars(original), **globals(), "initializer_only_source": lambda source: training_source(source, mode, "init_only"),
             "_raw_route_init": raw_route_init, "_raw_route_context": raw_route_context,
             "_raw_frozen_weight_flag": raw_frozen_weight_flag, "_raw_enable_host_input_cache": raw_enable_host_input_cache,
             "_raw_init_memory_finish": raw_init_memory_finish}
    exec(compile(raw_outer_source(inspect.getsource(original.run)), str(ENTRY) + ":actual_nested_raw_factory_route", "exec"), scope)
    scope["run"](mode, output)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", action="store_true"); p.add_argument("--plan", type=Path)
    p.add_argument("--mode", choices=("control", "candidate")); p.add_argument("--output", type=Path)
    args = p.parse_args()
    if not args.run:
        print('{"default_off":true,"framework_imports":0,"GPU_calls":0}')
        return
    require(args.plan == AP and args.mode and args.output, "Exact held raw-resident entry")
    run(args.mode, args.output)


if __name__ == "__main__":
    main()
