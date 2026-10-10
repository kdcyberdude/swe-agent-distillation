"""Default-off current GPU-accum scalar lifetime diagnostic; original Adam1 only."""
import argparse
from contextlib import contextmanager
import importlib.util
import inspect
from pathlib import Path

HERE = Path(__file__).resolve().parent
PREFIX = "sft31-current-P2P-layer-sharded-owner-resume-20261010-"
ENTRY = Path(__file__).resolve()
PREP, AP = HERE / (PREFIX + "inventory-preparation-v1.json"), HERE / (PREFIX + "inventory-admitted-plan-v1.json")
INHERITED = HERE / "sft31-current-GPU-accum-full-update1-resume-20261010-entry-v1.py"
OBSERVER = HERE / (PREFIX + "inventory-helper-v1.py")
INVENTORY = None


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


base = load(INHERITED, "earned_GPU_accum_update1_source_for_scalar_inventory")
original, ROOT = base.original, base.ROOT
require, read, sha, write, routed = base.require, base.read, base.sha, base.write, base.routed
ACTIVE = base.ACTIVE
raw_route_init = base.raw_route_init
raw_frozen_weight_flag = base.raw_frozen_weight_flag
raw_enable_host_input_cache = base.raw_enable_host_input_cache
raw_init_memory_finish = base.raw_init_memory_finish
strict_training_step = base.strict_training_step


def training_source(source, mode):
    current = base.training_source(source, mode)
    return routed(current, (("    torch.set_num_threads(2)", "    torch.set_num_threads(4)"),
        ('                arithmetic.phase = "forward"',
         '                _layer_protocol_phase("forward", repetition, batch_index)\n                arithmetic.phase = "forward"'),
        ('                arithmetic.phase = "backward"',
         '                _layer_protocol_phase("backward", repetition, batch_index)\n                arithmetic.phase = "backward"')))


def route_main_source(source):
    current = base.route_main_source(source)
    marker = "    namespace['_strict_training_step']=_strict_training_step"
    return routed(current, ((marker, marker + "\n    namespace['_layer_protocol_phase']=_layer_protocol_phase"),
        ("len(os.sched_getaffinity(0))==12", "len(os.sched_getaffinity(0))==24"),
        ("os.environ.get('OMP_NUM_THREADS')=='2'", "os.environ.get('OMP_NUM_THREADS')=='4'"),
        ("Exclusive all6/update1 CPU12 math2", "Exclusive all6/inventory CPU24 math4")))


def raw_outer_source(source):
    current = base.raw_outer_source(source)
    marker = "    globals_['_strict_training_step']=_strict_training_step"
    return routed(current, ((marker, marker + "\n    globals_['_layer_protocol_phase']=_layer_protocol_phase"),))


def admission(path):
    require(Path(path).resolve() == AP, "Exact NEW scalar inventory plan; inherited plan cannot authorize this job")
    prep, plan = read(PREP), read(path)
    require(set(plan) == set(prep) | {"root_source_admission"}
            and prep["default_off"] is True and prep["dispatch_allowed"] is False
            and plan["default_off"] is False and plan["dispatch_allowed"] is True,
            "Explicit independent root review/admission of scalar observation")
    require(all(plan[k] == v for k, v in prep.items() if k not in
                ("default_off", "dispatch_allowed", "source_sha256", "hold_reason")),
            "Protected warmup/reset/Adam1/current CPU24math4/exclusive resources")
    review = plan["root_source_admission"]
    require(review["source_review_passed"] is True and review["all_qualification_held"] is True
            and sha(review["path"]) == review["sha256"], "Actual pinned independent inventory review")
    require(plan["source_sha256"] == {**prep["source_sha256"], str(PREP): sha(PREP),
                                      review["path"]: review["sha256"]}, "Exact NEW source and metadata closure")
    for name, digest in plan["source_sha256"].items():
        require(sha(name) == digest, "Pinned inventory dependency changed: " + name)
    # Validates earned original operation/init/update1 prerequisites, not this job's admission.
    earned = base.admission(base.AP)
    altered = {"default_off", "dispatch_allowed", "source_sha256", "hold_reason", "root_source_admission",
               "budget", "inventory", "scope", "schema", "job_label", "prepared_utc", "decision",
               "held_commands", "future_queue_schema", "resource_proposal", "status", "source_check",
               "source_preparation_verification", "source_registry_scope", "GPU_ready", "root_binding"}
    require(all(plan[k] == v for k, v in earned.items() if k not in altered),
            "Actual earned first-batch workload/initialization/arithmetic/reference reuse")
    require(plan["budget"] == {**earned["budget"], "CPU_threads": 24, "worker_threads": 4},
            "Only current-G CPU allocation is changed from earned update1 resource contract")
    require(plan["inventory"]["observer_source_sha256"] == sha(OBSERVER)
            and plan["inventory"]["new_GPU_sync_calls"] == 0
            and plan["inventory"]["max_scalar_bytes_per_rank"] == 8 * 2**20,
            "Bounded scalar observer only; owner candidate is NOT installed")
    return plan


def raw_training_ready(policy):
    global INVENTORY
    base.raw_training_ready(policy)
    require(INVENTORY is None and ACTIVE["training_ready"], "One observer after actual raw setup/strict installation")
    helper = load(OBSERVER, "private_scalar_layer_protocol_inventory")
    scope = ACTIVE["scope"]
    INVENTORY = helper.Inventory(policy, scope.owner, scope.binding.entries, ACTIVE["rank"])


def layer_protocol_phase(phase, repetition, batch):
    require(INVENTORY is not None, "Actual installed observer before original phase boundary")
    INVENTORY.set_phase(phase, repetition, batch)


@contextmanager
def raw_route_context(native, output, rank, mode, plan):
    global INVENTORY
    with base.raw_route_context(native, output, rank, mode, plan):
        completed, primary, path = False, None, None
        try:
            yield
            completed = True
        except BaseException as error:
            primary = error
            raise
        finally:
            try:
                if INVENTORY is not None:
                    observer, INVENTORY = INVENTORY, None
                    record = observer.close(completed)
                    path = output / f"layer-protocol-inventory-rank{rank}.json"
                    write(path, record)
                    require(path.stat().st_size <= 8 * 2**20, "Bounded8MiB scalar inventory per rank")
                    require(record["owned_methods_and_private_class_restored"]
                            and not record["live_frames_at_cleanup"] and not record["event_cap_reached"],
                            "Scalar observer cleanup/ownership/event cap")
                require(not completed or path is not None, "Complete diagnostic must retain actual scalar observer")
            except BaseException as cleanup_error:
                if primary is None:
                    raise
                primary.add_note("Scalar inventory cleanup failure: " + repr(cleanup_error)[:4096])


def queued_leases(output, plan, plan_path, mode):
    scope = {**vars(original), **globals()}
    exec(compile(inspect.getsource(original.queued_leases), str(ENTRY) + ":actual_inventory_lease_route", "exec"), scope)
    return scope["queued_leases"](output, plan, plan_path, mode)


def run(mode, output):
    require(mode == "candidate", "Unchanged replicated owner only; no sharded owner or native rerun")
    scope = {**vars(original), **globals(), "initializer_only_source": lambda source: training_source(source, mode),
             "_raw_route_init": raw_route_init, "_raw_route_context": raw_route_context,
             "_raw_frozen_weight_flag": raw_frozen_weight_flag, "_raw_enable_host_input_cache": raw_enable_host_input_cache,
             "_raw_init_memory_finish": raw_init_memory_finish, "_raw_training_ready": raw_training_ready,
             "_strict_training_step": strict_training_step, "_layer_protocol_phase": layer_protocol_phase}
    exec(compile(raw_outer_source(inspect.getsource(original.run)), str(ENTRY) + ":scalar_inventory_outer_route", "exec"), scope)
    scope["run"](mode, output)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", action="store_true"); parser.add_argument("--plan", type=Path)
    parser.add_argument("--mode", choices=("candidate",)); parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not args.run:
        print('{"default_off":true,"framework_imports":0,"GPU_calls":0}')
        return
    require(args.plan == AP and args.mode and args.output, "Exact NEW scalar inventory entry")
    run(args.mode, args.output)


if __name__ == "__main__":
    main()
