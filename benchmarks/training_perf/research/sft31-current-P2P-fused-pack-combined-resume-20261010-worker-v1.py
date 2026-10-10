"""Default-off Adam1 composition of frozen two-buffer P2P and fused packing."""
import argparse
import importlib.util
import inspect
from pathlib import Path
from types import FunctionType

HERE = Path(__file__).resolve().parent
PREFIX = "sft31-current-P2P-fused-pack-combined-resume-20261010-"
GF = "sft31-current-attention-fused-pack-training-resume-20261010-"
P2 = "sft31-current-P2P-two-buffer-prefetch-resume-20261010-"
ENTRY = Path(__file__).resolve()
PREP, AP = (HERE / (PREFIX + name) for name in ("prepare-v1.json", "admitted-v1.json"))
CAP = 3346366464


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


prior = load(HERE / (GF + "worker-v1.py"), "private_earned_fused_pack_combination")
base = prior.base
ROOT, original, PRIOR = prior.ROOT, prior.original, prior.PRIOR
require, read, sha, write, routed = prior.require, prior.read, prior.sha, prior.write, prior.routed
INSTALLER, CANDIDATE = prior.INSTALLER, prior.CANDIDATE
BINDING, OWNER = (HERE / (P2 + name) for name in ("binding-v1.py", "candidate-v1.py"))
# Both assignments target imported private module objects, never frozen files.
base.worker.worker.BINDING = BINDING
require(base.raw.STRICT_HELPER == INSTALLER, "Earned exact fused installer remains selected")
for _name in ("training_source", "raw_outer_source", "route_main_source", "raw_route_init",
              "raw_route_context", "raw_frozen_weight_flag", "raw_enable_host_input_cache",
              "raw_init_memory_finish", "raw_training_ready", "strict_training_step",
              "layer_shard_phase", "layer_shard_storage_guard"):
    globals()[_name] = getattr(prior, _name)


def combined_prerequisites(plan):
    refs = plan["combined_prerequisites"]
    runtime = base.pinned(refs["GF_runtime"], "Closed GF Adam1 runtime")
    finite = base.pinned(refs["GF_finite"], "Closed GF Adam1 finite state")
    p2 = base.pinned(refs["P2_runtime"], "Closed P2 source/runtime/order")
    held = base.pinned(refs["P2_finite_export_failure"], "Retained P2 finite export failure")
    proof = base.pinned(refs["CPU_composition_proof"], "New namespace/composition proof")
    require(runtime["GF_source_and_runtime_closure_passed"] and runtime["packing_fusion_fill_all6_passed"]
            and finite["tensor_integrity_passed"] and finite["actual_productive_updates"] == 1
            and finite["single_full_payload_pass"] and finite["logical_payload_bytes"] == 351104240,
            "Actual GF learner/optimizer evidence, no quality inheritance")
    require(p2["runtime_metadata_closure_passed"] and p2["source_archive_closure"]["passed"]
            and held["finite_execution_return_observed"]
            and held["successful_exported_tensor_evidence_closure"] is False
            and held["terminal_closure_held"] is True and proof["passed"],
            "P2 runtime earned; detailed finite export remains explicitly held")


def admission_source():
    source = inspect.getsource(prior.admission)
    seams = (
        ('"hold_reason", "fused_attention"}', '"hold_reason", "fused_attention", "two_buffer_prefetch"}'),
        ('    review = plan["root_source_admission"]',
         '    require(plan["two_buffer_prefetch"] == {**prep["two_buffer_prefetch"], "root_admitted": True, "source_review_passed": True}, "Only reviewed forward-prefetch switch")\n    review = plan["root_source_admission"]'),
        ('INSTALLER, CANDIDATE)', 'INSTALLER, CANDIDATE, BINDING, OWNER)'),
        ('"fused_attention", "fused_attention_prerequisites"}',
         '"fused_attention", "fused_attention_prerequisites", "raw_resident", "two_buffer_prefetch", "prefetch_prerequisites", "combined_prerequisites"}'),
        ('    prerequisites = plan["fused_attention_prerequisites"]',
         '    require(plan["raw_resident"] == {**earned["raw_resident"], "cap_bytes_per_rank": CAP} and plan["two_buffer_prefetch"]["raw_cap_bytes_per_rank"] == CAP and plan["two_buffer_prefetch"]["phase"] == "forward_only" and not plan["two_buffer_prefetch"]["backward_prefetch"], "Only bounded forward raw prefetch added")\n    prerequisites = plan["fused_attention_prerequisites"]'),
        ('    return plan', '    combined_prerequisites(plan)\n    return plan'))
    result = routed(source, seams)
    inverse = result
    for before, after in reversed(seams):
        require(inverse.count(after) == 1, "Unique combined admission inverse")
        inverse = inverse.replace(after, before, 1)
    require(inverse == source, "Exact GF admission inverse; only reviewed composition seams")
    return result


_namespace = {**vars(prior), **globals()}
exec(compile(admission_source(), __file__ + ":combined_admission", "exec"), _namespace)
admission = _namespace["admission"]
queued_leases = FunctionType(prior.queued_leases.__code__, _namespace, "queued_leases")
_namespace["queued_leases"] = queued_leases
run = FunctionType(prior.run.__code__, _namespace, "run")


def main():
    parser = argparse.ArgumentParser(); parser.add_argument("--run", action="store_true")
    parser.add_argument("--plan", type=Path); parser.add_argument("--mode", choices=("candidate",))
    parser.add_argument("--output", type=Path); args = parser.parse_args()
    if not args.run:
        print('{"default_off":true,"framework_imports":0,"GPU_calls":0}'); return
    require(args.plan == AP and args.mode and args.output, "Exact combined Adam1 worker")
    run(args.mode, args.output)


if __name__ == "__main__": main()
