"""Default-off SM120 continuation; requires the new actual SM89 return screen."""
import argparse
import ast
import hashlib
import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
PREFIX = "sft31-current-GPU-resident-backward-resume-20261010-"
PREP, AP = HERE / (PREFIX + "preparation-sm120-v1.json"), HERE / (PREFIX + "admitted-plan-sm120-v1.json")
SM89_WORKER = HERE / (PREFIX + "worker-v1.py")
SM89_PREP = HERE / (PREFIX + "preparation-v1.json")
SM89_JOB = "sft31_current_GPU_resident_backward_return_resume_20261010_gpu3_v1"
spec = importlib.util.spec_from_file_location("private_resident_return_SM89", SM89_WORKER)
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)
namespace = base.admission.__globals__
namespace["PREP"], namespace["AP"] = PREP, AP
base.scaffold.PREP, base.scaffold.AP = PREP, AP

RUN_CARD_SEAMS = [
    ("inherited_leases((3,))", "inherited_leases((0,))"),
    ("Actual GPU3/CUBLASNone inherited lease", "Actual GPU0/CUBLASNone inherited lease"),
    ("[props.major, props.minor] == [8, 9]", "[props.major, props.minor] == [12, 0]"),
    ("Actual SM89 allocation", "Actual SM120 allocation"),
    ("rank=3,", "rank=0,"),
    ("ACTUAL_SM89_R32_GPU_RESIDENT_RETURN_SCREEN_COMPLETE_ALL_QUALIFICATION_HELD",
     "ACTUAL_SM120_R32_GPU_RESIDENT_RETURN_SCREEN_COMPLETE_ALL_QUALIFICATION_HELD"),
]
QUEUE_CARD_SEAMS = [("job['gpus'] == [3]", "job['gpus'] == [0]"),
                    ("job['max_gpu_memory_mib'] == {'3': 4096}", "job['max_gpu_memory_mib'] == {'0': 4096}")]


def change(source, seams):
    after = source
    for before, replacement in seams:
        base.scaffold.require(after.count(before) == 1, "Unique SM120 card seam")
        after = after.replace(before, replacement, 1)
    reverse = after
    for before, replacement in reversed(seams):
        base.scaffold.require(reverse.count(replacement) == 1, "Unique SM120 inverse seam")
        reverse = reverse.replace(replacement, before, 1)
    base.scaffold.require(reverse == source, "Complete SM120 card inverse")
    return after


def extract(source, name):
    node = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == name)
    return ast.get_source_segment(source, node) + "\n"


original_run = extract(base.SCAFFOLD.read_text(), "run")
base.scaffold.require(hashlib.sha256(original_run.encode()).hexdigest() == base.SOURCE_INVERSES["run"]["before_sha256"],
                      "Exact frozen complete operation runner")
SM89_run = change(original_run, base.RUN_SEAMS)
base.scaffold.require(hashlib.sha256(SM89_run.encode()).hexdigest() == base.SOURCE_INVERSES["run"]["after_sha256"],
                      "Exact current resident-return SM89 runner")
SM120_run = change(SM89_run, RUN_CARD_SEAMS)
exec(compile(SM120_run, "<private_resident_return_SM120_runner>", "exec"), vars(base.scaffold))
original_queue = extract(base._rendered, "queue_contract")
SM120_queue = change(original_queue, QUEUE_CARD_SEAMS)
exec(compile(SM120_queue, "<private_resident_return_SM120_queue>", "exec"), namespace)
CARD_INVERSES = {"run": {"before_sha256": hashlib.sha256(SM89_run.encode()).hexdigest(),
    "after_sha256": hashlib.sha256(SM120_run.encode()).hexdigest(), "whole_inverse": True},
    "queue": {"before_sha256": hashlib.sha256(original_queue.encode()).hexdigest(),
    "after_sha256": hashlib.sha256(SM120_queue.encode()).hexdigest(), "whole_inverse": True}}


def small(ref):
    base.scaffold.require(isinstance(ref, dict) and set(ref) == {"path", "bytes", "sha256"}
                          and 0 < ref["bytes"] <= 4 * 2**20, "Actual bounded SM89 prerequisite required")
    body = Path(ref["path"]).read_bytes()
    base.scaffold.require(len(body) == ref["bytes"] and hashlib.sha256(body).hexdigest() == ref["sha256"], "SM89 actual evidence pin")
    return json.loads(body)


def SM89_gate(plan):
    refs = plan["root_source_admission"]["SM89_prerequisite"]
    review = small({"path": plan["root_source_admission"]["path"],
        "bytes": Path(plan["root_source_admission"]["path"]).stat().st_size,
        "sha256": plan["root_source_admission"]["sha256"]})
    base.scaffold.require(review["SM89_prerequisite"] == refs, "Root review binds exact fresh SM89 prerequisites")
    base.scaffold.require(set(refs) == {"root_closed_readout", "receipt", "scalar", "AP", "MF"}
                          and all(refs.values()), "SM120 held until actual SM89 closure")
    close, receipt, scalar, prior_AP, manifest = [small(refs[k]) for k in ("root_closed_readout", "receipt", "scalar", "AP", "MF")]
    base.scaffold.require(close["runtime_source_archive_queue_lease_cleanup_closure_passed"]
        and close["actual_CPU_GPU_pair_and_repeat_diagnostics_passed"] and close["full_operations"] == 8,
        "Actual SM89 source/lease/complete-pair closure")
    for key, field in (("receipt", "actual_receipt"), ("scalar", "actual_scalar_report")):
        base.scaffold.require(all(close[field][k] == refs[key][k] for k in ("path", "sha256")), "Closed actual SM89 evidence joins")
    old = json.loads(SM89_PREP.read_text())
    output = Path(refs["scalar"]["path"]).parent
    command = [str(output) if v == "{output}" else v for v in old["root_command"]]
    sources = {**old["source_sha256"], str(SM89_PREP): base.scaffold.sha(SM89_PREP), refs["AP"]["path"]: refs["AP"]["sha256"]}
    base.scaffold.require(receipt["label"] == SM89_JOB and receipt["exit_code"] == 0
        and receipt["reason"] == "completed" and not receipt["timed_out"] and receipt["gpus"] == [3]
        and receipt["command"] == command and manifest["source_sha256"] == sources
        and [str(output) if v == "{output}" else v for v in manifest["command"]] == command
        and manifest["gpus"] == [3] and manifest["kind"] == "diagnostic", "Actual SM89 source registry/command/C0 allocation")
    for key in ("metadata", "retained_references", "numerical_policy", "Torch_git", "candidate_source", "control_candidate_source", "head_chunks", "operation_variants", "full_operations"):
        base.scaffold.require(prior_AP[key] == old[key] == plan[key], "Same SM89/SM120 operation contract " + key)
    base.scaffold.require(scalar["status"] == "ACTUAL_SM89_R32_GPU_RESIDENT_RETURN_SCREEN_COMPLETE_ALL_QUALIFICATION_HELD"
        and scalar["full_operations_completed"] == 8 and scalar["references_computed"] == scalar["FP64_contractions"] == 0
        and scalar["flags_restored"] and scalar["owned_allocator_cleanup_pass"]
        and scalar["final_allocator_bytes"] == 0 and not scalar["secondary_cleanup_errors"]
        and not scalar.get("primary_error") and not any(scalar["qualification"].values()), "Actual SM89 operation/lifecycle hold scope")
    base.scaffold.require([case["kind"] for case in scalar["cases"]] == ["local", "global"], "Both actual retained cases")
    for case in scalar["cases"]:
        base.scaffold.require([v["completed_gradient_staging_device"] for v in case["variants"]] == ["cpu", "gpu"], "Actual staged and resident return arms")
        for entry in case["variants"]:
            scope, stage = entry["strict_scope"], entry["completed_gradient_staging_device"]
            inverse = scope["source_inverse"]
            selected = plan["control_candidate_source"] if stage == "cpu" else plan["candidate_source"]
            base.scaffold.require(entry["accumulator_device"] == "gpu" and entry["head_chunk"] == 32
                and entry["original_forward_code_unchanged"] and scope["completed"] and scope["rank"] == 3
                and scope["class_backward_restored"] and scope["flags_final"] == [False]*5
                and scope["CUBLAS_WORKSPACE_CONFIG"] is None and not scope["secondary_errors"]
                and inverse["candidate_source_path"] == selected["path"]
                and inverse["accumulator_device"] == "gpu"
                and inverse["complete_accumulators_staged_to_CPU_before_original_final_casts"] == (stage == "cpu"), "Actual current-G return/strict-source contract")
            base.scaffold.require(set(entry["metrics"]) == {"Y", "gQ", "gK", "gV"}, "All16 actual outputs")
            for metric in entry["metrics"].values():
                base.scaffold.require(metric["repeat"]["finite"] and metric["repeat"]["passed"]
                    and metric["CPU_staged_return_pair_diagnostic"]["finite"]
                    and metric["CPU_staged_return_pair_diagnostic"]["passed"], "Actual unchanged paired/repeat floating gates")
    return True


inherited_admission = namespace["admission"]


def admission(path, output, *, prepared_job=None):
    plan = inherited_admission(path, output, prepared_job=prepared_job)
    SM89_gate(plan)
    return plan


base.scaffold.admission = admission
run, queue_contract = base.scaffold.run, namespace["queue_contract"]

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not args.run:
        print('{"default_off":true,"framework_GPU_calls":0,"actual_new_SM89_gate_required":true}')
    else:
        base.scaffold.require(args.plan and args.output, "Exact root SM120 operation command")
        run(args.plan, args.output)
