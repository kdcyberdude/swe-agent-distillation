"""Private default-off raw-owner GPU activation fit: original warmup/update1 only."""
import argparse
import inspect
import os
from pathlib import Path
import signal
import time

HERE = Path(__file__).resolve().parent
PREFIX = "sft31-current-raw-resident-GPU-activation-fit-resume-20261009-"
ENTRY = Path(__file__).resolve()
PREP, AP = HERE / (PREFIX + "preparation-v1.json"), HERE / (PREFIX + "admitted-plan-v1.json")
import importlib.util

def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

prior = load(HERE / "sft31-current-raw-resident-original6-training-resume-20261009-entry-v1.py", "frozen_raw_original6_for_GPU_fit")
ROOT, require, read, sha, write, routed = prior.ROOT, prior.require, prior.read, prior.sha, prior.write, prior.routed

VALIDATION_SEAMS = (
    ('if args.trajectory and args.model == "31b" and (args.activation_storage != "cpu" or not 1 <= args.repeats <= 12):',
     'if args.trajectory and args.model == "31b" and (args.activation_storage != "gpu" or args.repeats != 1):'),
    ('31B continuous qualification requires CPU activation storage and at most twelve updates',
     'Private GPU activation fit requires exactly one original productive update'),
)

def training_source(source, mode):
    require(mode == "candidate", "Only admitted raw-owner GPU activation fit")
    return routed(prior.training_source(source, mode), VALIDATION_SEAMS)

def route_main_source(source):
    return routed(prior.route_main_source(source), (
        ("TimeoutError('Declared600s held raw-resident rank')", "TimeoutError('Declared120s whole GPU activation fit rank')"),
        ("    signal.alarm(600)\n", "    # Whole120s fit alarm was installed before admission; do not restart it.\n"),
    ))

def raw_outer_source(source):
    return routed(prior.raw_outer_source(source), (("'ENDPOINTS':{'control':6,'candidate':6}", "'ENDPOINTS':{'candidate':1}"),))

def admission(path):
    require(Path(path).resolve() == AP, "Exact held single-update GPU activation fit AP")
    prep, plan = read(PREP), read(path)
    require(set(plan) == set(prep) | {"root_source_admission"}
            and prep["default_off"] is True and prep["dispatch_allowed"] is False
            and plan["default_off"] is False and plan["dispatch_allowed"] is True, "Explicit root fit admission")
    require(all(plan[k] == v for k, v in prep.items() if k not in ("default_off", "dispatch_allowed", "source_sha256", "hold_reason")), "Protected single-update fit plan")
    root = plan["root_source_admission"]
    require(sha(root["path"]) == root["sha256"], "Actual independent root review")
    proof = root["fit_source_proof"]
    require(Path(proof["path"]).resolve() == HERE / (PREFIX + "source-proof-result-v1.json")
            and sha(proof["path"]) == proof["sha256"] and read(proof["path"])["status"] == "PASS_PRIVATE_SOURCE_INVERSE_ADMISSION_DEFAULT_OFF", "Exact fit source proof")
    require(plan["source_sha256"] == {**prep["source_sha256"], str(PREP): sha(PREP), root["path"]: root["sha256"], proof["path"]: proof["sha256"]}, "Exact preparation plus root/proof source closure")
    for name, digest in plan["source_sha256"].items(): require(sha(name) == digest, "Pinned fit source: " + name)
    require(sha(prior.AP) == prep["original6_AP"]["sha256"], "Exact existing original6 AP")
    original = prior.admission(prior.AP)  # Original one-gate/init/current-control/source gates remain intact.
    argv = list(original["worker_arguments_by_arm"]["candidate"])
    argv[argv.index("--activation-storage") + 1] = "gpu"
    argv[argv.index("--repeats") + 1] = "1"
    require(plan["worker_arguments_by_arm"] == {"candidate": argv} and plan["endpoint_updates"] == {"candidate": 1}
            and plan["phase"] == "training" and plan["fit_only"] is True, "Only original warmup/update1 GPU storage")
    budget = dict(original["budget"], worker_seconds=120, queue_seconds=210)
    require(plan["budget"] == budget and plan["resource_proposal"]["whole_child_seconds"] == 150
            and plan["resource_proposal"]["controller_seconds"] == 180 and plan["resource_proposal"]["queue_hard_seconds"] == 210
            and plan["resource_proposal"]["artifact_cap_GiB"] == 1, "Tight inherited memory and fit deadlines")
    ref = plan["base_training_prerequisite"]
    require(sha(ref["path"]) == ref["sha256"], "Actual closed original6 raw-owner contract")
    closed = read(ref["path"])
    require(closed["complete_cycle_result"] is True and closed["profile_gate"]["ready_for_diagnostic_profile"] is True
            and closed["profile_gate"]["actual_training_updates"] == 6
            and closed["gradient_diagnostics"]["matching_actual_initial_adapter_bytes_proved"] is True, "Closed original raw-owner training contract required")
    return plan

def queued_leases(output, plan, plan_path, mode):
    scope = {**vars(prior.original), **globals()}
    exec(compile(inspect.getsource(prior.original.queued_leases), str(ENTRY) + ":unchanged_leases", "exec"), scope)
    return scope["queued_leases"](output, plan, plan_path, mode)

def run(mode, output):
    require(mode == "candidate", "Candidate-only fit worker")
    began = time.monotonic()
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError("Declared120s whole GPU activation fit rank")))
    signal.alarm(120)
    try:
        scope = {**vars(prior), **globals()}
        exec(compile(inspect.getsource(prior.run), str(ENTRY) + ":unchanged_original6_runtime_binding", "exec"), scope)
        scope["run"](mode, output)
    except BaseException as error:
        rank = os.environ.get("LOCAL_RANK", "unknown")
        write(output / f"GPU-activation-fit-failure-rank{rank}.json", {"completed": False, "error": repr(error), "elapsed_seconds": time.monotonic() - began,
              "scope": "Original warmup/update1 fit only; missing exports/lifetime state remain unknown", "no_qualification_or_promotion": True})
        raise
    finally:
        signal.alarm(0)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", action="store_true"); parser.add_argument("--plan", type=Path)
    parser.add_argument("--mode", choices=("candidate",)); parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not args.run:
        print('{"default_off":true,"framework_imports":0,"GPU_calls":0}'); return
    require(args.plan == AP and args.output, "Exact admitted GPU activation fit")
    run(args.mode, args.output)

if __name__ == "__main__": main()
