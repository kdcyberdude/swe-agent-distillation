"""Held one exclusive original-six replica32 trajectory; no native rerun."""
import argparse
import importlib.util
from pathlib import Path
import signal

HERE = Path(__file__).resolve().parent
PREFIX = "sft31-current-replica-original6-training-resume-20261010-"


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


worker = load(HERE / (PREFIX + "entry-v2.py"), "held_replica_original6_entry")
prior = load(HERE / "sft31-current-strict-original6-training-resume-20261010-controller-v1.py", "frozen_strict_original6_controller")
ROOT, PREP, AP, require = worker.ROOT, worker.PREP, worker.AP, worker.require
COMPLETION = '''
            scope_rows = [read(active / f"replica-original6-backward-rank{rank}.json") for rank in range(6)]
            require(all(row["completed_original6_export"] and row["all_owned_class_and_flags_restored"]
                and not row["cleanup_errors"] and len(row["strict_scopes"]) == 1
                and row["strict_scopes"][0]["strict_region_counts"] == {"warmup": 120, "productive": 720}
                and row["strict_scopes"][0]["complete_backward_calls"] == 420
                and row["strict_scopes"][0]["False5_complete_backward_returns"] == 420
                and row["strict_scopes"][0]["regions_restored_before_CPU_accumulation"] == 840
                and row["strict_scopes"][0]["registry_restored"]
                and row["strict_scopes"][0]["native_class_unchanged"] for row in scope_rows),
                "Actual allsix original6 private scope counts, False5 and registry restoration")
'''
SEAMS = (
    ("sft31-current-strict-original6-training-resume-20261010-entry-v1.py", PREFIX + "entry-v2.py"),
    ("job['kind']=='performance' and job['diagnostic_timing'] is False", "job['kind']=='diagnostic' and job['diagnostic_timing'] is True"),
    ("job['timeout_seconds']==1440", "job['timeout_seconds']==720"),
    ("for mode in ('candidate','control'):", "for mode in ('candidate',):"),
    ("time.monotonic()-start<=630 and time.monotonic()-began<=1380", "time.monotonic()-start<=630 and time.monotonic()-began<=690"),
    ("STRICT_ORIGINAL6_PAIR_COMPLETED_PENDING_FRESH_CPU_STATE_AND_TERMINAL_PILOT_QUALIFICATION",
     "REPLICA_ORIGINAL6_SINGLE_COMPLETED_PENDING_CPU_STATE_AND_NATIVE_TERMINAL_PILOT"),
    ("'order':['candidate','control'],'both_checkpoint_residency_verified':True", "'order':['candidate'],'checkpoint_residency_verified':True"),
    ("'CPU_layout_reuse_control_only':True,'grouped_forward_reuse_both_arms':True", "'CPU_layout_reuse_control_only':False,'grouped_forward_reuse_candidate':True"),
    ("'Original complete cached6 trajectory/export outputs; no duplicate heldout evaluation')",
     "'Original complete cached6 trajectory/export outputs; no duplicate heldout evaluation')" + COMPLETION),
    ("Both arms use original strict nested-attention backward with restored False5 outside that region. Native control retains410 dense FSDP/240CPUlayouts; raw candidate retains410 raw owner/zero native dense FSDP. Grouped reuse, original BF16 linearVJP, warmup/reset/six batches,220LoRA, global norm/clip and Adam are unchanged. Observer instrumentation is absent. Fresh complete-state and terminal common-native pilot required for this new reduction cohort; default-native quality, absolute accuracy, sustained performance and hardware limit remain unknown.",
     "One raw replica32 candidate retains410 raw owners/zero native dense frozen FSDP and qualified grouped reuse. Original warmup/reset/six batches,220LoRA, BF16 linearVJP, global norm/clip and Adam remain unchanged. Nested strict policy restores False5 before CPU adds/outer VJP. No observer, early coststop hooks or native training rerun. Retained operation controls and original absolute failures remain held. New trajectory and saved-terminal common-native pilot diagnostics do not promote numerical accuracy, controlled speed, broader quality or hardware limits."),
)


def controller_source():
    original = prior.controller_source()
    changed = worker.routed(original, SEAMS)
    return changed


def run(output):
    scope = {**vars(prior.grouped.original), "__file__": str(Path(__file__).resolve()),
             "PREP": PREP, "AP": AP, "admission": worker.admission}
    exec(compile(controller_source(), __file__ + ":original_single_candidate_lifetime_guards", "exec"), scope)
    scope["controller"](output)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not args.run:
        print('{"default_off":true,"framework_imports":0,"GPU_calls":0}')
        return
    require(args.plan == AP and args.output, "Exact held candidate-only original6 controller")
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError("Original6 whole690s controller")))
    signal.alarm(690)
    try:
        run(args.output)
    finally:
        signal.alarm(0)


if __name__ == "__main__":
    main()
