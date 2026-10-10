"""Thin default-off exclusive six-GPU centered attention Adam1 controller."""
import argparse
import importlib.util
from pathlib import Path
import signal

HERE = Path(__file__).resolve().parent
PREFIX = "sft31-current-attention-centered-BF16-training-resume-20261010-"


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


worker = load(HERE / (PREFIX + "worker-v1.py"), "held_centered_attention_Adam1_worker")
prior = load(HERE / "sft31-current-sharded-MLP-replay-resume-20261010-controller-v1.py",
             "earned_MLP_Adam1_controller")
ROOT, PREP, AP, require = worker.ROOT, worker.PREP, worker.AP, worker.require
OLD_SCOPE = '''            scope_rows = [read(active / f"GPU-accum-update1-backward-rank{rank}.json") for rank in range(6)]
            require(all(row["completed_update1_export"] and row["all_owned_class_and_flags_restored"]
                and not row["cleanup_errors"] and len(row["strict_scopes"]) == 1
                and row["strict_scopes"][0]["strict_region_counts"] == {"warmup": 120, "productive": 120}
                and row["strict_scopes"][0]["complete_backward_calls"] == 120
                and row["strict_scopes"][0]["False5_complete_backward_returns"] == 120
                and row["strict_scopes"][0]["regions_restored_before_accumulation"] == 240
                and row["strict_scopes"][0]["registry_restored"]
                and row["strict_scopes"][0]["native_class_unchanged"] for row in scope_rows),
                "Actual allsix update1 GPU-accum private scope counts, False5 and registry restoration")'''
NEW_SCOPE = '''            scope_rows = [read(active / f"centered-attention-update1-backward-rank{rank}.json") for rank in range(6)]
            require(all(row["completed_update1_export"] and row["all_owned_class_and_flags_restored"]
                and not row["primary_failure_retained"] and not row["cleanup_errors"]
                and len(row["manual_attention_scopes"]) == 1
                and row["manual_attention_scopes"][0]["completed"]
                and row["manual_attention_scopes"][0]["regions_restored"] == 360
                and row["manual_attention_scopes"][0]["manual_mm_ledger"]["BF16_input_mm"] == 64320
                and not row["manual_attention_scopes"][0]["secondary_errors"]
                and row["manual_attention_scopes"][0]["registry_restored"]
                and row["manual_attention_scopes"][0]["native_class_unchanged"] for row in scope_rows),
                "Actual allsix NEW manual240FW/120VJP/360restores/64320mm and registry cleanup")'''
SEAMS = (("sft31-current-sharded-MLP-replay-resume-20261010-entry-v1.py", PREFIX + "worker-v1.py"),
    (OLD_SCOPE, NEW_SCOPE),
    ("INNER_MLP_REPLAY_UPDATE1_COMPLETED_ALL_QUALIFICATION_HELD",
     "CENTERED_BF16_ATTENTION_UPDATE1_COMPLETED_ALL_QUALIFICATION_HELD"),
    ("'GPU_accumulation_candidate':True", "'GPU_accumulation_candidate':False,'centered_BF16_attention_candidate':True,'common_attention_forward_changed':True"),
    ("One raw replica32 GPU-accum candidate retains410 raw owners and grouped reuse.",
     "One centered BF16 common-forward/VJP learner retains410 sharded raw owners and grouped reuse."),
    ("StrictFalse5 restores before ordered GPU adds and tested GPU final casts.",
     "Manual deterministic BF16 products/F32 outputs restore externalFalse5; new240FW/120VJP counts replace old SDPA strict scopes."))


def controller_source():
    return worker.routed(prior.controller_source(), SEAMS)


def run(output):
    scope = {**vars(prior.prior.prior.prior.prior.grouped.original), "__file__": str(Path(__file__).resolve()),
             "PREP": PREP, "AP": AP, "admission": worker.admission}
    exec(compile(controller_source(), __file__ + ":held_centered_attention_controller", "exec"), scope)
    scope["controller"](output)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", action="store_true"); parser.add_argument("--plan", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not args.run:
        print('{"default_off":true,"framework_imports":0,"GPU_calls":0}')
        return
    require(args.plan == AP and args.output, "Exact NEW centered attention controller")
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError("Whole285s centered attention controller")))
    signal.alarm(285)
    try:
        run(args.output)
    finally:
        signal.alarm(0)


if __name__ == "__main__": main()
