"""Held atomic current grouped-best versus raw-owner original-six comparison."""
import argparse
import importlib.util
from pathlib import Path

HERE = Path(__file__).resolve().parent
PREFIX = "sft31-current-strict-original6-training-resume-20261010-"


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


worker = load(HERE / (PREFIX + "entry-v1.py"), "held_raw_original6_worker")
grouped = load(HERE / "sft31-current-grouped-training-binding-resume-20261009-controller-v2.py", "frozen_grouped_pair_controller_source")
ROOT, PREP, AP, require = worker.ROOT, worker.PREP, worker.AP, worker.require


def controller_source():
    return worker.routed(grouped.controller_source(), (
        ("sft31-current-grouped-training-binding-resume-20261009-worker-v2.py", PREFIX + "entry-v1.py"),
        ("CURRENT_GROUPED_TRAINING_BINDING_PAIR_COMPLETED_PENDING_CPU_GRADIENT_STATE_PERFORMANCE_QUALIFICATION",
         "STRICT_ORIGINAL6_PAIR_COMPLETED_PENDING_FRESH_CPU_STATE_AND_TERMINAL_PILOT_QUALIFICATION"),
        ("'FSDP_owner_optimization':False", "'FSDP_owner_optimization':True"),
        ("'CPU_layout_reuse_both_arms':True,'grouped_forward_reuse_candidate':True",
         "'CPU_layout_reuse_control_only':True,'grouped_forward_reuse_both_arms':True,'raw_resident_candidate_only':True"),
        ("Both arms use the qualified current row-only cached6 source and same six updates. Both arms retain qualified immutable CPU layouts; only candidate gate/up sibling output reuse changes. No NLL evaluation; CPU source, tile generation/identity/cache lifetime, per-call dense VJP, trajectory/gradient/state and isolation qualification required. No quality or physics promotion.",
         "Both arms use original strict nested-attention backward with restored False5 outside that region. Native control retains410 dense FSDP/240CPUlayouts; raw candidate retains410 raw owner/zero native dense FSDP. Grouped reuse, original BF16 linearVJP, warmup/reset/six batches,220LoRA, global norm/clip and Adam are unchanged. Observer instrumentation is absent. Fresh complete-state and terminal common-native pilot required for this new reduction cohort; default-native quality, absolute accuracy, sustained performance and hardware limit remain unknown."),
    ))


def run(output):
    scope = {**vars(grouped.original), "__file__": str(Path(__file__).resolve()),
             "PREP": PREP, "AP": AP, "admission": worker.admission}
    exec(compile(controller_source(), __file__ + ":original_atomic_pair_guards", "exec"), scope)
    scope["controller"](output)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", action="store_true"); parser.add_argument("--plan", type=Path); parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not args.run:
        print('{"default_off":true,"framework_imports":0,"GPU_calls":0}')
        return
    require(args.plan == AP and args.output, "Exact held raw original6 controller")
    run(args.output)


if __name__ == "__main__":
    main()
