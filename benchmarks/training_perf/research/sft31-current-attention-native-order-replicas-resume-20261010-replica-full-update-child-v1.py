"""Default-off immutable raw update1 route with private replica dispatch."""
import argparse
import importlib.util
from pathlib import Path
import signal

HERE = Path(__file__).resolve().parent
PREFIX = "sft31-current-attention-native-order-replicas-resume-20261010-"
ENTRY = Path(__file__).resolve()
CONTROLLER = HERE / (PREFIX + "replica-full-update-controller-v1.py")
PREP = HERE / (PREFIX + "replica-full-update-preparation-v2.json")
AP = HERE / (PREFIX + "replica-full-update-admitted-plan-v1.json")
FROZEN = HERE / "sft31-current-raw-q59-localization-resume-20261010-strict-backward-counterpart-preparation-v1.py"
INSTALLER = HERE / (PREFIX + "replica-full-update-installer-v1.py")


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def make_route():
    frozen = load(FROZEN, "owned_replica_frozen_strict_raw_route")
    frozen.ENTRY, frozen.PREP, frozen.HELPER = ENTRY, PREP, INSTALLER
    frozen.ARM_MODES, frozen.ARM_AP = {"raw": "candidate"}, {"raw": AP}
    original_effective = frozen.effective_source

    def effective(arm):
        source = original_effective(arm)
        seams = (("PREFIX+'strict-backward-counterpart-preparation-v1.json'", repr(PREP.name)),
                 ("PREFIX+'strict-backward-raw-admitted-plan-v1.json'", repr(AP.name)),
                 ("'__file__':str(ENTRY),'PREP':PREP,'AP':AP,'admission':admission",
                  "'__file__':str(_replica_controller),'PREP':PREP,'AP':AP,'admission':admission"))
        original = source
        for before, after in seams:
            frozen.require(source.count(before) == 1, "Exact replica namespace seam")
            source = source.replace(before, after, 1)
        inverse = source
        for before, after in reversed(seams):
            inverse = inverse.replace(after, before, 1)
        frozen.require(inverse == original, "Whole frozen strict raw effective-source inverse")
        return source
    frozen.effective_source = effective
    route = frozen.make_route("raw")
    route._replica_controller = CONTROLLER
    original_admission = route.admission

    def admission(path):
        plan = original_admission(path)
        for kind in ("SM89", "SM120"):
            ref = plan["replica_full_update"]["architecture_prerequisites"][kind]
            route.require(route.sha(ref["path"]) == ref["sha256"], "Actual architecture prerequisite pin")
            earned = route.read(ref["path"])
            route.require(earned["closure_passed"] is True and earned["eight_operations_completed"] is True
                and earned["source_plan_manifest_launch_lease_cleanup_checks_passed"] is True
                and earned["allocator_final_bytes"] == 0
                and all(x["all_four_repeats_and_pairs_exact"] and x["strict_reference_metrics_identical"] for x in earned["summary"]),
                "Earned architecture operation pairs/cost/lifecycle only; inherited absolute errors held")
        return plan
    route.admission = admission
    return route


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--mode", choices=("candidate",))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not args.run:
        print('{"default_off":true,"framework_imports":0,"GPU_calls":0}')
        return
    if args.plan != AP or args.mode != "candidate" or not args.output:
        raise RuntimeError("Exact root replica update1 child AP/mode/output")
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError("Replica whole150s rank")))
    signal.alarm(150)
    try:
        make_route().rank_run(args.output)
    finally:
        signal.alarm(0)


if __name__ == "__main__":
    main()
