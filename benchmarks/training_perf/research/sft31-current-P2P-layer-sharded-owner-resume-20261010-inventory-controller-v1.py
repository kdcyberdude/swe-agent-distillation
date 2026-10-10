"""Default-off all-six scalar protocol observation; parent owns admission/dispatch."""
import argparse
import importlib.util
from pathlib import Path
import signal

HERE = Path(__file__).resolve().parent
PREFIX = "sft31-current-P2P-layer-sharded-owner-resume-20261010-"


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


worker = load(HERE / (PREFIX + "inventory-entry-v1.py"), "held_layer_protocol_inventory_entry")
prior = load(HERE / "sft31-current-GPU-accum-full-update1-resume-20261010-controller-v1.py", "earned_update1_controller_source")
ROOT, PREP, AP, require = worker.ROOT, worker.PREP, worker.AP, worker.require
SEAMS = (("len(cores)==12", "len(cores)==24"),
    ("job['cpu_threads']==12 and job['worker_threads']==2", "job['cpu_threads']==24 and job['worker_threads']==4"),
    ("sft31-current-GPU-accum-full-update1-resume-20261010-entry-v1.py", PREFIX + "inventory-entry-v1.py"),
    ("GPU_ACCUM_UPDATE1_COMPLETED_PENDING_CPU_GRADIENT_STATE_DIAGNOSTICS", "LAYER_PROTOCOL_INVENTORY_UPDATE1_COMPLETE_QUALIFICATION_HELD"),
    ("No observers or native rerun.", "Scalar layer/recompute/private-VJP observation only; no native rerun."),
    ("CPU12/math2 is an explicit resource cohort change.", "CPU24/math4 matches current G; this instrumented run is not a speed control."))


def controller_source():
    return worker.routed(prior.controller_source(), SEAMS)


def run(output):
    scope = {**vars(prior.prior.prior.grouped.original), "__file__": str(Path(__file__).resolve()),
             "PREP": PREP, "AP": AP, "admission": worker.admission}
    exec(compile(controller_source(), __file__ + ":scalar_inventory_lifetime_guards", "exec"), scope)
    scope["controller"](output)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", action="store_true"); parser.add_argument("--plan", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not args.run:
        print('{"default_off":true,"framework_imports":0,"GPU_calls":0}')
        return
    require(args.plan == AP and args.output, "Exact NEW inventory controller")
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError("Whole285s scalar inventory controller")))
    signal.alarm(285)
    try:
        run(args.output)
    finally:
        signal.alarm(0)


if __name__ == "__main__":
    main()
