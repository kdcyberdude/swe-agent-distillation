"""Default-off exclusive all-six inner-MLP replay Adam1 screen."""
import argparse
import importlib.util
from pathlib import Path
import signal

HERE = Path(__file__).resolve().parent
PREFIX = "sft31-current-sharded-MLP-replay-resume-20261010-"


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


worker = load(HERE / (PREFIX + "entry-v1.py"), "held_inner_MLP_Adam1_entry")
prior = load(HERE / "sft31-current-P2P-layer-sharded-owner-resume-20261010-training-controller-v4.py",
             "frozen_sharded_Adam1_controller")
ROOT, PREP, AP, require = worker.ROOT, worker.PREP, worker.AP, worker.require
OLD_ENTRY = "sft31-current-P2P-layer-sharded-owner-resume-20261010-training-entry-v4.py"
NEW_ENTRY = PREFIX + "entry-v1.py"
SEAMS = ((OLD_ENTRY, NEW_ENTRY),
         ("LAYER_SHARDED_GPU_ACTIVATION_UPDATE1_COMPLETED_ALL_QUALIFICATION_HELD",
          "INNER_MLP_REPLAY_UPDATE1_COMPLETED_ALL_QUALIFICATION_HELD"),
         ("'layer_sharded_raw_storage':True", "'layer_sharded_raw_storage':True,'inner_MLP_checkpoint_bypassed':True"),
         ("and checkpoint replay are preserved.",
          "and outer/qv/norm checkpoint replay are preserved; only the inner MLP checkpoint is bypassed."))


def controller_source():
    source = prior.controller_source()
    changed = worker.worker.routed(source, SEAMS)
    inverse = changed
    for before, after in reversed(SEAMS):
        require(inverse.count(after) == 1, "Unique controller inverse seam")
        inverse = inverse.replace(after, before, 1)
    require(inverse == source, "Entire V4 controller inverse; only entry namespace and truthful receipt declarations differ")
    return changed


def run(output):
    scope = {**vars(prior.prior.prior.prior.grouped.original), "__file__": str(Path(__file__).resolve()),
             "PREP": PREP, "AP": AP, "admission": worker.admission}
    exec(compile(controller_source(), __file__ + ":held_inner_MLP_controller", "exec"), scope)
    scope["controller"](output)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", action="store_true"); parser.add_argument("--plan", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not args.run:
        print('{"default_off":true,"framework_imports":0,"GPU_calls":0}')
        return
    require(args.plan == AP and args.output, "Exact NEW MLP replay controller")
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError("Whole285s inner-MLP controller")))
    signal.alarm(285)
    try:
        run(args.output)
    finally:
        signal.alarm(0)


if __name__ == "__main__": main()
