"""Default-off same-cap all-six Adam1 with only rank2 collecting a profile."""
import argparse
import importlib.util
from pathlib import Path
import signal

HERE = Path(__file__).resolve().parent
PREFIX = "sft31-current-sharded-MLP-replay-resume-20261010-"


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


worker = load(HERE / (PREFIX + "profile-worker-v1.py"), "held_complete_update_profile")
prior = load(HERE / (PREFIX + "controller-v1.py"), "frozen_successful_MLP_controller")
ROOT, PREP, AP, require = worker.ROOT, worker.PREP, worker.AP, worker.require
SEAMS = ((PREFIX + "entry-v1.py", PREFIX + "profile-worker-v1.py"),
         ("INNER_MLP_REPLAY_UPDATE1_COMPLETED_ALL_QUALIFICATION_HELD", "INNER_MLP_REPLAY_UPDATE1_PROFILE_RANK2_COMPLETED_ALL_QUALIFICATION_HELD"),
         ("'inner_MLP_checkpoint_bypassed':True", "'inner_MLP_checkpoint_bypassed':True,'rank2_complete_update_profile':True,'diagnostic_timing':True"),
         ("No observers or native rerun.", "Only rank2 passive CPU/CUDA observation captures complete productive update1; no native rerun; timings diagnostic."))


def controller_source():
    source = prior.controller_source()
    changed = worker.current.worker.routed(source, SEAMS)
    inverse = changed
    for before, after in reversed(SEAMS):
        require(inverse.count(after) == 1, "Unique controller inverse")
        inverse = inverse.replace(after, before, 1)
    require(inverse == source, "Entire original MLP controller inverse; only child namespace/truthful profile receipts")
    return changed


def run(output):
    scope = {**vars(prior.prior.prior.prior.prior.grouped.original), "__file__": str(Path(__file__).resolve()),
             "PREP": PREP, "AP": AP, "admission": worker.admission}
    exec(compile(controller_source(), __file__ + ":held_rank2_profile_controller", "exec"), scope)
    scope["controller"](output)


def main():
    parser = argparse.ArgumentParser(); parser.add_argument("--run", action="store_true")
    parser.add_argument("--plan", type=Path); parser.add_argument("--output", type=Path); args = parser.parse_args()
    if not args.run:
        print('{"default_off":true,"framework_imports":0,"GPU_calls":0}'); return
    require(args.plan == AP and args.output, "Exact held profile controller")
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError("Whole285s profile controller"))); signal.alarm(285)
    try: run(args.output)
    finally: signal.alarm(0)


if __name__ == "__main__": main()
