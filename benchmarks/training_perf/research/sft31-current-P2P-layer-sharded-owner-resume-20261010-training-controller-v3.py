"""Default-off exclusive all-six layer-shard/GPU-activation Adam1 fit screen."""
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


worker = load(HERE / (PREFIX + "training-entry-v3.py"), "held_layer_shard_Adam1_entry")
prior = load(HERE / "sft31-current-GPU-accum-full-update1-resume-20261010-controller-v1.py", "earned_update1_controller_for_layer_shards")
ROOT, PREP, AP, require = worker.ROOT, worker.PREP, worker.AP, worker.require
SEAMS = (("len(cores)==12", "len(cores)==24"),
    ("job['cpu_threads']==12 and job['worker_threads']==2", "job['cpu_threads']==24 and job['worker_threads']==4"),
    ("sft31-current-GPU-accum-full-update1-resume-20261010-entry-v1.py", PREFIX + "training-entry-v3.py"),
    ("GPU_ACCUM_UPDATE1_COMPLETED_PENDING_CPU_GRADIENT_STATE_DIAGNOSTICS", "LAYER_SHARDED_GPU_ACTIVATION_UPDATE1_COMPLETED_ALL_QUALIFICATION_HELD"),
    ("'original_final_CPU_casts_preserved':True", "'original_final_CPU_casts_preserved':False,'GPU_activation_storage':True,'layer_sharded_raw_storage':True"),
    ("Original warmup/reset/batch0/220LoRA/BF16 linearVJP/globalclip/Adam1 are preserved. StrictFalse5 restored before ordered GPU adds and final original CPU casts. CPU12/math2 is an explicit resource cohort change. No observers or native rerun.",
     "Original warmup/reset/batch0/220LoRA/BF16 linearVJP/globalclip/Adam1 and checkpoint replay are preserved. StrictFalse5 restores before ordered GPU adds and tested GPU final casts. Six-way raw byte shards plus one synchronous layer, GPU activations and CPU24/math4 form a new correctness/fit cohort. No observers or native rerun."))


def controller_source():
    return worker.routed(prior.controller_source(), SEAMS)


def run(output):
    scope = {**vars(prior.prior.prior.grouped.original), "__file__": str(Path(__file__).resolve()),
             "PREP": PREP, "AP": AP, "admission": worker.admission}
    exec(compile(controller_source(), __file__ + ":held_layer_shard_update1_controller", "exec"), scope)
    scope["controller"](output)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", action="store_true"); parser.add_argument("--plan", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not args.run:
        print('{"default_off":true,"framework_imports":0,"GPU_calls":0}')
        return
    require(args.plan == AP and args.output, "Exact NEW layer-shard controller")
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError("Whole285s layer-shard controller")))
    signal.alarm(285)
    try:
        run(args.output)
    finally:
        signal.alarm(0)


if __name__ == "__main__": main()
