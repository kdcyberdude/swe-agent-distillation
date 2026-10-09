"""Private default-off exclusive all-six single-update GPU activation fit."""
import argparse
import inspect
from pathlib import Path
import signal

HERE = Path(__file__).resolve().parent
PREFIX = "sft31-current-raw-resident-GPU-activation-fit-resume-20261009-"
import importlib.util

def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

worker = load(HERE / (PREFIX + "entry-v1.py"), "private_GPU_activation_fit_worker")
old = load(HERE / "sft31-current-raw-resident-original6-training-resume-20261009-controller-v1.py", "frozen_raw_original6_controller_for_fit")
ROOT, PREP, AP, require = worker.ROOT, worker.PREP, worker.AP, worker.require

CONTROLLER_SEAMS = (
    ("job['diagnostic_timing'] is False", "job['diagnostic_timing'] is True"),
    ("job['timeout_seconds']==1440", "job['timeout_seconds']==210"),
    ("for mode in ('candidate','control'):", "for mode in ('candidate',):"),
    ("sft31-current-raw-resident-original6-training-resume-20261009-entry-v1.py", PREFIX + "entry-v1.py"),
    ("time.monotonic()-start<=630 and time.monotonic()-began<=1380", "time.monotonic()-start<=150 and time.monotonic()-began<=180"),
    ("<=2*2**30,'Bounded2GiB retained pair artifacts'", "<=1*2**30,'Bounded1GiB retained fit artifacts'"),
    ("RAW_ORIGINAL6_PAIR_COMPLETED_PENDING_FRESH_CPU_GRADIENT_QUALITY_PERFORMANCE_QUALIFICATION", "GPU_ACTIVATION_UPDATE1_FIT_COMPLETED_PENDING_CPU_CONTRACT_PEAK_LIFETIME_REVIEW"),
    ("'order':['candidate','control'],'both_checkpoint_residency_verified':True", "'order':['candidate'],'candidate_checkpoint_residency_verified':True"),
    ("'same_six_update_schedule':True,'both_row_only_initializer':True,'FSDP_owner_optimization':True,'CPU_layout_reuse_control_only':True,'grouped_forward_reuse_both_arms':True,'raw_resident_candidate_only':True",
     "'original_warmup_and_update1':True,'GPU_activation_storage':True,'FSDP_native_weight_removed':410,'CPU_layout_reuse':False,'grouped_forward_reuse_candidate':True,'raw_resident_candidate_only':True"),
    ("Control uses the current qualified grouped-output plus240CPU-layout route; candidate uses identical grouped output and original BF16 input VJP with raw frozen ownership. Both run the unchanged warmup and six-update Adam trajectory. Init fit does not prove training fit. Fresh source/local gradient/trajectory/state/quality and host-isolation qualification required; no inherited raw-candidate pilot, hardware-limit or sustained-speed claim.",
     "Candidate-only memory/real-step fit screen. Original raw-owner/grouped warmup plus update1; only saved tensors stay on GPU. First-update fit does not prove all six updates, repeatability, numerical accuracy, pilot quality, sustained speed or a hardware limit. No performance comparison/promotion."),
    ("    finally:\n        if process is not None:", "    except BaseException as error:\n        write(output/'GPU-activation-fit-controller-failure.json',{'completed':False,'error':repr(error),'controller_seconds':time.monotonic()-began,'peak_tree_RSS_bytes':peak_rss,'peak_board_increment_MiB':peak_board,'missing_rank_exports_and_cleanup_status':'unknown','no_qualification_or_promotion':True})\n        raise\n    finally:\n        if process is not None:"),
)

def controller_source():
    return worker.routed(old.controller_source(), CONTROLLER_SEAMS)

def run(output):
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError("Declared180s whole GPU activation fit controller")))
    signal.alarm(180)
    try:
        scope = {**vars(old.grouped.original), "__file__": str(Path(__file__).resolve()), "PREP": PREP, "AP": AP, "admission": worker.admission}
        exec(compile(controller_source(), __file__ + ":original_atomic_lifetime_guards", "exec"), scope)
        scope["controller"](output)
    finally:
        signal.alarm(0)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", action="store_true"); parser.add_argument("--plan", type=Path); parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not args.run:
        print('{"default_off":true,"framework_imports":0,"GPU_calls":0}'); return
    require(args.plan == AP and args.output, "Exact admitted candidate-only fit controller")
    run(args.output)

if __name__ == "__main__": main()
