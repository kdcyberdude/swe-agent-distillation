"""Default-off exclusive six-GPU original6 GPU-accum diagnostic."""
import argparse
import importlib.util
from pathlib import Path
import signal
HERE = Path(__file__).resolve().parent
PREFIX = "sft31-current-GPU-accum-original6-resume-20261010-"
def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
worker = load(HERE / (PREFIX + "entry-v1.py"), "held_GPU_accum_original6_entry")
prior = load(HERE / "sft31-current-replica-original6-training-resume-20261010-controller-v2.py", "frozen_observer_free_R32_original6_controller")
ROOT, PREP, AP, require = worker.ROOT, worker.PREP, worker.AP, worker.require
SEAMS = (("job['max_ram_gib']==208", "job['max_ram_gib']==180"), ("job['timeout_seconds']==720", "job['timeout_seconds']==300"), ('sft31-current-replica-original6-training-resume-20261010-entry-v2.py', 'sft31-current-GPU-accum-original6-resume-20261010-entry-v1.py'), ('time.monotonic()-start<=630 and time.monotonic()-began<=690', 'time.monotonic()-start<=270 and time.monotonic()-began<=285'), ("rss<=208*2**30,'Original total208GiB RSS bound including detached rank sessions'", "rss<=180*2**30,'Original6 total180GiB RSS bound including detached rank sessions'"), ("<=2*2**30,'Bounded2GiB retained pair artifacts'", "<=1*2**30,'Bounded1GiB retained GPU-accum original6 artifacts'"), ("require(process.returncode==0,'Original six-update child failed: '+mode)", "require(process.returncode==0,'Original six-update child failed: '+mode)\n            require(sum(p.stat().st_size for p in output.rglob('*') if p.is_file())<=1*2**30,'Bounded1GiB final original6 artifacts')"), ('replica-original6-backward-rank', 'GPU-accum-original6-backward-rank'), ('["regions_restored_before_CPU_accumulation"] == 840', '["regions_restored_before_accumulation"] == 840'), ('Actual allsix original6 private scope counts, False5 and registry restoration', 'Actual allsix GPU-accum original6 private scope counts, False5 and registry restoration'), ('REPLICA_ORIGINAL6_SINGLE_COMPLETED_PENDING_CPU_STATE_AND_NATIVE_TERMINAL_PILOT', 'GPU_ACCUM_ORIGINAL6_COMPLETED_PENDING_FRESH_CPU_STATE_AND_TERMINAL_EQUIVALENCE'), ("'same_six_update_schedule':True", "'same_six_update_schedule':True,'productive_Adam_updates':6,'warmup_reset_preserved':True,'GPU_accumulation_candidate':True,'original_final_CPU_casts_preserved':True"), ('One raw replica32 candidate retains410 raw owners/zero native dense frozen FSDP and qualified grouped reuse. Original warmup/reset/six batches,220LoRA, BF16 linearVJP, global norm/clip and Adam remain unchanged. Nested strict policy restores False5 before CPU adds/outer VJP. No observer, early coststop hooks or native training rerun. Retained operation controls and original absolute failures remain held. New trajectory and saved-terminal common-native pilot diagnostics do not promote numerical accuracy, controlled speed, broader quality or hardware limits.', 'One raw replica32 GPU-accum candidate retains410 raw owners and grouped reuse. Entire original warmup/reset/six batch Adam trajectory/220LoRA/BF16 linearVJP/globalclip/CPU24/math4 are preserved. StrictFalse5 restores before ordered GPU adds and final original CPU casts. No observers or native rerun. All absolute accuracy holds remain. Fresh finite/state/terminal byte equivalence to the earned replica32 terminal is required before pilot reuse; new pilot, controlled fulltraining performance, sustained use and hardware limits are not inferred.'))
def controller_source():
    return worker.routed(prior.controller_source(), SEAMS)
def run(output):
    scope = {**vars(prior.prior.grouped.original), "__file__": str(Path(__file__).resolve()),
             "PREP": PREP, "AP": AP, "admission": worker.admission}
    exec(compile(controller_source(), __file__ + ":original6_GPU_accum_lifetime_guards", "exec"), scope)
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
    require(args.plan == AP and args.output, "Exact held GPU-accum original6 controller")
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError("Whole285s original6 controller")))
    signal.alarm(285)
    try:
        run(args.output)
    finally:
        signal.alarm(0)
if __name__ == "__main__":
    main()
