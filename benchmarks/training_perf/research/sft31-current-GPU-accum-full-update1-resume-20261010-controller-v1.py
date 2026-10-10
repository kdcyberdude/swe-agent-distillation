"""Default-off exclusive six-GPU original update1 GPU-accum diagnostic."""
import argparse
import importlib.util
from pathlib import Path
import signal
HERE = Path(__file__).resolve().parent
PREFIX = "sft31-current-GPU-accum-full-update1-resume-20261010-"
def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
worker = load(HERE / (PREFIX + "entry-v1.py"), "held_GPU_accum_update1_entry")
prior = load(HERE / "sft31-current-replica-original6-training-resume-20261010-controller-v2.py", "frozen_observer_free_R32_original6_controller")
ROOT, PREP, AP, require = worker.ROOT, worker.PREP, worker.AP, worker.require
SEAMS = (('len(cores)==24', 'len(cores)==12'), ("job['cpu_threads']==24 and job['worker_threads']==4 and job['max_ram_gib']==208", "job['cpu_threads']==12 and job['worker_threads']==2 and job['max_ram_gib']==180"), ("job['timeout_seconds']==720", "job['timeout_seconds']==300"), ('sft31-current-replica-original6-training-resume-20261010-entry-v2.py', 'sft31-current-GPU-accum-full-update1-resume-20261010-entry-v1.py'), ('time.monotonic()-start<=630 and time.monotonic()-began<=690', 'time.monotonic()-start<=270 and time.monotonic()-began<=285'), ("rss<=208*2**30,'Original total208GiB RSS bound including detached rank sessions'", "rss<=180*2**30,'Update1 total180GiB RSS bound including detached rank sessions'"), ("<=2*2**30,'Bounded2GiB retained pair artifacts'", "<=1*2**30,'Bounded1GiB retained update1 artifacts'"), ("require(process.returncode==0,'Original six-update child failed: '+mode)", "require(process.returncode==0,'Original update1 child failed: '+mode)\n            require(sum(p.stat().st_size for p in output.rglob('*') if p.is_file())<=1*2**30,'Bounded1GiB final update1 artifacts')"), ('replica-original6-backward-rank', 'GPU-accum-update1-backward-rank'), ('completed_original6_export', 'completed_update1_export'), ('{"warmup": 120, "productive": 720}', '{"warmup": 120, "productive": 120}'), ('["complete_backward_calls"] == 420', '["complete_backward_calls"] == 120'), ('["False5_complete_backward_returns"] == 420', '["False5_complete_backward_returns"] == 120'), ('["regions_restored_before_CPU_accumulation"] == 840', '["regions_restored_before_accumulation"] == 240'), ('Actual allsix original6 private scope counts, False5 and registry restoration', 'Actual allsix update1 GPU-accum private scope counts, False5 and registry restoration'), ('REPLICA_ORIGINAL6_SINGLE_COMPLETED_PENDING_CPU_STATE_AND_NATIVE_TERMINAL_PILOT', 'GPU_ACCUM_UPDATE1_COMPLETED_PENDING_CPU_GRADIENT_STATE_DIAGNOSTICS'), ("'same_six_update_schedule':True", "'original_first_productive_update':True,'productive_Adam_updates':1,'warmup_reset_preserved':True,'GPU_accumulation_candidate':True,'original_final_CPU_casts_preserved':True"), ('One raw replica32 candidate retains410 raw owners/zero native dense frozen FSDP and qualified grouped reuse. Original warmup/reset/six batches,220LoRA, BF16 linearVJP, global norm/clip and Adam remain unchanged. Nested strict policy restores False5 before CPU adds/outer VJP. No observer, early coststop hooks or native training rerun. Retained operation controls and original absolute failures remain held. New trajectory and saved-terminal common-native pilot diagnostics do not promote numerical accuracy, controlled speed, broader quality or hardware limits.', 'One raw replica32 GPU-accum candidate retains410 raw owners and grouped reuse. Original warmup/reset/batch0/220LoRA/BF16 linearVJP/globalclip/Adam1 are preserved. StrictFalse5 restored before ordered GPU adds and final original CPU casts. CPU12/math2 is an explicit resource cohort change. No observers or native rerun. All retained absolute accuracy holds remain; update1 state diagnostics cannot promote numerical, pilot, complete-training performance, sustained use or hardware limits.'))
def controller_source():
    return worker.routed(prior.controller_source(), SEAMS)
def run(output):
    scope = {**vars(prior.prior.grouped.original), "__file__": str(Path(__file__).resolve()),
             "PREP": PREP, "AP": AP, "admission": worker.admission}
    exec(compile(controller_source(), __file__ + ":original_update1_lifetime_guards", "exec"), scope)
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
    require(args.plan == AP and args.output, "Exact held GPU-accum update1 controller")
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError("Whole285s update1 controller")))
    signal.alarm(285)
    try:
        run(args.output)
    finally:
        signal.alarm(0)
if __name__ == "__main__":
    main()
