"""Held exclusive diagnostic pair; no timing or quality promotion."""
import argparse
import importlib.util
import inspect
from pathlib import Path
import signal

HERE=Path(__file__).resolve().parent
PREFIX="sft31-current-raw-local-and-attention-capture-resume-20261009-"


def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module


worker=load(HERE/(PREFIX+'entry-v2.py'),'held_combined_capture_worker')
old=load(HERE/'sft31-current-raw-resident-original6-training-resume-20261009-controller-v1.py','frozen_original6_capture_controller')
ROOT,PREP,AP,require=worker.ROOT,worker.PREP,worker.AP,worker.require

CONTROLLER_SEAMS=(
    ("for mode in ('candidate','control'):","for mode in ('control',):"),
    ("'order':['candidate','control'],'both_checkpoint_residency_verified':True", "'order':['control'],'control_checkpoint_residency_verified':True"),
    ("'FSDP_owner_optimization':True", "'FSDP_owner_optimization':False"),
    ("'both_row_only_initializer':True", "'control_row_only_initializer':True"),
    ("'CPU_layout_reuse_control_only':True,'grouped_forward_reuse_both_arms':True,'raw_resident_candidate_only':True", "'CPU_layout_reuse_control':True,'grouped_forward_reuse_control':True,'raw_resident_candidate_in_this_job':False"),
    ("job['diagnostic_timing'] is False","job['diagnostic_timing'] is True"),
    ("job['timeout_seconds']==1440","job['timeout_seconds']==240"),
    ("sft31-current-raw-resident-original6-training-resume-20261009-entry-v1.py",PREFIX+'entry-v2.py'),
    ("time.monotonic()-start<=630 and time.monotonic()-began<=1380","time.monotonic()-start<=180 and time.monotonic()-began<=210"),
    ("<=2*2**30,'Bounded2GiB retained pair artifacts'","<=1536*2**20,'Bounded1.5GiB retained control capture artifacts'"),
    ('RAW_ORIGINAL6_PAIR_COMPLETED_PENDING_FRESH_CPU_GRADIENT_QUALITY_PERFORMANCE_QUALIFICATION','ORIGINAL_UPDATE1_LOCAL_GRADIENT_ATTENTION_CAPTURE_CLOSED_PENDING_READOUT'),
    ("'same_six_update_schedule':True","'same_original_warmup_reset_update1_schedule':True"),
    ("Control uses the current qualified grouped-output plus240CPU-layout route; candidate uses identical grouped output and original BF16 input VJP with raw frozen ownership. Both run the unchanged warmup and six-update Adam trajectory. Init fit does not prove training fit. Fresh source/local gradient/trajectory/state/quality and host-isolation qualification required; no inherited raw-candidate pilot, hardware-limit or sustained-speed claim.",
     "Qualified-native control capture only: original warmup/reset/update1. Reuse the previous completed rawcandidate child. Observe pre-foreach_reduce local LoRA-B gradients on all six and native v8 represented attention inputs on rank1 layers1/5 with no-grad observation. Timings are instrumented, no performance, numerical or quality promotion; missing fixtures remain unknown."),
)


def controller_source():return worker.routed(old.controller_source(),CONTROLLER_SEAMS)


def run(output):
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('Declared210s diagnostic controller')));signal.alarm(210)
    try:
        scope={**vars(old.grouped.original),'__file__':str(Path(__file__).resolve()),'PREP':PREP,'AP':AP,'admission':worker.admission}
        exec(compile(controller_source(),__file__+':unchanged_atomic_lifetime_guards','exec'),scope);scope['controller'](output)
    finally:signal.alarm(0)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--run',action='store_true');parser.add_argument('--plan',type=Path);parser.add_argument('--output',type=Path);args=parser.parse_args()
    if not args.run:print('{"default_off":true,"framework_imports":0,"GPU_calls":0}');return
    require(args.plan==AP and args.output,'Exact held diagnostic controller');run(args.output)


if __name__=='__main__':main()
