"""Held single all-six raw complete-update profile; original lease/cap cleanup."""
import argparse
import importlib.util
import inspect
from pathlib import Path
import sft31_row_only_cached6_isolated_perf_controller_resume_20261009_v1 as original

HERE=Path(__file__).resolve().parent
PREFIX="sft31-current-raw-resident-complete-profile-resume-20261009-"
spec=importlib.util.spec_from_file_location('held_raw_complete_profile',HERE/(PREFIX+'worker-v1.py'))
worker=importlib.util.module_from_spec(spec);spec.loader.exec_module(worker)
ROOT,PREP,AP=worker.ROOT,worker.PREP,worker.AP


def controller_source():
    return worker.routed(inspect.getsource(original.controller), (
        ("job['kind']=='performance' and job['diagnostic_timing'] is False", "job['kind']=='diagnostic' and job['diagnostic_timing'] is True"),
        ("job['timeout_seconds']==2700", "job['timeout_seconds']==720"),
        ("for mode in ('candidate','control'):", "for mode in ('candidate',):"),
        ("sft31_row_only_cached6_isolated_perf_rank_resume_20261009_v1.py", PREFIX+'worker-v1.py'),
        ('time.monotonic()-start<=1230 and time.monotonic()-began<=2620', 'time.monotonic()-start<=630 and time.monotonic()-began<=700'),
        ("<=2*2**30,'Bounded2GiB retained pair artifacts'", "<=8*2**30,'Bounded8GiB retained two-update six-rank raw diagnostic artifacts'"),
        ("ISOLATED_PERFORMANCE_ONLY_CACHED6_PAIR_COMPLETED_PENDING_CPU_REUSE_AND_ISOLATION_QUALIFICATION", "RAW_COMPLETE_UPDATE1_2_PROFILE_COMPLETED_PENDING_CPU_COVERAGE_CORRELATION_CLOCK_QUALIFICATION"),
        ("'order':['candidate','control'],'both_checkpoint_residency_verified':True", "'order':['candidate'],'checkpoint_residency_verified':True"),
        ('Fresh matched performance-only warm-checkpoint cohort; no heldout evaluation. Old NLL-inclusive children and historical838s are cost/evidence references only. Single pair does not establish seed robustness, minimum quality crossing or cold-storage whole-job time. CPU source/state/pilot-reuse and host-isolation readout required.', 'Candidate-only original firsttwo updates after separate warmup; complete forward/backward/gradientvalidation/communication/Adam/finalsync are diagnostic. Profiler overhead prevents using recorded throughput as unprofiled speed. CPU anchors/trace correlation support perrank placement; crossrank GPU calibration,wirebandwidth and hardwarebounds remain unknown. Original6 memory/source/initialstate/finite gate required; numerical/pilot/broaderquality mayremainheld.'),
        ("'same_six_update_schedule':True,'FSDP_owner_optimization':False", "'profiled_original_updates':[1,2],'same_first_two_batch_and_Adam_protocol':True,'FSDP_owner_optimization':True,'GPU_clock_calibration_qualified':False"),
    ))


def run(output):
    scope={**vars(original),'__file__':str(Path(__file__).resolve()),'PREP':PREP,'AP':AP,'admission':worker.admission}
    exec(compile(controller_source(),__file__+':original_allocation_lifetime_guards','exec'),scope)
    scope['controller'](output)


def main():
    cli=argparse.ArgumentParser();cli.add_argument('--run',action='store_true');cli.add_argument('--plan',type=Path);cli.add_argument('--output',type=Path);args=cli.parse_args()
    if not args.run:print('{"default_off":true,"framework_imports":0,"GPU_calls":0}');return
    worker.require(args.plan==AP and args.output,'Exact held profilecontroller');run(args.output)


if __name__=='__main__':main()
