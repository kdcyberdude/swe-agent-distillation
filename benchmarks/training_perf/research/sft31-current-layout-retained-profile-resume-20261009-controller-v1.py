"""One exclusive current-layout candidate child; update6 is diagnostic only."""
import argparse
import importlib.util
import inspect
from pathlib import Path

import sft31_row_only_cached6_isolated_perf_controller_resume_20261009_v1 as original

HERE = Path(__file__).resolve().parent
PREFIX = 'sft31-current-layout-retained-profile-resume-20261009-'
spec = importlib.util.spec_from_file_location('current_layout_passive_observer', HERE/(PREFIX+'worker-v1.py'))
worker = importlib.util.module_from_spec(spec); spec.loader.exec_module(worker)
ROOT, PREP, AP = worker.ROOT, worker.PREP, worker.AP


def controller_source():
    return worker.observer.routed(inspect.getsource(original.controller), (
        ("job['kind']=='performance' and job['diagnostic_timing'] is False", "job['kind']=='diagnostic' and job['diagnostic_timing'] is True"),
        ("job['timeout_seconds']==2700", "job['timeout_seconds']==660"),
        ("for mode in ('candidate','control'):", "for mode in ('candidate',):"),
        ('sft31_row_only_cached6_isolated_perf_rank_resume_20261009_v1.py', PREFIX+'worker-v1.py'),
        ('time.monotonic()-start<=1230 and time.monotonic()-began<=2620', 'time.monotonic()-start<=630 and time.monotonic()-began<=645'),
        ("<=2*2**30,'Bounded2GiB retained pair artifacts'", "<=4*2**30,'Bounded4GiB retained current-layout diagnostic artifacts'"),
        ('ISOLATED_PERFORMANCE_ONLY_CACHED6_PAIR_COMPLETED_PENDING_CPU_REUSE_AND_ISOLATION_QUALIFICATION', 'CURRENT_LAYOUT_UPDATE6_PROFILE_COMPLETED_PENDING_CPU_ATTRIBUTION'),
        ("'order':['candidate','control'],'both_checkpoint_residency_verified':True", "'order':['candidate'],'checkpoint_residency_verified':True"),
    ))


def run(output):
    scope = {**vars(original), '__file__': str(Path(__file__).resolve()), 'PREP': PREP, 'AP': AP, 'admission': worker.admission}
    exec(compile(controller_source(), __file__+':original_single_child_resource_guards', 'exec'), scope)
    scope['controller'](output)


def main():
    cli = argparse.ArgumentParser(); cli.add_argument('--run', action='store_true'); cli.add_argument('--plan', type=Path); cli.add_argument('--output', type=Path)
    args = cli.parse_args()
    if not args.run: print('{"default_off":true,"framework_imports":0,"GPU_calls":0}'); return
    worker.require(args.plan == AP and args.output, 'Exact held single candidate diagnostic controller')
    run(args.output)


if __name__ == '__main__': main()
