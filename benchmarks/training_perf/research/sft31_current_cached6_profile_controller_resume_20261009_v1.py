"""One exclusive current-candidate profile child; retain original lifetime guards."""
import argparse
import ast
import inspect
from pathlib import Path
import sft31_row_only_cached6_isolated_perf_controller_resume_20261009_v1 as original
import sft31_current_cached6_profile_resume_20261009_v1 as worker

HERE,ROOT,PREP,AP=worker.HERE,worker.ROOT,worker.PREP,worker.AP

def controller_source():
    source=inspect.getsource(original.controller)
    seams=(("job['kind']=='performance' and job['diagnostic_timing'] is False","job['kind']=='diagnostic' and job['diagnostic_timing'] is True"),
           ("job['timeout_seconds']==2700","job['timeout_seconds']==960"),
           ("for mode in ('candidate','control'):","for mode in ('candidate',):"),
           ("sft31_row_only_cached6_isolated_perf_rank_resume_20261009_v1.py","sft31_current_cached6_profile_resume_20261009_v1.py"),
           ('time.monotonic()-start<=1230 and time.monotonic()-began<=2620','time.monotonic()-start<=930 and time.monotonic()-began<=945'),
           ("<=2*2**30,'Bounded2GiB retained pair artifacts'","<=4*2**30,'Bounded4GiB retained current diagnostic artifacts'"),
           ('ISOLATED_PERFORMANCE_ONLY_CACHED6_PAIR_COMPLETED_PENDING_CPU_REUSE_AND_ISOLATION_QUALIFICATION','CURRENT_CACHED6_COMPLETE_UPDATE6_PROFILE_COMPLETED_PENDING_CPU_ATTRIBUTION'),
           ("'order':['candidate','control'],'both_checkpoint_residency_verified':True","'order':['candidate'],'checkpoint_residency_verified':True"))
    changed=worker.routed(source,seams)
    return changed

def run(output):
    scope={**vars(original),'__file__':str(Path(__file__).resolve()),'PREP':PREP,'AP':AP,'admission':worker.admission}
    exec(compile(controller_source(),__file__+':original_lifetime_observation_route','exec'),scope)
    scope['controller'](output)

def main():
    p=argparse.ArgumentParser();p.add_argument('--run',action='store_true');p.add_argument('--plan',type=Path);p.add_argument('--output',type=Path);a=p.parse_args()
    if not a.run:print('{"default_off":true,"framework_imports":0,"GPU_calls":0}');return
    worker.require(a.plan==AP and a.output,'Exact held current cached6 controller');run(a.output)

if __name__=='__main__':main()
