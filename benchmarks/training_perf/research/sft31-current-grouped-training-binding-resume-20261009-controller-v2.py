"""One held exclusive original cached6 grouped forward reuse comparison."""
import argparse
import importlib.util
import inspect
from pathlib import Path

import sft31_row_only_cached6_isolated_perf_controller_resume_20261009_v1 as original

HERE=Path(__file__).resolve().parent
PREFIX='sft31-current-grouped-training-binding-resume-20261009-'
spec=importlib.util.spec_from_file_location('held_current_layout_pair_worker',HERE/(PREFIX+'worker-v2.py'))
worker=importlib.util.module_from_spec(spec);spec.loader.exec_module(worker)
ROOT,PREP,AP,require=worker.ROOT,worker.PREP,worker.AP,worker.require

def controller_source():
    return worker.routed(inspect.getsource(original.controller),(("job['timeout_seconds']==2700","job['timeout_seconds']==1440"),
        ('sft31_row_only_cached6_isolated_perf_rank_resume_20261009_v1.py',PREFIX+'worker-v2.py'),
        ('time.monotonic()-start<=1230 and time.monotonic()-began<=2620','time.monotonic()-start<=630 and time.monotonic()-began<=1380'),
        ('ISOLATED_PERFORMANCE_ONLY_CACHED6_PAIR_COMPLETED_PENDING_CPU_REUSE_AND_ISOLATION_QUALIFICATION','CURRENT_GROUPED_TRAINING_BINDING_PAIR_COMPLETED_PENDING_CPU_GRADIENT_STATE_PERFORMANCE_QUALIFICATION'),
        ("'same_six_update_schedule':True,'FSDP_owner_optimization':False","'same_six_update_schedule':True,'both_row_only_initializer':True,'FSDP_owner_optimization':False,'CPU_layout_reuse_both_arms':True,'grouped_forward_reuse_candidate':True"),
        ("'limits':'Fresh matched performance-only warm-checkpoint cohort; no heldout evaluation. Old NLL-inclusive children and historical838s are cost/evidence references only. Single pair does not establish seed robustness, minimum quality crossing or cold-storage whole-job time. CPU source/state/pilot-reuse and host-isolation readout required.'",
         "'limits':'Both arms use the qualified current row-only cached6 source and same six updates. Both arms retain qualified immutable CPU layouts; only candidate gate/up sibling output reuse changes. No NLL evaluation; CPU source, tile generation/identity/cache lifetime, per-call dense VJP, trajectory/gradient/state and isolation qualification required. No quality or physics promotion.'")))

def run(output):
    scope={**vars(original),'__file__':str(Path(__file__).resolve()),'PREP':PREP,'AP':AP,'admission':worker.admission}
    exec(compile(controller_source(),__file__+':original_pair_lifetime_guards','exec'),scope);scope['controller'](output)

def main():
    p=argparse.ArgumentParser();p.add_argument('--run',action='store_true');p.add_argument('--plan',type=Path);p.add_argument('--output',type=Path);a=p.parse_args()
    if not a.run:print('{"default_off":true,"framework_imports":0,"GPU_calls":0}');return
    require(a.plan==AP and a.output,'Exact held current layout controller');run(a.output)

if __name__=='__main__':main()
