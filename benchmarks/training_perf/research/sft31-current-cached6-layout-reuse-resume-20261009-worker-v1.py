"""Held current row-only cached6 pair; candidate reuses immutable CPU layouts."""
import argparse
import ast
from contextlib import contextmanager
import importlib.util
import inspect
from pathlib import Path
import sys

import sft31_row_only_cached6_isolated_perf_rank_resume_20261009_v1 as original

HERE,ROOT,require,read,sha,write=original.HERE,original.ROOT,original.require,original.read,original.sha,original.write
PREFIX='sft31-current-cached6-layout-reuse-resume-20261009-'
PREP,AP=HERE/(PREFIX+'preparation-v1.json'),HERE/(PREFIX+'admitted-plan-v1.json')
ENTRY=Path(__file__).resolve();LABEL='sft31_current_cached6_layout_reuse_pair_resume_20261009_v1'
HELPER=HERE/(PREFIX+'helper-v1.py')

def routed(source,seams):
    changed=source
    for before,after in seams:
        require(changed.count(before)==1 and after not in changed,'Unique current layout route seam');changed=changed.replace(before,after,1)
    inverse=changed
    for before,after in reversed(seams):inverse=inverse.replace(after,before,1)
    require(inverse==source,'Entire original wrapper inverse');ast.parse(changed);return changed

def admission(path):
    require(Path(path).resolve()==AP,'Exact held layout reuse plan');prep,plan=read(PREP),read(path)
    require(set(plan)==set(prep)|{'root_source_admission'} and prep['default_off'] is True and prep['dispatch_allowed'] is False
            and plan['default_off'] is False and plan['dispatch_allowed'] is True,'Explicit root admission')
    require(all(plan[k]==v for k,v in prep.items() if k not in ('default_off','dispatch_allowed','source_sha256','hold_reason')),'Protected current cached6 workload/layout/resources')
    root=plan['root_source_admission'];require(sha(root['path'])==root['sha256'],'Actual root review pin')
    require(plan['source_sha256']=={**prep['source_sha256'],str(PREP):sha(PREP),root['path']:root['sha256']},'Exact held plus root source closure')
    for name,digest in plan['source_sha256'].items():require(sha(name)==digest,'Pinned current source: '+name)
    old=read(plan['current_candidate_binding']['admitted_plan']['path']);argv=old['worker_arguments_by_arm']['candidate']
    require(plan['endpoint_updates']=={'control':6,'candidate':6} and plan['worker_arguments_by_arm']=={'control':argv,'candidate':argv},'Both arms exactly current row-only six-update schedule')
    require(plan['layout_reuse']['cap_bytes_per_rank']==16535715840 and plan['layout_reuse']['unique_groups']==240,'Exact original immutable layout bound')
    return plan

@contextmanager
def layout_context(native,output,rank,mode):
    spec=importlib.util.spec_from_file_location('held_current_cpu_layout_reuse',HELPER);helper=importlib.util.module_from_spec(spec);spec.loader.exec_module(helper)
    completed=False;stats=None
    try:
        with helper.input_layout_reuse(native,mode=='candidate') as stats:
            yield
        completed=True
    finally:
        write(output/f'layout-reuse-rank{rank}.json',dict(rank=rank,mode=mode,completed=completed,plan_sha256=sha(AP),helper_sha256=sha(HELPER),
              native_source_sha256=sha(native.__file__),stats=stats,original_functions_restored=stats is not None and stats['methods_restored'],
              no_new_GPU_cache_or_FSDP_scheduler=True,no_numerical_or_quality_promotion=True))

def route_main_source(source):
    current=original.route_main_source(source)
    before="        # Control executes the exact original source with no numerical/cache fork.\n        executed=source if args.mode=='control' else instrument_source(source)\n        exec(compile(executed,namespace['__file__'],'exec'),namespace)\n"
    after="        # Both arms retain the qualified row-only initializer and current arithmetic.\n        with _layout_reuse_context(native,args.output,rank,args.mode):\n            executed=instrument_source(source)\n            exec(compile(executed,namespace['__file__'],'exec'),namespace)\n"
    return routed(current,((before,after),("TimeoutError('Declared1200s endpoint child')","TimeoutError('Declared600s current layout pair rank')"),('    signal.alarm(1200)\n','    signal.alarm(600)\n')))

def queued_leases(output,plan,plan_path,mode):
    scope={**vars(original),**globals()};source=inspect.getsource(original.queued_leases)
    exec(compile(source,str(ENTRY)+':original_ancestor_route','exec'),scope);return scope['queued_leases'](output,plan,plan_path,mode)

def run(mode,output):
    source=inspect.getsource(original.run)
    changed=routed(source,(("        require(mode=='candidate','Row-only constructor is candidate-only')","        require(mode in ('control','candidate'),'Same current row-only initializer in both arms')"),
        ('    source=route_main_source(inspect.getsource(prior.main));tree=ast.parse(source)',
         '    globals_.update(_layout_reuse_context=layout_context)\n    source=route_main_source(inspect.getsource(prior.main));tree=ast.parse(source)')))
    scope={**vars(original),**globals(),'initializer_only_source':original.initializer_only_source}
    exec(compile(changed,str(ENTRY)+':original_cached6_both_row_initializers','exec'),scope);scope['run'](mode,output)

def main():
    p=argparse.ArgumentParser();p.add_argument('--run',action='store_true');p.add_argument('--plan',type=Path);p.add_argument('--mode',choices=('control','candidate'));p.add_argument('--output',type=Path);a=p.parse_args()
    if not a.run:print('{"default_off":true,"framework_imports":0,"GPU_calls":0}');return
    require(a.plan==AP and a.mode and a.output,'Exact held current layout route');run(a.mode,a.output)

if __name__=='__main__':main()
