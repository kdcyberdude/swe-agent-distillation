"""Held current row-only cached6 update6 observation; source/stdlib until --run."""
import argparse
import ast
from contextlib import contextmanager
from datetime import datetime,timezone
import hashlib
import inspect
import json
import os
from pathlib import Path
import resource
import sys
import time
import sft31_row_only_cached6_isolated_perf_rank_resume_20261009_v1 as basis

HERE,ROOT,require,read,sha,write=basis.HERE,basis.ROOT,basis.require,basis.read,basis.sha,basis.write
STEM='sft31-current-cached6-profile-resume-20261009-'
PREP=HERE/(STEM+'preparation-v2.json')
AP=HERE/(STEM+'admitted-plan-v2.json')
ENTRY=Path(__file__).resolve()
LEGACY=HERE/'sft31_host_layout_critical_profile_resume_20261008_worker_v3.py'
LABEL='sft31_current_cached6_update6_profile_resume_20261009_v2'
UPDATE=6
_HELPERS=None

def routed(source,seams):
    changed=source
    for before,after in seams:
        require(changed.count(before)==1 and after not in changed,'Unique observation seam: '+before[:80])
        changed=changed.replace(before,after,1)
    inverse=changed
    for before,after in reversed(seams):inverse=inverse.replace(after,before,1)
    require(inverse==source,'Whole source byte inverse')
    ast.parse(changed)
    return changed

def function_source(path,name):
    source=Path(path).read_text();node=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name==name)
    start=min([node.lineno,*[d.lineno for d in node.decorator_list]])
    return ''.join(source.splitlines(keepends=True)[start-1:node.end_lineno])

def observation_sources():
    fork=routed(function_source(LEGACY,'fork_source'),(('    source = ORIGINAL_INSTRUMENT(source)\n','    source = source  # Preserve current cached6 cache arithmetic.\n'),))
    before="    clear = '                    _packed_update_clear()\\n'\n    require(source.count(clear) == 1, 'Original packed update clear inverse')\n    return source.replace(clear, '')\n"
    inverse=routed(function_source(LEGACY,'inverse_source'),((before,'    return source  # No mapped-hot7 cache clear was inserted.\n'),))
    install=function_source(LEGACY,'install')
    seams=[('repetition == 1 and rank in range(6)','repetition == 6 and rank in range(6)'),
           ('/update1/','/update6/'),("'repetition':1,","'repetition':6,"),
           ('            properties = dict(static)\n','            properties = dict(static)\n            if cls == "FSDPParamGroup":\n                properties.update(module_fqn=args[0]._module_fqn,training_state=str(args[0]._training_state))\n'),
           ('    return registry\n','    from torch.distributed.fsdp._fully_shard._fsdp_param_group import FSDPParamGroup\n    for name in ("unshard","wait_for_unshard","_backward_prefetch"):\n        wrap(FSDPParamGroup,name,name,"FSDPParamGroup",{})\n    return registry\n')]
    install=routed(install,seams)
    export=routed(function_source(LEGACY,'export'),(("'profile_update':1,","'profile_update':6,"),
        ("        'executed_source_fork_sha256':","        'clock_anchors':registry['clock_anchors'],'boot_id':Path('/proc/sys/kernel/random/boot_id').read_text().strip(),\n        'prefetch_policy_modified':False,'new_CUDA_synchronization_calls':0,\n        'executed_source_fork_sha256':")))
    return dict(fork_source=fork,inverse_source=inverse,install=install,restore=function_source(LEGACY,'restore'),export=export)

def helpers():
    global _HELPERS
    if _HELPERS is None:
        scope=dict(require=require,hashlib=hashlib,Path=Path,time=time,os=os,json=json,contextmanager=contextmanager,
                   prior=basis,ADMITTED=AP,MLP_NAMES=tuple(f'text_model.layers.{i}.mlp' for i in range(60)),
                   ANNOTATION_SELECTOR='Pinned original module/native observers plus read-only FSDP unshard/wait/backward-prefetch; preserve scheduler and streams')
        for name,source in observation_sources().items():exec(compile(source,str(ENTRY)+':'+name,'exec'),scope)
        _HELPERS={name:scope[name] for name in observation_sources()}
        scope['fork_source']=instrument_source
    return _HELPERS

def instrument_source(source):
    current=basis.initializer_only_source(source)
    changed=helpers()['fork_source'](current)
    require(helpers()['inverse_source'](changed)==current,'Entire current row-only training source observation inverse')
    return changed

def clock_anchor():
    a=time.monotonic_ns();real=time.time_ns();b=time.monotonic_ns()
    return dict(monotonic_before_ns=a,realtime_ns=real,monotonic_after_ns=b,
                scope='Shared-host clocks bracketed without CUDA synchronization; trace complete-update bounds remain authoritative')

def install(policy,torch,arithmetic,repetition,rank):
    registry=helpers()['install'](policy,torch,arithmetic,repetition,rank)
    registry['clock_anchors']={'before_profile':clock_anchor()}
    return registry

@contextmanager
def observer_context(registry):
    try:yield
    finally:
        if registry is not None:registry['clock_anchors']['after_profile']=clock_anchor()
        helpers()['restore'](registry)

def export(prof,registry,output,rank):helpers()['export'](prof,registry,output,rank)
def restore(registry):helpers()['restore'](registry)

def route_main_source(source):
    current=basis.route_main_source(source)
    before="    namespace['_row_only_init_policy']=_row_only_init_policy"
    after=before+'\n    namespace.update(_profile_install=_profile_install,_profile_export=_profile_export,_profile_restore=_profile_restore,_profile_observer_context=_profile_observer_context)'
    return routed(current,((before,after),
        ("and '--profile' not in argv and '--capture-attention' not in argv",
         "and argv.count('--profile')==1 and argv.count('--profile-repetition')==1 and argv[argv.index('--profile-repetition')+1]=='6' and '--capture-attention' not in argv"),
        ("TimeoutError('Declared1200s endpoint child')","TimeoutError('Declared900s current cached6 profile child')"),
        ('    signal.alarm(1200)\n','    signal.alarm(900)\n')))

def admission(path):
    require(Path(path).resolve()==AP,'Exact current cached6 profile AP')
    prep,plan=read(PREP),read(path)
    require(set(plan)==set(prep)|{'root_source_admission'} and prep['default_off'] is True and prep['dispatch_allowed'] is False
            and plan['default_off'] is False and plan['dispatch_allowed'] is True,'Explicit root admission of held diagnostic')
    require(all(plan[k]==v for k,v in prep.items() if k not in ('default_off','dispatch_allowed','source_sha256','hold_reason')),'Protected current workload/profile/resources')
    root=plan['root_source_admission'];require(sha(root['path'])==root['sha256'],'Actual root review SHA')
    require(plan['source_sha256']=={**prep['source_sha256'],str(PREP):sha(PREP),root['path']:root['sha256']},'Exact held plus root source closure')
    for name,digest in plan['source_sha256'].items():require(sha(name)==digest,'Pinned current source: '+name)
    original=read(plan['current_candidate_binding']['admitted_plan']['path'])
    extra=['--profile','--profile-repetition','6']
    require(plan['worker_arguments_by_arm']['candidate']==original['worker_arguments_by_arm']['candidate']+extra
            and plan['worker_arguments_by_arm']['control']==plan['worker_arguments_by_arm']['candidate']
            and plan['endpoint_updates']=={'candidate':6,'control':6},'Exact current six updates; only profiler flags added')
    return plan

def queued_leases(output,plan,plan_path,mode):
    original=inspect.getsource(basis.queued_leases)
    require(original.count("str(Path(__file__).resolve())")==1,'Current profile inherits exact ancestor lease route')
    scope={**vars(basis),**globals()}
    exec(compile(original,str(ENTRY)+':original_queued_leases','exec'),scope)
    return scope['queued_leases'](output,plan,plan_path,mode)

def run(output):
    source=inspect.getsource(basis.run)
    before='    source=route_main_source(inspect.getsource(prior.main));tree=ast.parse(source)'
    after='    globals_.update(_profile_install=install,_profile_export=export,_profile_restore=restore,_profile_observer_context=observer_context)\n'+before
    changed=routed(source,((before,after),))
    scope={**vars(basis),**globals(),'initializer_only_source':instrument_source}
    exec(compile(changed,str(ENTRY)+':original_current_rank_route','exec'),scope)
    resource.setrlimit(resource.RLIMIT_FSIZE,(512*2**20,512*2**20))
    scope['run']('candidate',output)

def main():
    p=argparse.ArgumentParser();p.add_argument('--run',action='store_true');p.add_argument('--plan',type=Path);p.add_argument('--mode');p.add_argument('--output',type=Path);a=p.parse_args()
    if not a.run:print('{"default_off":true,"framework_imports":0,"GPU_calls":0}');return
    require(a.plan==AP and a.mode=='candidate' and a.output,'Exact current diagnostic route');run(a.output)

if __name__=='__main__':main()
