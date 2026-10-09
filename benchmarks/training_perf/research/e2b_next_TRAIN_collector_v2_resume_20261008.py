"""Default-off fresh task7 K6 under one original resident graph actor; no learner."""
import argparse
import ast
import copy
import json
import math
import os
from pathlib import Path
import signal
import sys
import time
import types

from e2b_next_TRAIN_group_resume_20261008 import TASK,PRESPEC,PRESPEC_SHA,geometry,task_gate,require,sha,SEEDS
HERE=Path(__file__).resolve().parent
EPISODE=HERE/'e2b_next_TRAIN_episode_resume_20261008.py'
ORIGINAL=HERE/'e2b_decode_graph_cycle_worker_v2_resume_20261008.py'
ORIGINAL_SHA='d5d3d712d0f0f36533e32b4be1bc14c56eb0c7dbe19612fb4c42e04287310c94'


def replace(code,before,after):
    require(code.count(before)==1,'Unique task/source seam changed: '+before)
    return code.replace(before,after)


def admission_terminal(runtime):
    # The private lifecycle executes its own admission namespace; imported modules are not that namespace.
    fn=runtime.admission
    for name in ('previous','original_admission','original_admission','original',
                 'original_admission','original_admission','original_admission'):
        cells=dict(zip(fn.__code__.co_freevars,fn.__closure__ or ()))
        require(name in cells and isinstance(cells[name].cell_contents,types.FunctionType),
                'Exact original recursive admission route changed: '+name)
        fn=cells[name].cell_contents
    require(fn.__name__=='<lambda>' and fn.__code__.co_freevars==('namespace',),
            'Original terminal admission namespace route changed')
    namespace=fn.__globals__;terminal=namespace['admission']
    require(namespace['__name__']=='_e2b_offpolicy_parent_v3'
            and Path(namespace['__file__'])==HERE/'e2b_offpolicy_parent_eight_request_resume_20261008.py'
            and terminal.__globals__ is namespace and terminal.__code__.co_freevars==(),
            'Original private terminal source namespace differs')
    return namespace


def code_identity(code):
    constants=tuple(code_identity(x) if isinstance(x,types.CodeType) else x for x in code.co_consts)
    return (code.co_code,constants,code.co_names,code.co_varnames,code.co_freevars,code.co_cellvars,
            code.co_argcount,code.co_posonlyargcount,code.co_kwonlyargcount,code.co_flags,code.co_exceptiontable)


def bind_parent_task(runtime):
    import e2b_offpolicy_parent_v2 as basis
    namespace=admission_terminal(runtime)
    original=basis.module_source()
    require(original.count('e2b_prospective_offpolicy_parent_v2')==2,'Original private version source changed')
    original=original.replace('e2b_prospective_offpolicy_parent_v2','e2b_prospective_offpolicy_parent_v3')
    def admission_code(source):
        module=compile(source,__file__+':original-private-admission-source','exec')
        found=[x for x in module.co_consts if isinstance(x,types.CodeType) and x.co_name=='admission']
        require(len(found)==1,'Unique original admission code changed')
        return found[0]
    terminal=namespace['admission']
    require(code_identity(admission_code(original))==code_identity(terminal.__code__),
            'Actual terminal admission no longer equals pinned original source')
    changed=replace(original,"packet['task_id']=='fastapi_14301'","packet['task_id']==_next_task")
    namespace['_next_task']=TASK
    # Same private globals retain every source/head/actor/protocol/resource check; one task literal changes.
    fn=types.FunctionType(admission_code(changed),namespace,terminal.__name__,terminal.__defaults__,terminal.__closure__)
    fn.__kwdefaults__=terminal.__kwdefaults__;namespace['admission']=fn
    return runtime


def resource_task_collector(original,packet):
    import e2b_decode_graph_cycle_resources_v2_resume_20261008 as resources
    resources.collector(original,packet)
    source=HERE/'e2b_public_episode_worker_v1.py'
    code=resources.extract(source.read_text(),'admission')
    code=replace(code,"packet['collector_cores'] == [12, 13]","packet['collector_cores'] == packet['phase_resource_route']['collector']")
    code=replace(code,"packet['task_id'] == 'fastapi_14301'","packet['task_id'] == _next_task")
    scope=vars(original);scope['_next_task']=TASK
    original.admission=resources.function(code,scope,'original collector admission task7-only')
    return original


def collector_run(packet,attempt,output):
    import e2b_eight_step_collector_v2_resume_20261008 as eight
    import e2b_decode_graph_cycle_resources_v2_resume_20261008 as resources
    from e2b_chat_capture_eight_request_resume_20261008 import binding,install_capture
    task_gate(packet)
    require(packet['rollout_budget']==eight.BUDGET and packet['chat_capture_policy']==binding(),
            'Original eight-step/eight-request budget/source required')
    require(packet['source_sha256'].get(str(EPISODE))==sha(EPISODE)
            and packet['source_sha256'].get(str(Path(__file__).resolve()))==sha(__file__),'Actual new task route source missing')
    code=eight.collector_source()
    code=replace(code,'    install_capture(original, packet, output)\n',
                 '    install_capture(original, packet, output)\n    resource_task_collector(original, packet)\n')
    scope={**vars(eight.basis),'EPISODE':EPISODE,'EPISODE_SHA':sha(EPISODE),
        'episode_source':eight.episode_source,'STEP_BUDGET_SOURCE':Path(eight.__file__),
        'CHAT_CAPTURE_SOURCE':Path(binding()['module']),
        'CHAT_CAPTURE_ROUTE':Path(output).parent/(Path(output).name+'-capture-route.json'),
        'install_capture':install_capture,'resource_task_collector':resource_task_collector,
        '__file__':str(Path(__file__).resolve())}
    exec(compile(code,__file__+':unchanged-context-step-budget-task7-source','exec'),scope)
    return scope['collector_run'](packet,attempt,output)


def prepared():
    require(sha(ORIGINAL)==ORIGINAL_SHA,'Original executed graph/resource route changed')
    import e2b_decode_graph_cycle_worker_v2_resume_20261008 as original
    import e2b_decode_graph_cycle_resources_v2_resume_20261008 as resources
    from e2b_offpolicy_parent_v1 import lifecycle_source
    runtime=bind_parent_task(original.prepared());scope=runtime.main.__globals__;scope['__file__']=str(Path(__file__).resolve())
    scope['_offpolicy_collect']=collector_run
    # Docker intent still requires exact current collector PID/ownednonce; bind only the new verify task suffix.
    raw=lifecycle_source();code=resources.extract(raw,'docker_intent')
    code=replace(code,"'--cpuset-cpus=12,13'","'--cpuset-cpus=' + _collector_cpuset")
    code=replace(code,"+'-fastapi_14301'","+'-fastapi_13786'")
    exec(compile(code,__file__+':same-owned-Docker task suffix','exec'),scope)
    code=resources.extract(raw,'_collect','Parent')
    code=replace(code,'str(PYTHON)','str(COLLECTOR_PYTHON)')
    code=replace(code,'[12, 13]',"self.packet['collector_cores']")
    code=replace(code,"learner.preflight(self.packet, {'actor_identity': identity, 'cycle_id': cycle_id, 'rollouts': [record]})",
                 '_next_geometry(record, index, identity, cycle_id)')
    scope['_next_geometry']=geometry;runtime.Parent._collect=resources.function(code,scope,'collector-only unchanged full geometry')
    run=runtime.Parent.run
    require(run.__code__.co_consts.count('full_cycle_pass')==1,'Original success constant changed')
    constants=tuple('collector_only_pass' if x=='full_cycle_pass' else x for x in run.__code__.co_consts)
    rebuilt=types.FunctionType(run.__code__.replace(co_consts=constants),run.__globals__,run.__name__,run.__defaults__,run.__closure__)
    rebuilt.__kwdefaults__=copy.copy(run.__kwdefaults__);runtime.Parent.run=rebuilt
    original_core=scope['learner'].core

    def collectors(*,collect_attempt,identity,cycle_id,learn_export,actor_reload,fresh_learner_reload):
        require(cycle_id.startswith('E2BTRAIN7_') and identity['snapshot_sha256']==
                json.loads(EPISODE.with_name('e2b-next-TRAIN-group-resume-20261008-snapshot-reset-evidence-v1.json').read_text())['snapshot']['sha256'],
                'Newtask logical group/snapshot cannot reuse archived task5 records')
        summaries=[]
        for index in range(6):
            record=collect_attempt(index,identity,cycle_id)
            summaries.append(geometry(record,index,identity,cycle_id))
        require(len({x['reset_id'] for x in summaries})==len({x['rollout_id'] for x in summaries})==6,
                'All six independently reset attempts must occur once')
        rewards=[x['reward'] for x in summaries];mean=sum(rewards)/6
        variance=sum((x-mean)**2 for x in rewards)/6
        return {'schema':'e2b_next_TRAIN_resident_actor_complete_K6_collection_v1',
            'task_id':TASK,'prespec':{'path':str(PRESPEC),'sha256':PRESPEC_SHA},'actor_identity':identity,
            'logical_cycle_id':cycle_id,'all6_new_reset_attempts':summaries,'rewards':rewards,
            'population_reward_variance':variance,'original_zero_variance_skip_required':variance==0,
            'genuine_variance_observed':variance>0,'new_tool_attempts':6,'optimizer_steps':None,
            'learner_or_export_or_reload_or_restore_called':False,'all6_source_density_requires_independent_readout':True,
            'fullcycle_or_update_or_quality_qualified':False}

    def core():
        api=original_core();result=types.SimpleNamespace(**vars(api));result.full_cycle=collectors;return result
    scope['learner'].core=core
    previous=scope['_offpolicy_parent_write']
    def writer(path,value):
        previous(path,{**value,'collector_only_schema':'e2b_next_TRAIN_resident_actor_parent_v1',
            'task_id':TASK,'collector_only':True,'planned_new_indices':list(range(6)),
            'old_attempts_reused':False,'prespec':{'path':str(PRESPEC),'sha256':PRESPEC_SHA},
            'one_actor_epoch_expected_for_all6':True,'fullcycle_or_update_or_quality_qualified':False,
            'inherited_fullcycle_metadata_is_lineage_only':True})
    scope['_offpolicy_parent_write']=writer
    def forbidden(*args,**kwargs):raise ValueError('Collector-only new group cannot launch learner/export/reloads')
    for name in ('learn','learner_phase','_learner_phase','reload_actor','_reload_actor'):setattr(runtime.Parent,name,forbidden)
    runtime.next_collectors=collectors
    return runtime


def write(path,x):
    with path.open('x') as f:json.dump(x,f,indent=2,allow_nan=False);f.write('\n')


def main():
    if '--collector' in sys.argv[1:]:
        runtime=prepared()
        import e2b_decode_graph_cycle_resources_v2_resume_20261008 as resources
        packet=json.loads(Path(sys.argv[sys.argv.index('--packet')+1]).read_text());task_gate(packet)
        resources.project(packet);runtime.main.__globals__['_collector_cpuset']=','.join(map(str,packet['collector_cores']))
        runtime.main();return
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',action='store_true');p.add_argument('--plan',type=Path);p.add_argument('--output',type=Path);a=p.parse_args()
    if not a.run:print('{"status":"DEFAULT_OFF","GPU_HTTP_Docker_framework_calls":0}');return
    require(a.plan and a.output and not a.output.exists(),'Fresh root-admitted plan/output required')
    plan=json.loads(a.plan.read_text())
    require(plan['schema']=='e2b_next_TRAIN_resident_K6_collector_preparation_v1'
            and plan['dispatch_admitted'] is True and plan['default_off'] is False
            and plan['worker_sha256']==sha(__file__) and len(os.sched_getaffinity(0))==5,'Exact fiveCPU/rootsource collector admission required')
    for path,digest in plan['source_sha256'].items():require(sha(path)==digest,'Pinned source changed:'+path)
    packet=copy.deepcopy(plan['packet']);task_gate(packet)
    import e2b_decode_graph_cycle_resources_v2_resume_20261008 as resources
    require(packet['phase_resource_policy']==resources.POLICY,'Original GPU0/phase resource policy changed')
    route=resources.route(os.sched_getaffinity(0));packet.update(source_sha256=plan['source_sha256'],phase_resource_route=route,
        gpus=[0],server_cores=route['actor'],learner_cores=route['learner'],collector_cores=route['collector'])
    a.output.mkdir();write(a.output/'executed-plan.json',plan);write(a.output/'prepared-packet.json',packet)
    began=time.monotonic();signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('Original collector1290s controller')));signal.setitimer(signal.ITIMER_REAL,1290)
    result={'schema':'e2b_next_TRAIN_resident_K6_collector_controller_v1','status':'NEW_REAL_GROUP_FAILURE_RETAINED',
        'worker_sha256':sha(__file__),'plan_sha256':sha(a.plan),'allocated_cores':sorted(os.sched_getaffinity(0)),
        'task_id':TASK,'planned_indices':list(range(6)),'learner_or_optimizer_admitted':False,'automatic_promotion':False}
    try:
        runtime=prepared();parent=runtime.Parent(packet,a.output/'cycle');result['collection_returned']=parent.run()
        if result['collection_returned']:result['status']='NEW_REAL_K6_COLLECTOR_RETURNED'
    except BaseException as e:result['error']=type(e).__name__+': '+str(e)
    finally:
        result['controller_wall_seconds']=time.monotonic()-began;write(a.output/'next-TRAIN-collector-controller.json',result);signal.setitimer(signal.ITIMER_REAL,0)
    raise SystemExit(0 if result.get('collection_returned') else 1)

if __name__=='__main__':main()
