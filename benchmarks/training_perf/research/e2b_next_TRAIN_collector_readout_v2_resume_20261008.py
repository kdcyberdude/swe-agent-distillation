"""Prospective source/archive/realq readout for fresh original task7 resident K6."""
import argparse
import json
import math
import os
from pathlib import Path
import resource
import signal
import time
import types

from e2b_next_TRAIN_group_resume_20261008 import TASK,PRESPEC,PRESPEC_SHA,geometry,task_gate,require,sha,policy,SEEDS
import e2b_graph_cycle_resume_pending5_collector_readout_resume_20261008 as admission_basis
HERE=Path(__file__).resolve().parent
WORKER=HERE/'e2b_next_TRAIN_collector_v2_resume_20261008.py'
BASIS_SHA='431763afd994c7a20efb9b0662548ec54104c62daf3094624c10f0e195b1337f'


def read(path):return json.loads(Path(path).read_text())


def admitted(plan):
    # Existing complete metadata/source/resource admission body unchanged; sole executable path global differs.
    require(sha(admission_basis.__file__)==BASIS_SHA,'Original strict collector admission source changed')
    original=admission_basis.admitted
    scope={**original.__globals__,'WORKER':WORKER}
    fn=types.FunctionType(original.__code__,scope,original.__name__,original.__defaults__,original.__closure__)
    fn.__kwdefaults__=original.__kwdefaults__
    return fn(plan)


def assess(plan):
    job,executed,launch,receipt=admitted(plan)
    from e2b_offpolicy_admission_v1 import load
    import e2b_decode_graph_cycle_readout_v2_resume_20261008 as inherited
    import e2b_decode_graph_cycle_admission_resume_20261008 as graph
    import e2b_decode_graph_cycle_resources_v2_resume_20261008 as resources
    directory=job/'worker/cycle';route=resources.route(launch['cores']);packet=read(job/'worker/prepared-packet.json');task_gate(packet)
    require(packet=={**executed['packet'],'source_sha256':executed['source_sha256'],'phase_resource_route':route,
        'gpus':[0],'server_cores':route['actor'],'learner_cores':route['learner'],'collector_cores':route['collector']},'Actual new task/resource packet differs')
    graphics=inherited.inherited.committed_packet(job,graph.normalized(resources.project(packet)))
    roles=inherited.phase_roles(directory,launch,route)
    require(not any(x in ('update','restore','actor1') for x in roles.get('labels',[])),'Collector-only group launched learner/reload')
    controller=read(job/'worker/next-TRAIN-collector-controller.json')
    require(controller['schema']=='e2b_next_TRAIN_resident_K6_collector_controller_v1'
        and controller['worker_sha256']==executed['worker_sha256']==sha(WORKER)
        and controller['plan_sha256']==plan['operation']['admitted_plan']['sha256']
        and controller['task_id']==TASK and controller['planned_indices']==list(range(6))
        and controller['allocated_cores']==launch['cores'] and controller['learner_or_optimizer_admitted'] is False
        and controller['automatic_promotion'] is False and 0<controller['controller_wall_seconds']<=1290,'Actual controller contract differs')
    if not (directory/'full-cycle-parent.json').exists():
        return {'schema':'e2b_next_TRAIN_resident_K6_independent_readout_v1','status':'NO_PARENT_REPORT_FAILURE_RETAINED',
            'operation':plan['operation'],'GPU_receipt':receipt,'controller':controller,'all6_qualified':False,'optimizer_updates':None,'automatic_promotion':False}
    parent=read(directory/'full-cycle-parent.json')
    require(parent['collector_only_schema']=='e2b_next_TRAIN_resident_actor_parent_v1'
        and parent['task_id']==TASK and parent['collector_only'] is True and parent['planned_new_indices']==list(range(6))
        and parent['old_attempts_reused'] is False and parent['one_actor_epoch_expected_for_all6'] is True
        and parent['prespec']=={'path':str(PRESPEC),'sha256':PRESPEC_SHA}
        and parent['fullcycle_or_update_or_quality_qualified'] is False and parent['inherited_fullcycle_metadata_is_lineage_only'] is True
        and parent['phase_resource_policy']==resources.POLICY and parent['phase_resource_route']==route
        and parent['source_sha256']==executed['source_sha256'] and 0<parent['complete_parent_wall_seconds']<=1200
        and parent['peak_process_RSS_bytes']<=56*2**30 and parent['Docker_memory_cap_bytes']==8*2**30,'Actual newgroup/ownership/resource parent differs')
    basis=load(inherited.BASIS,'_next_TRAIN_original_episode_reader');require(sha(inherited.BASIS)==inherited.BASIS_SHA,'Original episode reader changed');basis.sha=sha
    original_episode=basis.episode;graph_calls=[];steps=[]
    def episode(record,runtime,core):
        geometry(record,record['attempt_index'],runtime['identity'],runtime['cycle_id'])
        steps.append(inherited.inherited.step_budget(record,runtime))
        for call in record['density_calls']:
            actual=graph.graph_observation(call)
            committed=inherited.inherited.committed(graph.project_witness(call),runtime['identity'])
            graph_calls.append({'attempt_index':record['attempt_index'],**committed,**actual})
        return original_episode(record,runtime,core)
    basis.episode=episode;code,_=inherited.basis_source(basis);scope={**vars(basis),'_actual_prepared_packet':packet}
    exec(compile(code,str(inherited.BASIS)+':unchanged-collector-resource-routing','exec'),scope)
    semantic=scope['detailed'](job);runtime=read(directory/'runtime-packet.json');task_gate(runtime)
    rows=[]
    for path in sorted(directory.glob('attempt*/e2b-episode.json')):
        record=read(path);summary=geometry(record,record['attempt_index'],runtime['identity'],runtime['cycle_id'])
        rows.append({**summary,'record':{'path':str(path),'sha256':sha(path)},'actor_identity':runtime['identity']})
    require([r['attempt_index'] for r in rows]==list(range(len(rows))) and len(rows)<=6
        and len({r['seed'] for r in rows})==len({r['reset_id'] for r in rows})==len({r['rollout_id'] for r in rows})==len(rows),'Duplicate/foreign/nonprefix real group record')
    complete=parent['status']=='collector_only_pass'
    if complete:
        require(receipt['exit_code']==0 and controller['collection_returned'] is True and controller['status']=='NEW_REAL_K6_COLLECTOR_RETURNED'
            and semantic['owned_cleanup_verified'] is True and roles['labels']==['actor0',*[f'collector{i}' for i in range(6)]]
            and len(rows)==6 and not(directory/'cpu-partition-rejection.json').exists(),'Complete newK6 requires sixrealrecords/oneactor/closed owners')
        group=parent['cycle'];mean=sum(r['reward'] for r in rows)/6;variance=sum((r['reward']-mean)**2 for r in rows)/6
        require(group['schema']=='e2b_next_TRAIN_resident_actor_complete_K6_collection_v1'
            and group['all6_new_reset_attempts']==[{k:r[k] for k in ('attempt_index','seed','rollout_id','reset_id','reward','calls','actions','maximum_full_tokens')} for r in rows]
            and group['rewards']==[r['reward'] for r in rows] and group['population_reward_variance']==variance
            and group['original_zero_variance_skip_required']==(variance==0) and group['genuine_variance_observed']==(variance>0)
            and group['learner_or_export_or_reload_or_restore_called'] is False,'Whole newgroup summary/objective observation differs')
    else:variance=None
    return {'schema':'e2b_next_TRAIN_resident_K6_independent_readout_v1',
        'status':'SIX_NEW_REAL_TRAIN_ATTEMPTS_ONE_ACTUAL_EPOCH_CLOSED' if complete else 'PARTIAL_NEW_TRAIN_GROUP_FAILURE_RETAINED',
        'operation':plan['operation'],'GPU_receipt':receipt,'prespec':{'path':str(PRESPEC),'sha256':PRESPEC_SHA},
        'task_number':7,'task_id':TASK,'CPU_roles':roles,'graphics_epoch_binding':graphics,'original_semantic_readout':semantic,
        'graph_committed_calls':graph_calls,'step_budget_receipts':steps,'actor_identity':runtime['identity'],'common_policy':policy(runtime['identity']),
        'records':rows,'completed_indices':[r['attempt_index'] for r in rows],'pending_indices':list(range(len(rows),6)),
        'actual_real_rewards':[r['reward'] for r in rows],'all6_qualified':complete,'population_reward_variance':variance,
        'original_zero_variance_skip_required':complete and variance==0,'genuine_variance_observed':complete and variance>0,
        'old_task5_records_reused':False,'optimizer_updates':None,'learner8192_guard_unchanged':True,'fresh_restore_verified':False,
        'protocol':packet['optimization_protocol'],'original_onpolicy_failure':'FAILED_UNCHANGED','fullcycle_or_quality_or_controlled_performance_qualified':False,
        'automatic_promotion':False,'energy_scope':'Original measuredactor/collection/cleanup interval included; no learner/reloads/equivalentquality or wholecycle claim.'}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',action='store_true');p.add_argument('--plan',type=Path);p.add_argument('--output',type=Path);a=p.parse_args()
    if not a.run:print('{"dispatch_allowed":false,"GPU_HTTP_framework_calls":0}');return
    require(a.plan and a.output and not a.output.exists(),'Fresh root CPU admission/output required');plan=read(a.plan)
    require(plan['dispatch_admitted'] is True and plan['default_off'] is False and plan['reader_sha256']==sha(__file__)
        and len(os.sched_getaffinity(0))==1,'Exact bounded oneCPU reader admission required')
    for path,digest in plan['source_sha256'].items():require(sha(path)==digest,'Pinned CPU reader source changed')
    began=time.monotonic();signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('NewTRAIN reader110s')));signal.setitimer(signal.ITIMER_REAL,110)
    result=assess(plan);result['CPU']={'wall_seconds':time.monotonic()-began,'affinity':sorted(os.sched_getaffinity(0)),
        'peak_RSS_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,'GPU_HTTP_framework_calls':0}
    require(result['CPU']['wall_seconds']<=110 and result['CPU']['peak_RSS_bytes']<=2*2**30,'Reader resource cap exceeded')
    with a.output.open('x') as f:json.dump(result,f,indent=2,allow_nan=False);f.write('\n')
    signal.setitimer(signal.ITIMER_REAL,0)
if __name__=='__main__':main()
