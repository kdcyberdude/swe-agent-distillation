"""Default-off typed BASE per-attempt epochs; partial groups never enter learner math."""
import argparse
import ast
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import signal
import sys
import time

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
SEEDS=list(range(2026092900,2026092906))
BASE=Path('gemma-4-31b-it-qat-w4a16-ct')
CHECKPOINT='kaggle:google/gemma-4/other/gemma-4-31b-it-qat-w4a16-ct/2'
PREP=HERE/'grpo31-base-epoch-group-resume-20261008-preparation-v1.json'
ADMITTED=HERE/'grpo31-base-epoch-group-resume-20261008-admitted-plan-v2.json'


def require(value,message):
    if not value:raise ValueError(message)


def digest(value):return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def read(path):return json.loads(Path(path).read_text())


def epoch_identity(binding):
    # The complete bindings are retained separately. This key prevents one owner
    # epoch being relabeled as another attempt's fresh service reset.
    for name in ('acting','summary'):
        owner=binding[name]['original_service_owner']
        require(owner['unit'] and owner['invocation_id'] and type(owner['main_pid']) is int and owner['main_pid']>0
            and type(owner['main_start_ticks']) is int and owner['main_start_ticks']>0 and owner['control_group'],
            'Exact actual service PID/start/invocation/cgroup owner epoch required')
    return [[name,binding[name]['original_service_owner']] for name in ('acting','summary')]


def validate_attempt(export,index,policy,instance_id):
    require(export['schema']=='grpo31_archived_BASE_case_CURRENT_export_v1'
        and export['status'] in ('ARCHIVED_BASE_CASE_CURRENT_EXPORTED','ORIGINAL_BASE_CASE_CURRENT_EXPORTED')
        and export['passive_wrappers_restored'] is True and export['same_attempt_counted_once'] is True
        and export['new_optimizer_steps']==0 and all(export[key] is False for key in
            ('K6_admission','optimizer_admission','full_cycle_admission','quality_admission','automatic_promotion')),
        'Only immutable original BASE per-attempt case/CURRENT exports required')
    require(type(index) is int and index in range(6) and export['attempt_index']==index
        and export['seed']==SEEDS[index] and export['instance_id']==instance_id,
        'Original prespecified attempt index/seed/task required')
    binding=export['binding'];episode=export['episode'];calls=export['calls'];cases=episode['all_agent_cases']
    require(export['binding_sha256']==digest(binding) and export['policy']==binding['policy']==policy
        and policy['version']=='base' and policy['checkpoint']==CHECKPOINT
        and episode['policy_checkpoint']==CHECKPOINT,'Explicit immutable same BASE policy, distinct real epochs')
    require(episode['status']=='complete' and episode['rollout_index']==index and episode['seed']==SEEDS[index]
        and type(episode['resolved']) is bool and type(episode['reward']) is int
        and episode['reward']==int(episode['resolved']) and len(cases)==len(calls)==episode['all_agent_calls']>0
        and sum(len(c['generated']) for c in cases)==episode['all_agent_actions']>0,
        'Complete original task and real grader reward/call/action coverage required')
    request_ids=[]
    for i,(case,call) in enumerate(zip(cases,calls,strict=True)):
        v=call['verified'];q=case['server_scores'];p=v['current_native_logprobs'];metrics=v['strict_current_native_vs_behavior']
        require(call['case']==case and call['binding_sha256']==export['binding_sha256']
            and case['episode_segment_index']==i and case['rollout_index']==index and case['seed']==SEEDS[index]
            and case['rollout_id']==episode['rollout_id'] and len(case['generated'])==len(q)==len(p)>0
            and all(type(x) is int and x>=0 for x in case['prompt']+case['generated'])
            and case['action_positions']==list(range(len(case['prompt']),len(case['prompt'])+len(case['generated'])))
            and type(case['resum_segment_index']) is int and case['resum_segment_index']>=0,
            'Original ordered action mask, segments and represented tokens required')
        require(all(type(x) in (float,int) and math.isfinite(x) and x<=0 for x in p+q)
            and v['verified_policy']==policy and metrics['strict_selected_actions_pass'] is True
            and metrics['thresholds_unchanged']==dict(mean_abs=.02,max_abs=.10)
            and v['forced_sampling_logprobs_used_as_current'] is False
            and v['original_behavior_scores_replaced'] is False
            and v['shared_backbone_not_independent_full_policy_forward'] is True
            and v['full_resident_weights_byte_equivalence_claim'] is False,'Unchanged strict earned CURRENT/behavior proof required')
        errors=[abs(a-b) for a,b in zip(p,q,strict=True)]
        require(sum(errors)/len(errors)<=.02 and max(errors)<=.10,'Original mean.02/max.10 density gates remain unchanged')
        # request_ids is the original canonical validator's complete HTTP set,
        # covering ACTING and SUMMARY. It must be retained without duplication.
        require(set(call['http'])=={'path','sha256'} and set(call['capacity'])=={'path','sha256'},
            'Every CURRENT call needs original exact HTTP and same-epoch capacity witnesses')
    request_ids=episode['request_ids']
    require(request_ids and len(request_ids)==len(set(request_ids)) and len(request_ids)>=len(cases)
        and episode['raw_source_sha256'] and episode['grounded_protected_evidence_retained'] is True
        and episode['snapshot_identity'] and episode['grader_version'] and episode['grader_image_id'],
        'All raw calls, protected compaction evidence and original snapshot/grader provenance required')
    return episode,cases,request_ids


def records(group,source):
    # Execute the exact original complete-K6 conversion. Partial groups never
    # call it, never invent missing rows, and never enter an optimizer.
    node=next(n for n in ast.parse(Path(source).read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='records_from_binding')
    ns={'BASE':BASE};exec(compile(ast.Module(body=[node],type_ignores=[]),str(source),'exec'),ns)
    return ns['records_from_binding'](group,group['base_checkpoint_sha256'])


def assemble(exports,spec):
    indices=[e['attempt_index'] for e in exports]
    require(indices==list(range(len(indices))) and 0<len(indices)<=spec['maximum_completed_attempts']<=6,
        'Only contiguous original attempts; duplicates or missing seeds forbidden')
    episodes=[];cases=[];epochs=[];ids=[];currents=[]
    policy=spec['policy']
    for index,export in enumerate(exports):
        episode,original_cases,requests=validate_attempt(export,index,policy,spec['instance_id'])
        identity=epoch_identity(export['binding'])
        require(identity not in epochs,'A closed service epoch may not be rebound or counted twice')
        epochs.append(identity);episodes.append({k:v for k,v in episode.items() if k!='all_agent_cases'})
        for case,call in zip(original_cases,export['calls'],strict=True):
            cases.append(dict(case,segment_index=len(cases),BASE_epoch_sha256=export['binding_sha256']))
            currents.append(dict(segment_index=len(currents),BASE_epoch_sha256=export['binding_sha256'],
                current_native_logprobs=call['verified']['current_native_logprobs'],HTTP=call['http'],capacity=call['capacity'],
                original_verification=call['verified']))
        ids.extend(requests)
    require(len({e['rollout_id'] for e in episodes})==len(episodes) and len(ids)==len(set(ids)),
        'No attempt, action/HTTP request or rollout may be counted twice')
    require(len({tuple(e['snapshot_identity']) for e in episodes})==1
        and len({(e['grader_version'],e['grader_image_id']) for e in episodes})==1,
        'All attempts must retain original identical snapshot and grader identity')
    complete=len(episodes)==6
    group=dict(schema='grpo31_BASE_per_attempt_epoch_group_v1',synthetic=False,partition='train',validation_only=False,
        planned_rollouts=6,instance_id=spec['instance_id'],policy_version='base',checkpoint_id=CHECKPOINT,
        base_checkpoint_sha256=spec['base_checkpoint_sha256'],episodes=episodes,all_agent_cases=cases,
        total_raw_agent_calls=len(cases),total_raw_agent_actions=sum(len(c['generated']) for c in cases),
        per_attempt_epochs=[dict(attempt_index=i,seed=SEEDS[i],binding_sha256=e['binding_sha256'],binding=e['binding'])
            for i,e in enumerate(exports)],per_case_CURRENT=currents,
        status='COMPLETE_K6_BASE_EPOCH_BINDING_ONLY' if complete else 'PARTIAL_BASE_EPOCH_BINDING_ONLY',
        completed_attempts=len(episodes),pending_attempts=6-len(episodes),prespecified_seeds=SEEDS,
        no_fake_common_epoch=True,same_attempt_counted_once=True,optimizer_admission=False,full_cycle_admission=False,
        quality_admission=False,automatic_promotion=False,original_GPU_failure_lineage_preserved=True,
        CURRENT_scope='Original selected-action native head with shared backbone; independent full-policy forward not claimed.')
    group['records']=records(group,spec['original_records_source']['path']) if complete else None
    # A binary real-reward group has nonzero population variance only if mixed.
    # This records the condition, never repairs/relabels rewards or admits math.
    group['genuine_nonzero_reward_variance']=complete and len({e['reward'] for e in episodes})>1
    group['learner_handoff_source_facade_ready']=False
    return group


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',action='store_true');parser.add_argument('--plan',type=Path);parser.add_argument('--output',type=Path);args=parser.parse_args()
    if not args.run:print('{"status":"DEFAULT_OFF","GPU_calls":0,"optimizer_steps":0,"payload_reads":0}');return
    began=time.monotonic();os.sched_setaffinity(0,{36,37});resource.setrlimit(resource.RLIMIT_AS,(2*2**30,2*2**30))
    def alarm(signum,frame):raise TimeoutError('110s partial BASE epoch binder exceeded')
    signal.signal(signal.SIGALRM,alarm);signal.setitimer(signal.ITIMER_REAL,110)
    require(args.plan.resolve()==ADMITTED and args.output.resolve().parent==HERE and not args.output.exists(),'Exact root plan and append-only output required')
    spec=read(args.plan);prepared=read(PREP)
    require(spec['dispatch_admitted'] is True and spec['default_off'] is False
        and set(spec)-set(prepared)=={'root_source_admission'},'Explicit root partial-group admission required')
    for key,value in prepared.items():
        if key not in ('dispatch_admitted','default_off','source_sha256','exports'):require(spec[key]==value,'Protected partial prespec changed')
    require(prepared['exports']==[] and 1<=len(spec['exports'])<=spec['maximum_completed_attempts']==2,
        'Only earned first-attempt export then explicitly admitted seed1 partial handoff')
    require(spec['source_sha256']=={**prepared['source_sha256'],str(PREP):sha(PREP),
        spec['root_source_admission']['path']:spec['root_source_admission']['sha256']},'Exact admitted binder closure required')
    for path,value in spec['source_sha256'].items():require(sha(path)==value,'Frozen binder source changed')
    exports=[]
    for index,item in enumerate(spec['exports']):
        require(set(item)=={'path','sha256','source_admission'} and sha(item['path'])==item['sha256'], 'Root-pinned export required')
        receipt=item['source_admission'];require(set(receipt)=={'path','sha256'} and sha(receipt['path'])==receipt['sha256'], 'Exact root export admission required')
        value=read(item['path'])
        for path,hash_value in value['source_sha256'].items():require(sha(path)==hash_value,'Original exported source changed')
        for path,hash_value in value['episode']['raw_source_sha256'].items():require(sha(path)==hash_value,'Original raw capture changed')
        for call in value['calls']:
            for kind in ('http','capacity'):
                require(sha(call[kind]['path'])==call[kind]['sha256'],'Per-call original epoch witness changed')
        exports.append(value)
    result=assemble(exports,spec);result['export_bindings']=spec['exports'];result['plan_sha256']=sha(args.plan)
    require(not any(n in sys.modules for n in ('torch','numpy','vllm','transformers','triton')),'Binder must remain stdlib-only')
    result['CPU_resources']=dict(affinity=sorted(os.sched_getaffinity(0)),wall_seconds=time.monotonic()-began,
        peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,GPU_calls=0,optimizer_steps=0,framework_imports=0)
    require(result['CPU_resources']['wall_seconds']<=110 and result['CPU_resources']['peak_RSS_bytes']<=2*2**30,'Binder resource limit exceeded')
    with args.output.open('x') as f:json.dump(result,f,indent=2,allow_nan=False);f.write('\n')
    print(json.dumps({key:result[key] for key in ('status','completed_attempts','pending_attempts','optimizer_admission')}))


if __name__=='__main__':main()
