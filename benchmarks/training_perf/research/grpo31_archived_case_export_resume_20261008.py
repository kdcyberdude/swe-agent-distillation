"""Default-off immutable case/CURRENT export of one earned archived BASE attempt."""
import argparse
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import resource
import signal
import sys
import time

HERE=Path(__file__).resolve().parent
PREP=HERE/'grpo31-archived-case-export-resume-20261008-preparation-v1.json'
ADMITTED=HERE/'grpo31-archived-case-export-resume-20261008-admitted-plan-v2.json'
FORBIDDEN=('torch','numpy','vllm','transformers','triton','litellm','minisweagent')


def require(value,message):
    if not value:raise ValueError(message)


def read(path):return json.loads(Path(path).read_text())


def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def digest(value):return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def pin(spec):
    require(set(spec)=={'path','sha256'} and sha(spec['path'])==spec['sha256'],'Pinned artifact changed')


def admission(actual,prepared,path):
    require(Path(path).resolve()==ADMITTED and actual['dispatch_admitted'] is True
        and actual['default_off'] is False,'Exact explicit root CPU admission required')
    require(set(actual)-set(prepared)=={'root_source_admission'},'Only root source admission may be appended')
    for key,value in prepared.items():
        if key not in ('dispatch_admitted','default_off','source_sha256'):require(actual[key]==value,'Protected export preparation changed: '+key)
    require(actual['source_sha256']=={**prepared['source_sha256'],str(PREP):sha(PREP),
        actual['root_source_admission']['path']:actual['root_source_admission']['sha256']},'Exact admitted source closure required')
    pin(actual['root_source_admission'])
    for path,value in actual['source_sha256'].items():require(sha(path)==value,'Frozen export source changed: '+path)


def observe(recovery,authority,spec,output):
    """Call original bodies once; wrappers return the very same original objects."""
    original_episode=recovery.recover_episode;original_verify=authority.verify_call
    episodes=[];calls=[]
    def episode(*args,**kwargs):
        value=original_episode(*args,**kwargs);episodes.append(value);return value
    def verify(binding,case,http_spec,capacity_spec=None):
        value=original_verify(binding,case,http_spec,capacity_spec)
        calls.append(dict(case=case,binding_sha256=digest(binding),http=http_spec,
            capacity=capacity_spec,verified=value));return value
    try:
        recovery.recover_episode=episode;authority.verify_call=verify
        result=recovery.run(spec,output)
    finally:
        recovery.recover_episode=original_episode;authority.verify_call=original_verify
    require(recovery.recover_episode is original_episode and authority.verify_call is original_verify,
        'Original recovery and authority methods must be restored')
    require(len(episodes)==1,'Exactly one original canonical episode validation required')
    return result,episodes[0],calls


def validate_capture(result,episode,calls,expected):
    require(result['status']=='ARCHIVED_ONE_ATTEMPT_POSTCOLLECTION_AND_ACTING_NATIVE_DENSITY_RECOVERED'
        and result['original_GPU_completion_promoted'] is False and result['same_attempt_counted_once'] is True
        and result['offline_archived_epoch'] is True and result['new_HTTP_requests']==result['new_rollouts']==result['new_optimizer_steps']==0,
        'Only original archived recovered attempt; no new task or GPU promotion')
    require(episode['status']=='complete' and episode['rollout_index']==expected['attempt_index']
        and episode['seed']==result['seed']==expected['seed'] and type(episode['resolved']) is bool
        and episode['reward']==int(episode['resolved'])==result['reward'],'Original attempt/real grader reward changed')
    binding=result['binding'];policy=binding['policy']
    require(policy==expected['policy'] and policy['version']=='base' and episode['policy_checkpoint']==policy['checkpoint'],
        'Exact original BASE policy and checkpoint required')
    cases=episode['all_agent_cases']
    require(len(cases)==len(calls)==episode['all_agent_calls']==result['all_agent_calls']==expected['calls']
        and sum(len(c['generated']) for c in cases)==episode['all_agent_actions']==result['all_agent_actions']==expected['actions'],
        'Every original call/action must be exported once')
    require(result['original_thresholds']==dict(mean_abs=.02,max_abs=.10) and result['summary_calls']==0
        and result['summary_density_qualified'] is False,'Original density threshold and zero-summary scope required')
    errors=[]
    for i,(case,call,metrics) in enumerate(zip(cases,calls,result['all_call_density_metrics'],strict=True)):
        require(call['case']==case and call['binding_sha256']==digest(binding) and metrics['call_index']==i,
            'Case/current proof must bind original call order and exact owner epoch')
        require(case['episode_segment_index']==i and case['rollout_index']==episode['rollout_index']
            and case['seed']==episode['seed'] and case['rollout_id']==episode['rollout_id']
            and case['action_positions']==list(range(len(case['prompt']),len(case['prompt'])+len(case['generated'])))
            and case['generated'] and all(type(x) is int and x>=0 for x in case['prompt']+case['generated']),
            'Original action/token/mask/reset correspondence changed')
        v=call['verified'];p=v['current_native_logprobs'];q=case['server_scores']
        require(len(p)==len(q)==len(case['generated'])==metrics['actions'] and all(type(x) in (int,float)
            and math.isfinite(x) and x<=0 for x in p+q),'Complete finite unmodified native CURRENT and behavior required')
        require(v['verified_policy']==policy and v['strict_current_native_vs_behavior']==metrics['metrics']
            and v['native_terminal']==metrics['native_terminal'] and v['allPP1_policy_receipts']==metrics['allPP1_policy_receipts']
            and v['strict_current_native_vs_behavior']['strict_selected_actions_pass'] is True
            and v['strict_current_native_vs_behavior']['thresholds_unchanged']==dict(mean_abs=.02,max_abs=.10)
            and v['shared_backbone_not_independent_full_policy_forward'] is True
            and v['full_resident_weights_byte_equivalence_claim'] is False
            and v['forced_sampling_logprobs_used_as_current'] is False
            and v['original_behavior_scores_replaced'] is False,'Original earned all-action native density gates required')
        errors.extend(abs(a-b) for a,b in zip(p,q,strict=True))
    require(sum(errors)/len(errors)==result['native_head_mean_abs'] and max(errors)==result['native_head_max_abs'],
        'New exported values must reproduce earned density summaries exactly')
    return binding


def run(spec,output):
    for key in ('canonical_recovery','canonical_plan','earned_result','authority'):pin(spec[key])
    sys.path.insert(0,str(HERE))
    recovery=importlib.import_module(Path(spec['canonical_recovery']['path']).stem)
    authority=importlib.import_module(Path(spec['authority']['path']).stem)
    require(Path(recovery.__file__).resolve()==Path(spec['canonical_recovery']['path']).resolve()
        and Path(authority.__file__).resolve()==Path(spec['authority']['path']).resolve(),'Exact canonical modules required')
    earned=read(spec['earned_result']['path']);canonical=read(spec['canonical_plan']['path'])
    canonical['__admitted_plan_path']=spec['canonical_plan']['path']
    result,episode,calls=observe(recovery,authority,canonical,output.with_name(output.stem+'-canonical.json'))
    binding=validate_capture(result,episode,calls,spec['expected'])
    for key in ('binding','all_agent_calls','all_agent_actions','seed','resolved','reward','native_head_mean_abs','native_head_max_abs','all_call_density_metrics'):
        require(result[key]==earned[key],'Unchanged canonical loop must reproduce original earned report: '+key)
    del earned
    return dict(schema='grpo31_archived_BASE_case_CURRENT_export_v1',status='ARCHIVED_BASE_CASE_CURRENT_EXPORTED',
        attempt_index=episode['rollout_index'],seed=episode['seed'],instance_id=spec['instance_id'],policy=binding['policy'],
        binding=binding,binding_sha256=digest(binding),episode=episode,calls=calls,canonical_recovery_result=result,
        earned_result=spec['earned_result'],canonical_plan=spec['canonical_plan'],canonical_recovery=spec['canonical_recovery'],
        authority=spec['authority'],source_sha256=spec['source_sha256'],plan_sha256=sha(spec['__admitted_plan_path']),
        same_attempt_counted_once=True,original_GPU_receipt_status='FAILED_RETAINED',original_GPU_completion_promoted=False,
        new_HTTP_requests=0,new_rollouts=0,new_optimizer_steps=0,summary_density_qualified=False,
        K6_admission=False,optimizer_admission=False,full_cycle_admission=False,quality_admission=False,
        automatic_promotion=False,passive_wrappers_restored=True,
        density_scope='Unchanged shared-backbone CURRENT-native selected-action head proof; not independent full-policy forward.',
        scope='One original closed BASE epoch attempt exported once for declared per-attempt epoch bridge. No fabricated common epoch.')


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',action='store_true');parser.add_argument('--plan',type=Path);parser.add_argument('--output',type=Path);args=parser.parse_args()
    if not args.run:print('{"status":"DEFAULT_OFF","GPU_calls":0,"service_calls":0,"framework_imports":0,"payload_reads":0}');return
    began=time.monotonic();os.sched_setaffinity(0,{36,37});resource.setrlimit(resource.RLIMIT_AS,(2*2**30,2*2**30))
    def alarm(signum,frame):raise TimeoutError('Bounded110s case/CURRENT CPU export exceeded')
    signal.signal(signal.SIGALRM,alarm);signal.setitimer(signal.ITIMER_REAL,110)
    require(args.plan and args.output and args.output.resolve().parent==HERE and not args.output.exists(),'Append-only research output required')
    spec=read(args.plan);admission(spec,read(PREP),args.plan);spec['__admitted_plan_path']=str(args.plan.resolve())
    result=run(spec,args.output)
    require(not any(n in sys.modules for n in FORBIDDEN),'Export must remain stdlib-only')
    result['CPU_resources']=dict(affinity=sorted(os.sched_getaffinity(0)),wall_seconds=time.monotonic()-began,
        peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,GPU_calls=0,service_calls=0,framework_imports=0)
    require(result['CPU_resources']['wall_seconds']<=110 and result['CPU_resources']['peak_RSS_bytes']<=2*2**30,'CPU export cap exceeded')
    with args.output.open('x') as f:json.dump(result,f,indent=2,allow_nan=False);f.write('\n')
    print(json.dumps(dict(status=result['status'],calls=len(result['calls']),actions=result['episode']['all_agent_actions'],optimizer_admission=False)))


if __name__=='__main__':main()
