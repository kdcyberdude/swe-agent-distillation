"""Tiny synthetic wrapper/export/binder proof; never reads actual episode captures."""
import ast
import copy
from datetime import datetime,timezone
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import resource
import sys
import tempfile
import time
from types import SimpleNamespace

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
CHECKS=[]


def load(name):
    path=HERE/(name+'_resume_20261008.py');spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module


def check(name,value):
    if not value:raise AssertionError(name)
    CHECKS.append(dict(name=name,PASS=True))


def reject(name,fn):
    try:fn()
    except (ValueError,KeyError,TypeError):check(name,True)
    else:raise AssertionError('Expected rejection: '+name)


def fixture(index=0,reward=1):
    policy=dict(version='base',alias='gemma-4-31b-it-qat-w4a16-ct',checkpoint=GROUP.CHECKPOINT)
    owner=lambda name:dict(unit=name+str(index),invocation_id=name+str(index),main_pid=100+index,
        main_start_ticks=1000+index,control_group='/test/'+name+str(index))
    binding=dict(policy=policy,acting=dict(original_service_owner=owner('acting')),
        summary=dict(original_service_owner=owner('summary')))
    case=dict(episode_segment_index=0,rollout_index=index,seed=GROUP.SEEDS[index],rollout_id='toy'+str(index),
        resum_segment_index=0,prompt=[1,2],generated=[3,4],server_scores=[-1.,-2.],action_positions=[2,3],native_join={'toy':True})
    v=dict(current_native_logprobs=[-1.,-2.],verified_policy=policy,
        strict_current_native_vs_behavior=dict(strict_selected_actions_pass=True,thresholds_unchanged=dict(mean_abs=.02,max_abs=.10)),
        native_terminal=dict(terminal='toy'),allPP1_policy_receipts=[dict(toy=True)],
        shared_backbone_not_independent_full_policy_forward=True,full_resident_weights_byte_equivalence_claim=False,
        forced_sampling_logprobs_used_as_current=False,original_behavior_scores_replaced=False)
    episode=dict(status='complete',rollout_index=index,seed=GROUP.SEEDS[index],rollout_id=case['rollout_id'],
        resolved=bool(reward),reward=reward,all_agent_calls=1,all_agent_actions=2,policy_checkpoint=policy['checkpoint'],
        all_agent_cases=[case],request_ids=['request'+str(index)],snapshot_identity=['head','commit'],
        grader_version='grader',grader_image_id='image',grounded_protected_evidence_retained=True,
        raw_source_sha256={'toy-source':'toy'},actual_compactions=0)
    calls=[dict(case=case,binding_sha256=EXPORT.digest(binding),http=dict(path='toyhttp',sha256='toysha'),
        capacity=dict(path='toycapacity',sha256='toysha'),verified=v)]
    result=dict(status='ARCHIVED_ONE_ATTEMPT_POSTCOLLECTION_AND_ACTING_NATIVE_DENSITY_RECOVERED',
        original_GPU_completion_promoted=False,same_attempt_counted_once=True,offline_archived_epoch=True,
        new_HTTP_requests=0,new_rollouts=0,new_optimizer_steps=0,seed=episode['seed'],reward=reward,binding=binding,
        all_agent_calls=1,all_agent_actions=2,original_thresholds=dict(mean_abs=.02,max_abs=.10),summary_calls=0,
        summary_density_qualified=False,native_head_mean_abs=0.,native_head_max_abs=0.,
        all_call_density_metrics=[dict(call_index=0,actions=2,metrics=v['strict_current_native_vs_behavior'],
            native_terminal=v['native_terminal'],allPP1_policy_receipts=v['allPP1_policy_receipts'])])
    export=dict(schema='grpo31_archived_BASE_case_CURRENT_export_v1',status='ARCHIVED_BASE_CASE_CURRENT_EXPORTED',
        attempt_index=index,seed=episode['seed'],instance_id='toy-task',policy=policy,binding=binding,
        binding_sha256=EXPORT.digest(binding),episode=episode,calls=calls,passive_wrappers_restored=True,
        same_attempt_counted_once=True,new_optimizer_steps=0,K6_admission=False,optimizer_admission=False,
        full_cycle_admission=False,quality_admission=False,automatic_promotion=False)
    expected=dict(attempt_index=index,seed=episode['seed'],policy=policy,calls=1,actions=2)
    return result,episode,calls,export,expected


def main():
    global EXPORT,GROUP
    began=time.monotonic();os.sched_setaffinity(0,{36,37});resource.setrlimit(resource.RLIMIT_AS,(2*2**30,2*2**30))
    EXPORT=load('grpo31_archived_case_export');GROUP=load('grpo31_base_epoch_group')
    result,episode,calls,export,expected=fixture()
    check('complete tiny original case/current export',EXPORT.validate_capture(result,episode,calls,expected)==result['binding'])
    original_episode=lambda *a,**k:episode
    original_verify=lambda *a,**k:calls[0]['verified']
    recovery=SimpleNamespace(recover_episode=original_episode);authority=SimpleNamespace(verify_call=original_verify)
    def run(spec,output):
        check('passive episode identity',recovery.recover_episode(None,None,None,None) is episode)
        check('passive verify identity',authority.verify_call(result['binding'],episode['all_agent_cases'][0],calls[0]['http'],calls[0]['capacity']) is calls[0]['verified'])
        return result
    recovery.run=run
    captured=EXPORT.observe(recovery,authority,{},Path('unused'))
    check('passive exact result identity',captured[0] is result and captured[1] is episode)
    check('passive methods restored',recovery.recover_episode is original_episode and authority.verify_call is original_verify)
    recovery.run=lambda *args:(_ for _ in ()).throw(ValueError('toy failure'))
    reject('original failure propagates',lambda:EXPORT.observe(recovery,authority,{},Path('unused')))
    check('failure restores both methods',recovery.recover_episode is original_episode and authority.verify_call is original_verify)
    for name,mutate in [
        ('missing current',lambda r,e,c:c[0]['verified'].__setitem__('current_native_logprobs',[])),
        ('nonfinite CURRENT',lambda r,e,c:c[0]['verified'].__setitem__('current_native_logprobs',[float('nan'),-2.])),
        ('replaced behavior',lambda r,e,c:c[0]['verified'].__setitem__('original_behavior_scores_replaced',True)),
        ('changed mask',lambda r,e,c:e['all_agent_cases'][0].__setitem__('action_positions',[0,3])),
        ('changed owner epoch',lambda r,e,c:c[0].__setitem__('binding_sha256','foreign')),
        ('wrong native summary',lambda r,e,c:r.__setitem__('native_head_max_abs',.1)),
        ('original GPU promoted',lambda r,e,c:r.__setitem__('original_GPU_completion_promoted',True)),
        ('reward relabeled',lambda r,e,c:e.__setitem__('reward',0)),
        ('wrong policy',lambda r,e,c:r['binding']['policy'].__setitem__('version','updated')),
    ]:
        r,e,c,_,x=copy.deepcopy(fixture());mutate(r,e,c);reject(name,lambda:EXPORT.validate_capture(r,e,c,x))
    source=ROOT/'grpo_workstation_lab/adapters/resum_grpo_training_v1.py'
    spec=dict(maximum_completed_attempts=2,policy=export['policy'],instance_id='toy-task',base_checkpoint_sha256='1'*64,
        original_records_source=dict(path=str(source),sha256=EXPORT.sha(source)))
    group=GROUP.assemble([export],spec)
    check('one partial attempt no records/optimizer',group['pending_attempts']==5 and group['records'] is None and group['optimizer_admission'] is False)
    second=fixture(1,0)[3];group=GROUP.assemble([export,second],spec)
    check('two actual distinct epochs retained',len(group['per_attempt_epochs'])==2 and group['no_fake_common_epoch'] is True)
    check('partial mixed rewards not K6 variance',group['genuine_nonzero_reward_variance'] is False and group['records'] is None)
    for name,values in [('duplicate attempt',[export,export]),('missing attempt',[export,fixture(2)[3]]),('more than partial2',[export,second,fixture(2)[3]])]:
        reject(name,lambda:GROUP.assemble(values,spec))
    for name,mutate in [
        ('wrong prescribed seed',lambda e:e.__setitem__('seed',0)),
        ('wrong task',lambda e:e.__setitem__('instance_id','other')),
        ('duplicate original request',lambda e:e['episode'].__setitem__('request_ids',['request0'])),
        ('changed grader',lambda e:e['episode'].__setitem__('grader_image_id','other')),
        ('changed snapshot',lambda e:e['episode'].__setitem__('snapshot_identity',['other','commit'])),
        ('missing PID identity',lambda e:e['binding']['acting']['original_service_owner'].pop('main_start_ticks')),
        ('foreign CURRENT policy',lambda e:e['calls'][0]['verified'].__setitem__('verified_policy',dict(e['policy'],version='updated'))),
        ('call discarded',lambda e:e['episode'].__setitem__('all_agent_calls',2)),
        ('action discarded',lambda e:e['episode'].__setitem__('all_agent_actions',3)),
        ('summary witness missing',lambda e:e['calls'][0].__setitem__('capacity',None)),
        ('native density fail',lambda e:e['calls'][0]['verified'].__setitem__('current_native_logprobs',[-2.,-2.])),
        ('threshold relaxation',lambda e:e['calls'][0]['verified']['strict_current_native_vs_behavior'].__setitem__('thresholds_unchanged',dict(mean_abs=1.,max_abs=1.))),
        ('reward synthetic',lambda e:e['episode'].__setitem__('reward',.5)),
    ]:
        changed=copy.deepcopy(second);mutate(changed);reject(name,lambda:GROUP.assemble([export,changed],spec))
    changed=copy.deepcopy(second);changed['binding']=copy.deepcopy(export['binding']);changed['binding_sha256']=EXPORT.digest(changed['binding'])
    changed['calls'][0]['binding_sha256']=changed['binding_sha256'];reject('closed epoch rebound',lambda:GROUP.assemble([export,changed],spec))
    # Original records and all64 population-advantage patterns are tested only
    # with tiny fake records, establishing this NEW group adapter's complete
    # branch. Actual admission is capped at partial2 and cannot reach it.
    node=next(n for n in ast.parse((ROOT/'benchmarks/resum_training.py').read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='rollout_advantages')
    ns={'math':math};exec(compile(ast.fix_missing_locations(ast.Module(body=[ast.ImportFrom(module='__future__',names=[ast.alias(name='annotations')],level=0),node],type_ignores=[])),'original_advantages','exec'),ns)
    for pattern in range(64):
        exports=[fixture(i,int(bool(pattern&(1<<i))))[3] for i in range(6)]
        complete=GROUP.assemble(exports,dict(spec,maximum_completed_attempts=6))
        rows=[SimpleNamespace(task_id='toy-task',rollout_id=r['rollout_id'],reward=r['reward']) for r in complete['records']]
        values=list(ns['rollout_advantages'](rows).values())
        check('new complete branch original math pattern '+str(pattern),len(rows)==6 and
            (values==[0.]*6 if pattern in (0,63) else abs(sum(values))<1e-12 and abs(sum(x*x for x in values)/6-1)<1e-12))
        check('complete group still no optimizer pattern '+str(pattern),complete['optimizer_admission'] is False)
    with tempfile.TemporaryDirectory() as temp:
        tmp=Path(temp);prep=tmp/'prep.json';peer=tmp/'peer.json';plan=tmp/'admitted.json'
        prep.write_text('{}');peer.write_text('{}');EXPORT.PREP=prep;EXPORT.ADMITTED=plan
        prepared=dict(dispatch_admitted=False,default_off=True,source_sha256={})
        actual=dict(dispatch_admitted=True,default_off=False,source_sha256={str(prep):EXPORT.sha(prep),str(peer):EXPORT.sha(peer)},
            root_source_admission=dict(path=str(peer),sha256=EXPORT.sha(peer)))
        EXPORT.admission(actual,prepared,plan);check('synthetic exact root CPU source admission',True)
        changed=copy.deepcopy(actual);changed['default_off']=True;reject('held defaultoff cannot run',lambda:EXPORT.admission(changed,prepared,plan))
        changed=copy.deepcopy(actual);changed['source_sha256'][str(peer)]='0'*64;reject('changed source pin rejected',lambda:EXPORT.admission(changed,prepared,plan))
        changed=copy.deepcopy(actual);changed['unknown_extra']=True;reject('unapproved root extra rejected',lambda:EXPORT.admission(changed,prepared,plan))
    check('no framework imports',not any(n in sys.modules for n in ('torch','numpy','vllm','transformers','triton','litellm','minisweagent')))
    report=dict(schema='grpo31_archived_export_BASE_epoch_bridge_CPU_proof_v1',created_utc=datetime.now(timezone.utc).isoformat(),
        status='PASS',checks=CHECKS,all_checks_pass=True,actual_episode_captures_read=False,actual_CURRENT_values_assessed=False,
        original_math_patterns=64,scope='Synthetic source/interface and new partial/complete branch proof only; actual CPU export requires root admission.',
        sources={str(p):EXPORT.sha(p) for p in (Path(__file__),HERE/'grpo31_archived_case_export_resume_20261008.py',HERE/'grpo31_base_epoch_group_resume_20261008.py',source,ROOT/'benchmarks/resum_training.py')},
        CPU_resources=dict(affinity=sorted(os.sched_getaffinity(0)),wall_seconds=time.monotonic()-began,
            peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,framework_imports=0,GPU_calls=0,services=0))
    path=HERE/'grpo31-archived-case-export-resume-20261008-CPU-proof-v1.json'
    with path.open('x') as f:json.dump(report,f,indent=2,allow_nan=False);f.write('\n')
    print(json.dumps(dict(status='PASS',checks=len(CHECKS),path=str(path),sha256=EXPORT.sha(path),CPU_resources=report['CPU_resources'])))


if __name__=='__main__':main()
