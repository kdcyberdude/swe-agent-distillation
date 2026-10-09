"""Prospective exact-source one-episode readout; no K6/full-cycle promotion."""
import argparse
from datetime import datetime,timezone
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import sys
import time

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
JOB=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/grpo31_genuine_one_episode_resume_20261008_v3'
GPU_PLAN=HERE/'grpo31-genuine-episode-resume-20261008-admitted-plan-v3.json'
GPU_PREP=HERE/'grpo31-genuine-episode-resume-20261008-preparation-v2.json'
MANIFEST_PREP=HERE/'grpo31-genuine-episode-resume-20261008-manifest-preparation-v2.json'
CPU_PREP=HERE/'grpo31-genuine-episode-resume-20261008-readout-preparation-v1.json'


def require(value,message):
    if not value:raise ValueError(message)


def read(path):return json.loads(Path(path).read_text())


def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def pin(spec):
    require(set(spec)=={'path','sha256'} and Path(spec['path']).resolve().is_relative_to(ROOT)
        and sha(spec['path'])==spec['sha256'],'Pinned evidence changed: '+str(spec))
    return read(spec['path'])


def rows(path):return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def archive_gate(spec,jobpath=JOB):
    require(jobpath==JOB,'Exact prospective job path')
    job=read(jobpath/'job.json');receipt=read(jobpath/'receipt.json');launch=read(jobpath/'launch.json')
    pin(spec['GPU_manifest']);require(read(spec['GPU_manifest']['path'])==job,'Exact actual manifest changed')
    prepared_manifest=read(MANIFEST_PREP)
    require(set(job)-set(prepared_manifest)=={'dispatch_allowed'} and job['dispatch_admitted'] is True and job['default_off'] is False,
        'Exact queued manifest admission additions')
    for key,value in prepared_manifest.items():
        if key not in ('source_sha256','dispatch_admitted','default_off'):require(job[key]==value,'Protected queue manifest changed: '+key)
    require(job['gpus']==[2,3,4,5] and job['kind']=='diagnostic' and job['diagnostic_timing'] is True
        and job['environment']=={} and job['cpu_threads']==21 and job['max_ram_gib']==144
        and job['timeout_seconds']==3600 and job['max_gpu_memory_mib']=={'2':23000,'3':23000,'4':23000,'5':30000}
        and job['root_authorized_once'] is True and job['dispatch_allowed'] is True,'Exact prospective resource contract changed')
    require(receipt['exit_code']==0 and receipt['reason']=='completed' and receipt['timed_out'] is False and not receipt.get('resource_violation')
        and 0<receipt['wall_seconds']<=3600,'Strict3600s queue/resource/completion gate failed')
    command=[value.replace('{output}',str(jobpath/'worker')) for value in job['command']]
    inventory=read(ROOT/'grpo_workstation_lab/inventory/hardware.json')['gpus'];uuids=[inventory[i]['uuid'] for i in (2,3,4,5)]
    require(launch['command']==receipt['command']==command and launch['gpus']==receipt['gpus']==job['gpus']
        and launch['uuids']==uuids and launch['environment']['CUDA_VISIBLE_DEVICES']==','.join(uuids)
        and receipt['label']==job['label']==jobpath.name and launch['job_sha256']==sha(jobpath/'job.json')
        and len(launch['cores'])==len(set(launch['cores']))==21,'Actual queue command/device/CPU identity differs')
    require(launch['source_sha256']==job['source_sha256'],'Actual launch/source archive differs')
    for name,digest in job['source_sha256'].items():
        require(sha(jobpath/'sources'/digest)==digest and sha(name)==digest,'Immutable source/archive changed: '+name)
    plan=pin(spec['GPU_admitted_plan']);prepared=read(GPU_PREP)
    require(Path(spec['GPU_admitted_plan']['path'])==GPU_PLAN and job['source_sha256'][str(GPU_PLAN)]==spec['GPU_admitted_plan']['sha256'],
        'Exact admitted plan binding')
    require(set(plan)-set(prepared)=={'root_source_admission'} and plan['dispatch_admitted'] is True and plan['default_off'] is False,
        'Exact allowed root admission additions')
    for key,value in prepared.items():
        if key not in ('source_sha256','dispatch_admitted','default_off'):require(plan[key]==value,'Protected phase field changed: '+key)
    require(all(plan['source_sha256'].get(name)==digest for name,digest in prepared['source_sha256'].items())
        and job['source_sha256']==dict(plan['source_sha256'],**{str(GPU_PLAN):sha(GPU_PLAN)}),'Complete prepared source closure')
    pin(plan['root_source_admission'])
    require(job['command']==['/usr/bin/python3',str(HERE/'grpo31_genuine_supervisor_v2_resume_20261008.py'),
        '--run','--plan',str(GPU_PLAN),'--output','{output}'],'Exact original supervisor command')
    return plan,job,receipt


def complete_result_gate(result):
    require(result['schema']=='grpo31_genuine_one_episode_phase_v1' and result['completed'] is True and result['error'] is None
        and 0<result['wall_seconds']<=3500 and result['original_episode_seconds']==1800 and result['planned_group_denominator']==6,
        'Original phase completion/lifetime gate failed')
    require(all(result[key] is False for key in ('optimizer_admission','K6_admission','full_cycle_admission','quality_admission','performance_qualified')),
        'One episode cannot inherit later-cycle qualification')
    require(set(result['service_manifests'])==set(result['service_owners'])==set(result['service_launch_monotonic'])=={'acting','summary'},
        'Actual dual-service epoch/lifetime witnesses missing')
    resources=result['controller_resources']
    require(resources['address_space_limit_bytes']==4*2**30 and 0<resources['peak_RSS_bytes']<=4*2**30
        and len(resources['CPU_affinity'])==1 and resources['service_host_RAM_GiB']==128
        and resources['episode_host_RAM_GiB']==4 and resources['Docker_host_RAM_GiB']==8,
        'Actual aggregate144GiB controller/external-child cap accounting differs')
    require(result['closures']['episode']['terminal_observed'] is True and result['closures']['Docker']['reconciled'] is True,
        'Owned episode/Docker closure failed')
    for name in ('acting','summary'):
        row=result['closures'][name]
        require('cleanup_failure' not in row and row['private_TMP']['created'] is True and row['private_TMP']['removed'] is True,
            'Exact owned service/TMP closure missing: '+name)
    return result


def assess():
    import grpo31_genuine_authority_resume_20261008 as authority
    spec=read(args_plan);plan,job,receipt=archive_gate(spec)
    output=JOB/'worker';result=complete_result_gate(read(output/'result.json'))
    binding=read(output/'genuine-binding.json');authority.validate_binding(binding,live=False)
    for name in ('acting','summary'):
        artifact=Path(binding[name]['artifact_root']);manifest=read(artifact/'manifest.json');owner=read(artifact/'parent_owned_v1.json')
        require(result['service_manifests'][name]==manifest and result['service_owners'][name]==owner
            and binding[name]['original_service_owner']==owner,'Recorded real service epoch differs')
        template=pin(plan['service_templates'][name]);require(manifest==dict(template,root_authorized_once=True),'Actual fresh template changed')
        attempt=read(artifact/'parent_launch_attempt.json');returned=read(artifact/'parent_launch_return.json')
        require(returned['returncode']==0 and attempt['hard_lifetime_seconds']==3300 and attempt['hard_stop_seconds']==30
            and attempt['service_launch_monotonic']==result['service_launch_monotonic'][name]
            and len(attempt['service_CPUs'])==8,'Actual service launch/cap witness differs')
        for flag in ('--property=RuntimeMaxSec=3300','--property=TimeoutStopSec=30','--property=CPUQuota=800%',
            '--property=MemoryMax='+str(64*2**30),'--property=MemorySwapMax=0','--property=KillMode=control-group','--property=Restart=no'):
            require(flag in attempt['argv'],'Actual systemd cap missing: '+flag)
    acting=Path(binding['acting']['artifact_root']);capacity=dict(path=str(acting/'capacity/result.json'),sha256=sha(acting/'capacity/result.json'))
    actual_capacity=authority.full_prefill_gate(capacity,acting/'manifest.json')
    episode_out=Path(result['episode_directory']);require(episode_out==authority.LAB/'experiments'/plan['episode_id'],'Exact episode artifact')
    manifest=read(episode_out/'manifest.json');episode=read(episode_out/'bounded-episode-result.json');actual=episode['result']
    require(manifest['binding']==binding and manifest['bounded_attempt_index']==0 and len(manifest['episodes'])==6
        and [r['seed'] for r in manifest['episodes']]==plan['seeds'] and episode['planned_group_denominator']==6
        and episode['completed_attempts']==1 and episode['source_function_code_unchanged'] is True
        and actual['status']=='complete' and actual['rollout_index']==0 and actual['seed']==plan['seeds'][0]
        and type(actual['resolved']) is bool and actual['reward']==int(actual['resolved'])
        and actual['failure_counted']==(not actual['resolved']) and actual['Docker_cleanup_verified'] is True,
        'Original single attempt/real reward/denominator changed')
    lifetime=read(episode_out/'attempt-lifetime-admission.json');require(lifetime['service_launch_monotonic']==result['service_launch_monotonic']
        and lifetime['attempt_deadline_monotonic']==lifetime['attempt_started_monotonic']+2040
        and all(start+3300>=lifetime['attempt_started_monotonic']+2040+15+120+120+45 for start in result['service_launch_monotonic'].values()),
        'Actual launch-relative BOTH service margins failed')
    properties=read(episode_out/'actual-episode-properties.json');p=properties['actual_properties']
    require(p['MemoryMax']==str(4*2**30) and p['MemorySwapMax']=='0' and p['CPUQuotaPerSecUSec']=='2s'
        and p['KillMode']=='control-group' and p['Restart']=='no' and len(properties['CPU_affinity'])==2
        and properties['CUDA_VISIBLE_DEVICES']=='','Actual episode resource controls differ')
    terminal=read(episode_out/'actual-terminal-owned.json');owner=read(episode_out/'parent_owned_v1.json')
    require(terminal['unit']==owner['unit'] and terminal['state'] in ('inactive','failed')
        and terminal['invocation_id'] in ('',owner['invocation_id']) and terminal['main_pid']==0,'Owned episode terminal receipt missing')
    run=Path(manifest['episodes'][0]['output_directory']);raw=read(run/'result.json')
    expected=dict(status='complete',instance_id=plan['task']['instance_id'],model=authority.MODEL.name,policy_base=authority.MODEL.name,
        policy_version='base',served_model_alias=authority.MODEL.name,summary_model_alias=authority.MODEL.name,context_window=32768,
        max_output_tokens_per_call=2048,max_steps=60,tool_timeout_seconds=60,capture_training_data=True,
        harness='mini-swe-agent',history_mode='summary',compaction_threshold=24576,summary_max_tokens=2048,
        server_config_sha256=binding['acting']['server_config_sha256'],sampling=dict(temperature=1.0,top_p=1.0,seed=plan['seeds'][0]))
    require(all(raw.get(key)==value for key,value in expected.items()) and raw['verification']['resolved']==actual['resolved']
        and raw['policy_checkpoint']==binding['policy']['checkpoint'] and sha(run/'server_config.json')==binding['acting']['server_config_sha256']
        and all(raw.get(key) for key in ('snapshot_head','base_commit','grader_version','grader_image_id')),'Original runner/grader controls differ')
    for name,digest in actual['raw_source_sha256'].items():require(sha(name)==digest,'Immutable episode capture changed: '+name)
    calls=rows(run/'actual_http_calls.jsonl');agents=[c for c in calls if c['request_kind']=='agent'];learning=rows(run/'training_calls.jsonl')
    cases=actual['all_agent_cases'];require(len(agents)==len(learning)==len(cases)==raw['model_calls']==actual['all_agent_calls']>0,
        'Every acting call must have original raw/training/native case coverage')
    densities=[];all_errors=[];request_ids=set()
    for call in calls:
        require(call['http_status']==200 and call['origin']=='actual_loopback_HTTP','Actual classified clean HTTP required')
        for kind in ('request','response'):require(hashlib.sha256(call[kind+'_body_utf8'].encode()).hexdigest()==call[kind+'_body_sha256'],'Raw transport changed')
        body,response=json.loads(call['request_body_utf8']),json.loads(call['response_body_utf8'])
        name='acting' if call['request_kind']=='agent' else 'summary'
        require(call['request_kind'] in ('agent','frozen_compactor') and call['proxy_upstream_endpoint']==binding[name]['base_url']
            and body['model']==authority.MODEL.name and body['seed']==plan['seeds'][0] and body['max_tokens']<=2048
            and response['id'] not in request_ids and len(response['prompt_token_ids'])+len(response['choices'][0]['token_ids'])+256<=32768,
            'Original task/endpoint/seed/combined context/request identity changed')
        request_ids.add(response['id'])
        if name=='summary':require(call['transport_kind']=='root_owned_external_compactor_direct_loopback','True external summary required')
    for index,(call,training,case) in enumerate(zip(agents,learning,cases,strict=True)):
        response=json.loads(call['response_body_utf8']);tokens=response['choices'][0]['token_ids']
        behavior=[r['logprob'] for r in response['choices'][0]['logprobs']['content']]
        require(case['generated']==training['completion_token_ids']==tokens and case['prompt']==training['prompt_token_ids']==response['prompt_token_ids']
            and case['server_scores']==training['selected_logprobs']==behavior and training['training_eligible'] is True
            and training['policy_version']==binding['policy']['version'] and training['served_model']==binding['policy']['alias']
            and training['task_id']==plan['task']['instance_id'] and training['rollout_id']==raw['rollout_id']
            and training['checkpoint_id']==raw['policy_checkpoint']
            and all(type(v) in (float,int) and math.isfinite(v) and v<=0 for v in behavior),'Original behavior/action/mask coverage changed')
        http=dict(http_status=200,endpoint=binding['acting']['base_url']+'/chat/completions',
            request_body_utf8=call['request_body_utf8'],response_body_utf8=call['response_body_utf8'],
            request_body_sha256=call['request_body_sha256'],response_body_sha256=call['response_body_sha256'])
        path=Path(args_output).with_name(Path(args_output).stem+f'-HTTP-{index:03d}.json')
        authority.write(path,http)
        verified=authority.verify_call(binding,case,dict(path=str(path),sha256=sha(path)),capacity)
        require(verified['strict_current_native_vs_behavior']['strict_selected_actions_pass'] is True
            and verified['strict_current_native_vs_behavior']['thresholds_unchanged']==dict(mean_abs=.02,max_abs=.10)
            and verified['shared_backbone_not_independent_full_policy_forward'] is True
            and verified['full_resident_weights_byte_equivalence_claim'] is False
            and verified['forced_sampling_logprobs_used_as_current'] is False
            and verified['original_behavior_scores_replaced'] is False,'Original all-action strict native density failed')
        errors=[abs(p-q) for p,q in zip(verified['current_native_logprobs'],behavior,strict=True)]
        all_errors.extend(errors);densities.append(dict(call_index=index,actions=len(tokens),
            metrics=verified['strict_current_native_vs_behavior'],native_terminal=verified['native_terminal'],
            allPP1_policy_receipts=verified['allPP1_policy_receipts']))
    require(sum(c['actions'] for c in densities)==actual['all_agent_actions'] and all_errors,'Complete original action count')
    return dict(schema='grpo31_genuine_one_episode_independent_readout_v1',status='ONE_ORIGINAL_EPISODE_DUAL_SCOPE_AND_ALL_ACTION_NATIVE_DENSITY_ADMITTED',
        created_utc=datetime.now(timezone.utc).isoformat(),GPU_job=str(JOB),GPU_receipt_sha256=sha(JOB/'receipt.json'),
        GPU_plan_sha256=sha(GPU_PLAN),source_closure_pins=len(job['source_sha256']),queue_wall_seconds=receipt['wall_seconds'],
        phase_wall_seconds=result['wall_seconds'],episode_wall_seconds=actual['actual_wall_seconds'],
        task=plan['task'],seed=plan['seeds'][0],planned_group_denominator=6,completed_attempts=1,pending_attempts=5,
        resolved=actual['resolved'],reward=actual['reward'],actual_compactions=actual['actual_compactions'],all_agent_actions=len(all_errors),
        all_agent_calls=len(densities),native_head_mean_abs=sum(all_errors)/len(all_errors),native_head_max_abs=max(all_errors),
        original_thresholds=dict(mean_abs=.02,max_abs=.10),all_call_density_metrics=densities,
        fresh_full_prefill_capacity=actual_capacity,binding=binding,original_runner_and_grader_source_unchanged=True,
        original_all_six_attempts_denominator_preserved=True,optimizer_admission=False,K6_admission=False,full_cycle_admission=False,
        quality_admission=False,performance_qualified=False,automatic_promotion=False,
        scope='One original1800s/60step/32768 BASE task episode with fresh PP1actor5 and real frozenPP3summary2/3/4. No K6 reward variance, learner/advantage/update/export/freshrestore/updated-resident sync, whole-cycle speed, PCIe/DRAM bytes or training-quality qualification.')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',action='store_true');parser.add_argument('--plan',type=Path)
    parser.add_argument('--output',type=Path);args=parser.parse_args()
    if not args.run:print('{"status":"DEFAULT_OFF","GPU_calls":0,"framework_imports":0,"payload_reads":0}')
    else:
        began=time.monotonic();os.sched_setaffinity(0,{46,47});resource.setrlimit(resource.RLIMIT_AS,(2*2**30,2*2**30))
        spec=read(args.plan);prepared=read(CPU_PREP)
        require(args.plan.resolve()==HERE/'grpo31-genuine-episode-resume-20261008-readout-admitted-plan-v2.json'
            and spec['dispatch_admitted'] is True and spec['default_off'] is False,'Exact root CPU admission required')
        for key,value in prepared.items():
            if key not in ('dispatch_admitted','default_off','GPU_manifest','GPU_admitted_plan','source_sha256'):require(spec[key]==value,'Protected reader prespec changed')
        for name,digest in spec['source_sha256'].items():require(sha(name)==digest,'Frozen readout source changed: '+name)
        args_plan=args.plan;args_output=args.output;result=assess()
        require(not any(n in sys.modules for n in ('torch','numpy','vllm','transformers','triton')),'Readout must remain stdlib-only')
        result['CPU_resources']=dict(affinity=sorted(os.sched_getaffinity(0)),wall_seconds=time.monotonic()-began,
            peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,framework_imports=0,GPU_calls=0,model_payload_bytes_read=0)
        require(result['CPU_resources']['wall_seconds']<=110 and result['CPU_resources']['peak_RSS_bytes']<=2*2**30,'Strict CPU budget exceeded')
        with args.output.open('x') as f:json.dump(result,f,indent=2,allow_nan=False);f.write('\n')
        print(json.dumps(dict(status=result['status'],CPU_resources=result['CPU_resources'])))
