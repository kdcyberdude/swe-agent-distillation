"""Independent source-bound fresh eager/graph actor diagnostics; no promotion."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import signal
import sys
import time
import e2b_decode_graph_actor_worker_v2_resume_20261008 as worker
import e2b_observer_actor_screen_readout_v3_resume_20261008 as inherited

HERE,ROOT,UUID=worker.HERE,worker.ROOT,worker.UUID
require,sha,read,pin=inherited.require,inherited.sha,inherited.read,inherited.pin
WORKER=Path(worker.__file__).resolve()
RUNTIME=HERE/'e2b_decode_graph_actor_runtime_v2_resume_20261008.py'
ARMS=('eager','graph')


def actual_rpc(path,method):
    record=read(path)
    require(record['HTTP_status']==200 and record['method']==method,'Bound actual RPC identity differs')
    values=json.loads(record['response_utf8'])['results'];require(len(values)==1,'TP1 actual RPC required')
    return values[0]


def compare(witnesses,terminals):
    keys=('sampled_token_id','sampling_logprob','raw_model_logprob','raw_FP32_logits_sha256','actual_TopKTopP_input_sha256')
    def represented(w):
        ordered=sorted(w['steps']+w['discarded_prefill_steps'],key=lambda s:s['sampler_call_index'])
        return [{**{k:s[k] for k in keys},'penalty_before':s['actual_penalty_branch']['before_sha256'],
            'penalty_after':s['actual_penalty_branch']['after_sha256'],
            'discard':s['commit_observation']['discard'],'sampler_call_index':s['sampler_call_index'],
            'action_index':s.get('action_index')} for s in ordered]
    a,b=map(represented,witnesses);mismatches=[]
    for index in range(max(len(a),len(b))):
        if index>=min(len(a),len(b)) or a[index]!=b[index]:
            mismatches.append({'sampler_call_index':index,'eager':a[index] if index<len(a) else None,
                'graph':b[index] if index<len(b) else None})
    committed_ids=[[s['sampled_token_id'] for s in w['steps']] for w in witnesses]
    q=[[s['sampling_logprob'] for s in w['steps']] for w in witnesses]
    rows=[[{k:r[k] for k in ('raw_FP32_logits_sha256','actual_TopKTopP_input_sha256','penalty_before','penalty_after')} for r in represented(w)] for w in witnesses]
    terminal_fields=('finished','choice_index','prompt_token_ids','token_ids','finish_reason','stop_reason','model')
    rng=[w['decode_graph_observation']['RNG'] for w in witnesses]
    rng_project=lambda rows:[{'before':r['before'],'after':r['after']} for r in rows]
    require(rng[0][0]['before']==rng[1][0]['before'],'Original seeded starting RNG bytes differ')
    return {'committed_token_ids_exact':committed_ids[0]==committed_ids[1],
        'committed_q_exact':q[0]==q[1],'all_four_actual_vocab_rows_exact':rows[0]==rows[1],
        'all_sampled_committed_and_discarded_records_exact':a==b,
        'all_generator_state_bytes_exact':rng_project(rng[0])==rng_project(rng[1]),
        'terminal_semantics_exact':all(terminals[0][k]==terminals[1][k] for k in terminal_fields),
        'first_actual_call_divergence':mismatches[0] if mismatches else None,
        'actual_call_divergence_count':len(mismatches),
        'scope':'Full actual represented token/q/four-row/RNG/commit/terminal comparison diagnostics. After first different sampled token, subsequent logits reflect different histories; differences alone are not a numerical error proof.'}


def admitted(plan):
    b=plan['operation'];require(b is not None,'Root actual operation binding required')
    manifest=pin(b['manifest']);executed=pin(b['admitted_plan']);prep=pin(b['preparation'])
    job=Path(b['job']);launch=read(job/'launch.json');receipt=read(job/'receipt.json')
    require(read(job/'job.json')==manifest and sha(job/'job.json')==b['manifest']['sha256']==launch['job_sha256']
        and manifest['label']==job.name==receipt['label']==plan['expected_job_label'],'Actual job/manifest/label differs')
    command=[str(ROOT/'benchmarks/.venv/bin/python'),str(WORKER),'--plan',b['admitted_plan']['path'],'--output','{output}','--run']
    require(manifest['command']==command and launch['command']==receipt['command']==[v.replace('{output}',str(job/'worker')) for v in command],
        'Actual source-bound command differs')
    require(manifest['kind']=='diagnostic' and manifest['diagnostic_timing'] is True and manifest['environment']=={}
        and manifest['gpus']==launch['gpus']==receipt['gpus']==[0] and launch['uuids']==[UUID]
        and launch['environment']['CUDA_VISIBLE_DEVICES']==UUID and len(set(launch['cores']))==len(launch['cores'])==3
        and manifest['cpu_threads']==3 and manifest['worker_threads']==2 and manifest['max_ram_gib']==50
        and manifest['timeout_seconds']==500 and manifest['max_gpu_memory_mib']=={'0':30720},'Actual GPU/CPU/resource routing differs')
    require(receipt['reason']=='completed' and receipt['exit_code'] in (0,1) and not receipt['timed_out']
        and not receipt.get('resource_violation') and 0<receipt['wall_seconds']<=500,'Pair receipt/resource/cost failed')
    require(prep['dispatch_admitted'] is False and prep['default_off'] is True and executed['dispatch_admitted'] is True
        and executed['default_off'] is False,'Actual root admission required')
    for name,value in prep.items():
        if name not in ('dispatch_admitted','default_off','source_sha256'):require(executed[name]==value,'Protected pair preparation changed: '+name)
    require({k:v for k,v in executed.items() if k not in prep}==b['root_metadata'],'Exact declared root metadata differs')
    sources={**prep['source_sha256'],b['preparation']['path']:b['preparation']['sha256'],**b['root_sources']}
    require(executed['source_sha256']==sources and manifest['source_sha256']==launch['source_sha256']==
        {**sources,b['admitted_plan']['path']:b['admitted_plan']['sha256']},'Actual source closure differs')
    for digest in set(manifest['source_sha256'].values()):require(sha(job/'sources'/digest)==digest,'Archived source changed')
    require(read(job/'worker/executed-pair-plan.json')==executed and executed['budget']==worker.BUDGET
        and executed['graph_configuration']==worker.GRAPH_CONFIG and executed['pair_external_seconds']==480,
        'Executed pair contract differs')
    runtime=read(job/'worker/decode-graph-pair.json')
    require(runtime['schema']=='e2b_decode_graph_actor_pair_runtime_v1' and runtime['plan_sha256']==b['admitted_plan']['sha256']
        and runtime['entry_sha256']==sources[str(WORKER)] and runtime['allocated_cores']==launch['cores']
        and runtime['budget']==worker.BUDGET and runtime['pair_external_seconds']==480
        and 0<runtime['worker_wall_seconds']<=480 and runtime['peak_parent_RSS_bytes']<=50*2**30
        and all(runtime[k] is False for k in ('performance_qualified','quality_qualified','whole_cycle_qualified','automatic_promotion')),
        'Pair runtime/source/cost/scope differs')
    return job,executed,runtime,receipt,sources


def arm_runtime(job,executed,pair,record,sources):
    arm=record['arm'];directory=job/'worker'/arm;path=job/'worker'/(arm+'.plan.json')
    armplan={**executed,'schema':'e2b_decode_graph_actor_plan_v1','graph_arm':arm,'arms':['original']}
    require(record['plan_path']==str(path) and record['plan_sha256']==sha(path) and read(path)==armplan
        and read(directory/'executed-plan.json')==armplan and record['runtime_path']==str(directory/'decode-graph-actor.json')
        and sha(record['runtime_path'])==record['runtime_sha256'],'Actual arm plan/runtime identity differs')
    runtime=read(record['runtime_path']);code,seams=worker.fork_source()
    require(runtime['schema']=='e2b_decode_graph_actor_runtime_v1' and runtime['graph_arm']==arm
        and runtime['plan_sha256']==record['plan_sha256'] and runtime['entry_sha256']==sources[str(WORKER)]
        and runtime['physical_GPU']==0 and runtime['UUID']==UUID and runtime['allocated_cores']==pair['allocated_cores']
        and runtime['actor_cores']==pair['allocated_cores'][:2] and runtime['parent_cores']==pair['allocated_cores'][2:]
        and runtime['budget']==worker.BUDGET and 0<runtime['worker_wall_seconds']<=230
        and record['exit_code'] in (0,1) and 0<record['seconds']<=240
        and 0<record['finish_monotonic']-record['start_monotonic']<=240,
        'Arm actual source/resource/time routing differs')
    require(runtime['source_fork']=={'original_path':str(Path(worker.original.__file__)), 'original_sha256':worker.SOURCE_SHA,
        'fork_sha256':hashlib.sha256(code.encode()).hexdigest(),'seams':[[a,b] for a,b in seams],
        'math_and_sampler_sources_unchanged':True,'graph_body_execution_changes_declared':True},'Explicit executed source fork differs')
    lab=ROOT/'grpo_workstation_lab/orchestration'
    require(len(set(runtime['inherited_leases']))==len(runtime['inherited_leases'])==2 and
        set(runtime['lease_FD_paths'].values())=={str(lab/'lease.lock'),str(lab/'gpu-leases'/(UUID+'.lock'))},'Actual inherited leases differ')
    require(runtime['peak_resources']['aggregate_RSS_bytes']<=50*2**30 and runtime['peak_resources']['GPU0_added_MiB']<=30000
        and runtime['optimizer_updates']==0 and all(runtime[k] is False for k in ('sampling_arithmetic_changed','learner_launched',
        'real_episode_or_grader_launched','performance_qualified','whole_cycle_qualified','quality_qualified','automatic_promotion')),
        'Actual actor resource/scope differs')
    owned={p['pid'] for p in runtime['stopped_owned_processes']}
    require(runtime['actor_PID'] in owned and runtime['actor_start_identity']['pid']==runtime['actor_PID']
        and not any(o['pid'] in owned for o in runtime['final_snapshot']['gpus']['0']['owners']),'Actor owner-bound cleanup incomplete')
    packet=pin(executed['original_eight_request_packet'])
    require(runtime['actor_argv']==worker.actor_command(packet,arm),'Actual native eager/graph actor argv differs')
    if runtime['status']!='SINGLE_ARM_DECODE_GRAPH_PROBE_RETAINED':return runtime,None,None
    require(record['exit_code']==0 and len(runtime['arms'])==1 and runtime['arms'][0]['arm']=='original','Completed one original observer arm required')
    head=actual_rpc(directory/'realized-head.json','e2b_decode_graph_head');worker.check_head(head,arm)
    require(head['CUDA_VISIBLE_DEVICES']==UUID and head['worker_pid']>0 and head['base_model_path']==str(ROOT/'models/gemma-4-E2B-it')
        and sources[head['processor_source']]==head['processor_source_sha256'],'Actual native FP32 head/source differs')
    resident=actual_rpc(directory/'resident-adapter.json','e2b_resident_adapter_witness')
    require(resident['worker_pid']==head['worker_pid'] and resident['adapter_id']==1 and resident['adapter_projection_count']==50
        and resident['actual_adapter_bytes_loaded'] is True and resident['actual_nonzero_B_bytes_loaded'] is True
        and resident['unused_slices_and_padding_zero'] is True and resident['B_scaling']==2
        and resident['adapter_sha256']==packet['identity']['adapter_sha256'],'Actual50projection nonzero resident bytes differ')
    activation=read(directory/'activation.json');require(activation['HTTP_status']==200 and activation['request']['max_tokens']==1,'Declared one-token activation differs')
    prompt=json.loads(read(directory/'tokenize.json')['response_utf8'])['tokens']
    oldprompt=json.loads(pin(executed['retained_tokenize'])['response_utf8'])['tokens']
    require(prompt==oldprompt and len(prompt)+512<=32768,'Original represented prompt/capacity differs')
    reset=read(directory/'original.prefix-reset.json');require(reset['HTTP_status']==200 and json.loads(reset['response_utf8'])['success'] is True,'Quiet prefix reset failed')
    http=read(directory/'original.http.json');body=json.loads(http['request_utf8']);response=json.loads(http['response_utf8'])
    oldbody=json.loads(pin(executed['retained_HTTP_request'])['request_utf8'])
    require({k:v for k,v in body.items() if k!='request_id'}=={k:v for k,v in oldbody.items() if k!='request_id'}
        and http['HTTP_status']==200 and 0<http['request_wall_seconds']<=60,'Exact original request math/body differs')
    row=runtime['arms'][0];sampler=directory/'original.sampler.json';terminal=Path(row['terminal_path'])
    require(row['sampler_path']==str(sampler) and sha(sampler)==row['sampler_sha256'] and terminal.parent==directory/'engine-terminals'
        and sha(terminal)==row['terminal_sha256'],'Sampler/terminal payload pins differ')
    witness=actual_rpc(sampler,'e2b_take_distribution_witness');metrics=inherited.assess_witness(witness)
    require(witness['observer_arm']=='original' and witness['worker_pid']==head['worker_pid'],'Actual original sampler worker differs')
    graph=worker.check_observation(witness,arm);term=read(terminal)
    require(term['API_server_pid']==runtime['actor_PID'] and term['observer_source_sha256']==sources[str(HERE/'e2b_actor_chat_entry_v1.py')]
        and term['serving_source_sha256']==sources[str(ROOT/'benchmarks/.venv/lib/python3.12/site-packages/vllm/entrypoints/openai/chat_completion/serving.py')],
        'Actual native terminal source/owner differs')
    actual_prompt,ids,q=inherited.parse_chat(body,response,term)
    require(actual_prompt==prompt and ids==row['token_ids']==[s['sampled_token_id'] for s in witness['steps']]
        and q==row['raw_q']==[s['sampling_logprob'] for s in witness['steps']]
        and row['completion_tokens']==len(ids) and row['discarded_prefill_calls']==len(witness['discarded_prefill_steps'])
        and row['request_wall_seconds']==http['request_wall_seconds'],'Full actual committed HTTP/token/q binding differs')
    return {**runtime,'independent_original_sampler_checks':metrics,'independent_graph_checks':graph},witness,term


def analyze(plan):
    job,executed,pair,receipt,sources=admitted(plan)
    result={'schema':'e2b_decode_graph_actor_independent_readout_v1','status':'PARTIAL_ACTOR_GRAPH_FAILURE_RETAINED',
        'job':str(job),'GPU_receipt':receipt,'pair_runtime_status':pair['status'],'arms':[],
        'performance_qualified':False,'quality_qualified':False,'whole_cycle_qualified':False,'automatic_promotion':False,
        'old8step120s_failure_retained':executed['actual_eight_request_readout'],
        'scope':'Fresh serial actor-only original eager/graph body. Diagnostic timings include startup/proof overhead and uncontrolled contention; no full GRPO cycle, learner, reward, training quality or hardware limit claim.'}
    witnesses=[];terminals=[];last=None;pids=[]
    require([a['arm'] for a in pair['arms']] in ([],['eager'],['eager','graph']),'Serial eager→graph order differs')
    for record in pair['arms']:
        require(last is None or last<=record['start_monotonic'],'Fresh actors overlapped');last=record['finish_monotonic']
        runtime,witness,terminal=arm_runtime(job,executed,pair,record,sources);pids.append(runtime['actor_start_identity'])
        result['arms'].append({'arm':record['arm'],'runtime_status':runtime['status'],'worker_wall_seconds_diagnostic':runtime['worker_wall_seconds'],
            'peak_resources':runtime['peak_resources'],'original_sampler_checks':runtime.get('independent_original_sampler_checks'),
            'graph_checks':runtime.get('independent_graph_checks'),'error':runtime.get('error')})
        if witness is not None:witnesses.append(witness);terminals.append(terminal)
    require(len(pids)<2 or pids[0]!=pids[1],'Same actor epoch reused for both arms')
    if pair['status']=='BOTH_FRESH_ACTOR_ARMS_RETAINED':
        require(receipt['exit_code']==0 and len(witnesses)==2,'Complete independent two-arm proof absent')
        comparison=compare(witnesses,terminals)
        result.update(status='ACTUAL_EAGER_AND_LORA_GRAPH_REPLAY_DIAGNOSTICS_ADMITTED',comparison=comparison,
            exact_retained_trajectory_diagnostics_pass=all(comparison[k] is True for k in ('committed_token_ids_exact','committed_q_exact',
            'all_four_actual_vocab_rows_exact','all_sampled_committed_and_discarded_records_exact','all_generator_state_bytes_exact','terminal_semantics_exact')))
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--plan',type=Path);p.add_argument('--output',type=Path);p.add_argument('--run',action='store_true');args=p.parse_args()
    if not args.run:print(json.dumps({'dispatch_admitted':False,'framework_imports':0,'GPU_calls':0,'actual_arm_outputs_read':False}));return
    require(args.plan and args.output and not args.output.exists(),'Fresh source-admitted CPU output required');plan=read(args.plan)
    require(plan['dispatch_admitted'] is True and plan['default_off'] is False and plan['reader_sha256']==sha(__file__)
        and 0<len(os.sched_getaffinity(0))<=2,'Bounded root CPU admission required')
    for path,d in plan['source_sha256'].items():require(sha(path)==d,'Pinned CPU source changed')
    began=time.monotonic();signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('CPU120s')));signal.alarm(120)
    result=analyze(plan);result['CPU']={'seconds':time.monotonic()-began,'peak_RSS_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        'cores':sorted(os.sched_getaffinity(0)),'framework_imports':0,'GPU_calls':0}
    require(result['CPU']['seconds']<=120 and result['CPU']['peak_RSS_bytes']<=2*2**30 and not any(n in sys.modules for n in ('torch','vllm','numpy','triton')),
        'CPU resource/framework cap failed');worker.write(args.output,result);signal.alarm(0)
    print(json.dumps({'status':result['status']}))

if __name__=='__main__':main()
