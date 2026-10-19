import hashlib,json,math,pathlib,subprocess,sys
root=pathlib.Path('/home/kd/Desktop/proj/gemma_swe');perf=root/'benchmarks/training_perf';d=root/'benchmarks/inference_records/performance/adk_inference_20m_20261016';prep=d/'preparation';q=root/'benchmarks/results/training_perf/gpu_queue/jobs';sys.path.insert(0,str(perf));sys.path.insert(0,'/tmp')
from inference_adk_e2b_uni_canary import contract
from inference_adk_e2b_functional import contract as full_contract
from inference_adk_e2b_eager_canary import INDICES
from inference_adk_metrics import parse_metrics
from inference_quality import numeric_answer
from gpu_queue import UUIDS
from retain_inference_evidence import retain
read=lambda p:json.loads(p.read_text());sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();job=q/'adk-e2b-32k-uni-known-canary-native030-20261017-v1';receipt=read(job/'receipt.json');assert receipt['exit_code']==0 and not receipt['timed_out'];manifest=read(job/'job.json');specpath=pathlib.Path(manifest['command'][manifest['command'].index('--spec')+1]);spec=read(specpath);contract(spec)
for name,digest in manifest['source_sha256'].items():assert sha(pathlib.Path(name))==digest and sha(job/'sources'/digest)==digest
data,inputs,stock,scores=full_contract(spec);byindex={r['index']:r for r in inputs if r['dataset']=='gsm8k'};run=pathlib.Path(read(job/'worker/campaign_location.json')['directory']);folder=run/'eager_canary';identity=run/'e2b_identity';mapping=read(identity/'verified_mapping.json');owners=read(identity/'nvml_processes.json');reports=[read(p) for p in sorted(identity.glob('GPU-*.json'))];assert len(reports)==6
for report in reports:
 matches=[r for r in owners if r['uuid']==report['uuid'] and r['namespace_pids'][-1]==report['pid']];assert len(matches)==1
 ranks=[int(r['title'].split('_DP')[1]) for r in report['lineage'] if r['title'].startswith('VLLM::EngineCore_DP')];assert len(ranks)==1 and report['lineage'][0]['title']==f'VLLM::EngineCore_DP{ranks[0]}'
 row=next(r for r in mapping['actual_workers'] if r['rank']==ranks[0]);assert row['uuid']==report['uuid'] and row['pid']==matches[0]['pid'] and row['container_pid']==report['pid']
 assert (report['dtype'],report['seed'],report['enforce_eager'],report['quantization'],report['context_length'],report['prefix_caching'],report['fast_prefill'])==('torch.bfloat16',42,True,None,32768,False,False)
assert [r['uuid'] for r in mapping['actual_workers']]==spec['serving_gpu_uuids']
calls=list(map(json.loads,(folder/'requests.jsonl').read_text().splitlines()));responses=list(map(json.loads,(folder/'responses.jsonl').read_text().splitlines()));grades=list(map(json.loads,(folder/'grades.jsonl').read_text().splitlines()));assert [r['index'] for r in calls]==INDICES and len(responses)==len(grades)==6
basefolder=d/'e2b_eager_known_canary_v2/run/eager_canary';basecalls=list(map(json.loads,(basefolder/'requests.jsonl').read_text().splitlines()));base=list(map(json.loads,(basefolder/'responses.jsonl').read_text().splitlines()));assert calls==basecalls;losses=[];results=[]
for call in calls:
 i=call['index'];row=next(r for r in responses if r['index']==i);choice=row['reply']['choices'][0];prior=next(r for r in base if r['index']==i)['reply']['choices'][0];rank=call['rank'];payload=call['payload']
 assert row['rank']==rank and call['repeat']==row['repeat']==0 and mapping['actual_workers'][rank]['uuid']==UUIDS[i%6]
 assert payload==dict(model=spec['overrides']['model'],prompt=byindex[i]['prompt_token_ids'],add_special_tokens=False,temperature=0.,seed=42,max_tokens=512,return_token_ids=True)
 usage=row['reply']['usage'];assert usage['prompt_tokens']==len(payload['prompt']) and usage['completion_tokens']==len(choice['token_ids']) and usage['prompt_tokens_details']['cached_tokens']==0 and 0<len(choice['token_ids'])<=512 and choice['finish_reason'] in ('stop','length')
 passed=numeric_answer(choice['text'])==numeric_answer(data['gsm8k'][i]['answer']);grade=next(r for r in grades if r['index']==i);assert scores['gsm8k',i] and grade['candidate_passed']==passed
 same=all(choice[k]==prior[k] for k in ['token_ids','text','finish_reason']);results.append(dict(index=i,DP_rank=rank,physical_gpu=i%6,passed=passed,tokens=len(choice['token_ids']),finish_reason=choice['finish_reason'],identical_to_failed_mp_executor=same))
 if not passed:losses.append(dict(repeat=0,index=i))
for label in ['before','after']:
 value=read(folder/(label+'.metrics.json'));parsed=parse_metrics(value['raw']);assert parsed.keys()==value['metrics'].keys() and all(v==value['metrics'][k] or math.isnan(v) and math.isnan(value['metrics'][k]) for k,v in parsed.items());keys=[k for k in parsed if k.startswith('vllm:num_preemptions_total{')];assert keys and all(parsed[k]==0 for k in keys)
result=read(folder/'result.json');assert losses==result['native_correct_candidate_incorrect']==[dict(repeat=0,index=408),dict(repeat=0,index=85)] and not result['short_gate_passed'] and result['completed_responses']==6
config=read(run/'server_config.json');flags=config['vllm_extra_args'];assert flags[flags.index('--distributed-executor-backend')+1]=='uni' and '--enforce-eager' in flags
relative=pathlib.Path(config['native_server_log_path']).relative_to('/kaggle/working');raw=subprocess.check_output(['docker','run','--rm','--network','none','--cpuset-cpus','30-31','--cpus','2','--memory','1g','--entrypoint','/bin/cat','--mount',f'type=bind,source={run},target=/run,readonly',spec['image_id'],str(pathlib.Path('/run')/relative)]);log=prep/'e2b_uni_known_canary_native_server_v1.log'
if log.exists():assert log.read_bytes()==raw
else:log.write_bytes(raw)
sources=[job/'receipt.json',job/'job.json',specpath,folder/'requests.jsonl',folder/'responses.jsonl',folder/'grades.jsonl',folder/'result.json',folder/'before.metrics.json',folder/'after.metrics.json',identity/'nvml_raw.txt',identity/'nvml_processes.json',identity/'verified_mapping.json',*identity.glob('GPU-*.json'),basefolder/'requests.jsonl',basefolder/'responses.jsonl',pathlib.Path(spec['executor_control_audit']),log,run/'server_config.json',pathlib.Path(__file__)]
proof=dict(completed=True,promoted=False,canary_quality_passed=False,full_quality_qualified=False,actual_native_worker_UUID_PID_DP_rank_verified=True,actual_native_model_worker_is_EngineCore_process=True,completed_responses=6,native_correct_candidate_incorrect=losses,independent_grades=results,all_six_responses_exact_to_failed_mp_executor=all(r['identical_to_failed_mp_executor'] for r in results),zero_preemptions=True,queue_wall_seconds=receipt['wall_seconds'],source_sha256={str(p):sha(p) for p in sources},scope='Explicitnativeuni executor isactuallyeffective: eachnativeGPUworkerRPC PID equalsitsEngineCore_DP process, not a childWorker. Sameoriginalsix physicalrequests/payloads, eager42/.8/BF16/KVauto/32K/APCoff andnativearithmetic; unchangedcaps/seeds. Bothknownqualitylossespersist. Allobserved identicaltokens/text/finish againstmpcontrol are reported, not assumed. Thus switchinginnerexecutor alone doesnotfixthiseagerconfiguration; thisdoesnotprovecompileduni behavior orsolecause. Stopbeforesecondround/72histories/full1501/final600s; no automaticfurther variant orqualitywaiver.')
(prep/'e2b_uni_known_canary_closed_audit_v1.json').write_text(json.dumps(proof,indent=2)+'\n');retain(job,d/'e2b_uni_known_canary_v1/queue');retain(run,d/'e2b_uni_known_canary_v1/run');print(json.dumps({k:proof[k] for k in ['canary_quality_passed','all_six_responses_exact_to_failed_mp_executor','independent_grades','queue_wall_seconds']},indent=2))
