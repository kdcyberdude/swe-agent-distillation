import hashlib,json,pathlib,subprocess,sys
root=pathlib.Path('/home/kd/Desktop/proj/gemma_swe');perf=root/'benchmarks/training_perf';d=root/'benchmarks/inference_records/performance/adk_inference_20m_20261016/preparation';sys.path.insert(0,str(perf))
from inference_adk_31b_reference_screen import contract
from inference_adk_metrics import parse_metrics
from inference_quality import datasets,numeric_answer,code_answer,sandbox
load=lambda p:json.loads(p.read_text());sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();job=root/'benchmarks/results/training_perf/gpu_queue/jobs/adk-31b-32k-native-reference-screen-20261016-v1';specpath=perf/'research/inference_adk_31b_reference_screen_20261016_v1.json';spec=load(specpath);cases=contract(spec);receipt=load(job/'receipt.json');assert receipt['exit_code']==0 and not receipt['timed_out']
for name,digest in load(job/'job.json')['source_sha256'].items():assert sha(pathlib.Path(name))==digest
oldjob=root/'benchmarks/results/training_perf/gpu_queue/jobs/gemma-qat-tp2-full-quality-grade-20261015-v1/job.json';old=load(oldjob);originalspec=pathlib.Path(old['command'][old['command'].index('--spec')+1]);assert sha(originalspec)==old['source_sha256'][str(originalspec)];original=load(originalspec);data=datasets(original)
reference_file=pathlib.Path(cases[0]['reference_record']['file']);reference={(r['dataset'],r['index']):r for r in map(json.loads,reference_file.read_text().splitlines())}
requests_file=reference_file.with_name('requests.jsonl');original_requests={(r['dataset'],r['index']):r for r in map(json.loads,requests_file.read_text().splitlines())};bykey={(r['dataset'],r['dataset_index_zero_based']):r for r in cases}
run=pathlib.Path(load(job/'worker/campaign_location.json')['directory']);folder=run/'reference_screen';calls=[json.loads(l) for l in (folder/'requests.jsonl').open()];responses=[json.loads(l) for l in (folder/'responses.jsonl').open()];assert len(calls)==len(responses)==4 and {(r['repeat'],r['dataset'],r['index']) for r in responses}=={(repeat,k,i) for repeat in range(2) for k,i in bykey};scores=[];memo={}
for request,response in zip(calls,responses,strict=True):
 key=request['dataset'],request['index'];case=bykey[key];assert (request['repeat'],*key)==(response['repeat'],response['dataset'],response['index']);p=request['payload'];assert p['prompt']==case['prompt_token_ids']==original_requests[key]['prompt_token_ids'] and not p['add_special_tokens'];assert all(p[k]==v for k,v in case['sampling'].items())
 reply=response['reply'];assert len(reply['choices'])==1;choice=reply['choices'][0];ids=choice['token_ids'];assert ids and len(ids)<=case['sampling']['max_tokens'] and len(p['prompt'])+len(ids)<=32768 and choice['finish_reason'] in ('stop','length');assert reply['usage']['prompt_tokens']==len(p['prompt']) and reply['usage']['completion_tokens']==len(ids) and reply['usage']['prompt_tokens_details']['cached_tokens']==0
 task=data[key[0]][key[1]]
 if key[0]=='humaneval':
  code=code_answer(choice['text'],task)
  if code not in memo:memo[code]=sandbox(code,task,original['docker_image'])
  passed=memo[code]
 else:
  answer=numeric_answer(choice['text']);passed=answer is not None and answer==numeric_answer(task['answer'])
 scores.append(dict(repeat=request['repeat'],dataset=key[0],index=key[1],passed=bool(passed),native_passed=True,tokens=len(ids),finish_reason=choice['finish_reason'],original_token_sequence_identical=ids==reference[key]['token_ids']))
for label in ('before','after'):
 m=load(folder/(label+'.metrics.json'));assert parse_metrics(m['raw'])==m['metrics'];keys=[k for k in m['metrics'] if k.startswith('vllm:num_preemptions_total{')];assert keys and sum(m['metrics'][k] for k in keys)==0
config=load(run/'server_config.json');flags=config['vllm_extra_args'];assert flags[flags.index('--seed')+1]=='42' and '--enforce-eager' not in flags and (config['tensor_parallel'],config['pipeline_parallel'],config['data_parallel'],config['gpu_memory_utilization'])==(1,6,1,.8)
relative=pathlib.Path(config['native_server_log_path']).relative_to('/kaggle/working');raw=subprocess.check_output(['docker','run','--rm','--network','none','--cpuset-cpus','30-31','--cpus','2','--memory','1g','--entrypoint','/bin/cat','--mount',f'type=bind,source={run},target=/run,readonly',spec['image_id'],str(pathlib.Path('/run')/relative)]);log=d/'31b_reference_native_server_v1.log'
if log.exists():assert log.read_bytes()==raw
else:log.write_bytes(raw)
core=[line for line in raw.decode(errors='replace').splitlines() if 'Initializing a V1 LLM engine' in line];assert core and all(all(value in line for value in ['seed=42,','tensor_parallel_size=1,','pipeline_parallel_size=6,','dtype=torch.bfloat16,','quantization=compressed-tensors,']) for line in core)
losses=[dict(repeat=r['repeat'],dataset=r['dataset'],index=r['index']) for r in scores if not r['passed']];pairs={(r['repeat'],r['dataset'],r['index']):r['reply']['choices'][0] for r in responses};sources=[job/'receipt.json',specpath,pathlib.Path(spec['known_cases']),pathlib.Path(spec['reference_provenance']),oldjob,originalspec,requests_file,reference_file,folder/'requests.jsonl',folder/'responses.jsonl',folder/'before.metrics.json',folder/'after.metrics.json',run/'server_config.json',log]
result=dict(completed=True,promoted=False,full_quality_qualified=False,canary_passed=not losses,native_correct_candidate_incorrect=losses,responses=scores,original_exact_responses=sum(r['original_token_sequence_identical'] for r in scores),same_engine_token_repeats_match=all(pairs[0,k,i]['token_ids']==pairs[1,k,i]['token_ids'] for k,i in bykey),actual_engine_seed_verified=42,zero_preemptions=True,queue_wall_seconds=receipt['wall_seconds'],scope='Onlytwo originalstock-correct publiccases/tworepeats. Independent originalpublicanswer/HumanEval CPUgrading withoriginalsandboximage aftergeneration, exactsourceprompts/naturalcaps/seed preserved. NativePP6 originalcanonicalGPUmask/configured; noactualworkerUUIDRPC. No claim of full1501quality, actual32Koccupancy, speed orMirage gain; originalfullreference andpreviouslayoutfailures remainbinding.',source_sha256={str(p):sha(p) for p in sources})
(d/'31b_reference_closed_audit_v1.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:v for k,v in result.items() if k!='source_sha256'},indent=2))
