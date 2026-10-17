import hashlib,json,pathlib,subprocess,sys
root=pathlib.Path('/home/kd/Desktop/proj/gemma_swe');perf=root/'benchmarks/training_perf';d=root/'benchmarks/inference_records/performance/adk_inference_20m_20261016/preparation';sys.path.insert(0,str(perf))
from inference_adk_request_screen import matched
from inference_adk_metrics import parse_metrics
load=lambda p:json.loads(p.read_text());sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
job=root/'benchmarks/results/training_perf/gpu_queue/jobs/adk-e2b-32k-uncached-concurrency-native030-20261016-v2';specpath=perf/'research/inference_adk_e2b_uncached_concurrency_20261016_v2.json';spec=load(specpath);receipt=load(job/'receipt.json');assert receipt['exit_code']==0 and not receipt['timed_out']
for p,digest in load(job/'job.json')['source_sha256'].items():assert sha(pathlib.Path(p))==digest
assert sha(pathlib.Path(spec['data']))==spec['data_sha256'];data=load(pathlib.Path(spec['data']));run=pathlib.Path(load(job/'worker/campaign_location.json')['directory']);folder=run/'request_screen';declared=load(folder/'comparison.json');config=load(run/'server_config.json');requests=[json.loads(l) for l in (folder/'requests.jsonl').open()];responses=[json.loads(l) for l in (folder/'responses.jsonl').open()];assert len(requests)==len(responses)==72
names=('serial_before','parallel_cold','serial_after','parallel_warm');phases={n:load(folder/(n+'.json')) for n in names};expected=[(i,t) for t in range(3) for i in range(6)];ordered=[];sizes=[]
for name in names:
 rows=phases[name]['responses'];assert [(r['session'],r['turn']) for r in rows]==expected;ordered += [dict(phase=name,**r) for r in rows];assert phases[name]['wall_seconds']>0
assert ordered==responses
for request,response in zip(requests,responses,strict=True):
 assert (request['phase'],request['session'],request['turn'])==(response['phase'],response['session'],response['turn']);i,t=request['session'],request['turn'];prompt=data['sessions'][i]['turns'][t]['prompt_token_ids'];p=request['payload'];assert p==dict(model=config['model'],prompt=prompt,add_special_tokens=False,temperature=0.,seed=42,max_tokens=128,min_tokens=128,ignore_eos=True,return_token_ids=True,return_tokens_as_token_ids=True,logprobs=5)
 reply=response['reply'];assert len(reply['choices'])==1 and len(reply['choices'][0]['token_ids'])==reply['usage']['completion_tokens']==128 and reply['usage']['prompt_tokens']==len(prompt) and reply['usage']['prompt_tokens_details']['cached_tokens']==0 and len(prompt)+128<=32768;assert response['after_ns']>response['before_ns'];sizes.append(len(prompt))
pairs={n:matched(phases['serial_before']['responses'],phases[n]['responses'],cache=True) for n in names[1:]};assert all(pairs.values()) and declared['passed']
max_delta=0.
for n in names[1:]:
 for a,b in zip(phases['serial_before']['responses'],phases[n]['responses'],strict=True):
  x,y=a['reply']['choices'][0],b['reply']['choices'][0];assert x['text']==y['text'] and x['finish_reason']==y['finish_reason']
  for u,v in zip(x['logprobs']['top_logprobs'],y['logprobs']['top_logprobs'],strict=True):
   assert len(u)==len(v)==5;max_delta=max(max_delta,max(abs(u[k]-v[k]) for k in u))
for label in ('preemption_before','preemption_after'):
 m=load(run/(label+'.metrics.json'));assert parse_metrics(m['raw'])==m['metrics'];keys=[k for k in m['metrics'] if k.startswith('vllm:num_preemptions_total{')];assert keys and sum(m['metrics'][k] for k in keys)==0
flags=config['vllm_extra_args'];assert flags[flags.index('--seed')+1]=='42' and flags[flags.index('--max-num-seqs')+1]=='6' and '--no-enable-prefix-caching' in flags and '--kv-sharing-fast-prefill' not in flags and '--worker-cls' not in flags and '--enforce-eager' not in flags;assert (config['tensor_parallel'],config['pipeline_parallel'],config['data_parallel'],config['context_length'],config['gpu_memory_utilization'])==(1,1,6,32768,.8)
relative=pathlib.Path(config['native_server_log_path']).relative_to('/kaggle/working');raw=subprocess.check_output(['docker','run','--rm','--network','none','--cpuset-cpus','30-31','--cpus','2','--memory','1g','--entrypoint','/bin/cat','--mount',f'type=bind,source={run},target=/run,readonly',spec['image_id'],str(pathlib.Path('/run')/relative)]);log=d/'e2b_uncached_concurrency_v2_native.log'
if log.exists():assert log.read_bytes()==raw
else:log.write_bytes(raw)
core=[line for line in raw.decode(errors='replace').splitlines() if 'Initializing a V1 LLM engine' in line];assert core and all('seed=42,' in line and 'dtype=torch.bfloat16,' in line for line in core)
walls={n:phases[n]['wall_seconds'] for n in names};assert walls==declared['phase_wall_seconds'];gain=min(walls['serial_before'],walls['serial_after'])/max(walls['parallel_cold'],walls['parallel_warm']);assert abs(gain-declared['conservative_concurrency_gain'])<1e-12
paths=[specpath,job/'receipt.json',job/'job.json',log,run/'server_config.json',run/'preemption_before.metrics.json',run/'preemption_after.metrics.json',folder/'requests.jsonl',folder/'responses.jsonl',folder/'comparison.json']+[folder/(n+'.json') for n in names]
audit=dict(passed=True,completed_responses=72,comparison_pairs=pairs,exact_token_and_top5_logprob_screen=True,maximum_top5_logprob_delta=max_delta,all_cached_tokens_zero=True,zero_preemptions=True,actual_engine_seed_in_native_logs=42,prompt_token_range=[min(sizes),max(sizes)],conservative_native_concurrency_gain=gain,phase_wall_seconds=walls,promoted=False,full_quality_qualified=False,queue_wall_seconds=receipt['wall_seconds'],scope='Same unchanged original six real histories/three growing turns/fixed128 tokens across four phases; independent payload, response, raw metrics and actual seed42/BF16 native log audit. Native aggregate independent-request throughput only, not Mirage, individual-request latency, final600s or closed-loop tool quality. Configured maxseq6 with one in-flight request per stickyGPU; general HTTP batching remains quality-rejected. Explicit configured UUID mask; actual perworker UUID not instrumented.',source_sha256={str(p):sha(p) for p in paths})
(d/'e2b_uncached_concurrency_closed_audit_v2.json').write_text(json.dumps(audit,indent=2)+'\n');print(json.dumps({k:v for k,v in audit.items() if k!='source_sha256'},indent=2))
