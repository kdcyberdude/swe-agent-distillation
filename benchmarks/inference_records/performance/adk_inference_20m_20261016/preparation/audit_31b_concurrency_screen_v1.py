import hashlib,json,math,pathlib,subprocess,sys
root=pathlib.Path('/home/kd/Desktop/proj/gemma_swe');perf=root/'benchmarks/training_perf';d=root/'benchmarks/inference_records/performance/adk_inference_20m_20261016';prep=d/'preparation';q=root/'benchmarks/results/training_perf/gpu_queue/jobs';sys.path.insert(0,str(perf));sys.path.insert(0,'/tmp')
from inference_adk_31b_concurrency_screen import contract
from inference_adk_metrics import parse_metrics
from inference_adk_request_screen import matched
from retain_inference_evidence import retain
read=lambda p:json.loads(p.read_text());sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
job=q/'adk-31b-32k-concurrency2-screen-native030-20261017-v1';receipt=read(job/'receipt.json');manifest=read(job/'job.json');specpath=pathlib.Path(manifest['command'][manifest['command'].index('--spec')+1]);spec=read(specpath);contract(spec)
for name,digest in manifest['source_sha256'].items():assert sha(pathlib.Path(name))==digest and sha(job/'sources'/digest)==digest
run=pathlib.Path(read(job/'worker/campaign_location.json')['directory']);folder=run/'concurrency_screen';data=read(pathlib.Path(spec['data']));sources=[job/'receipt.json',job/'job.json',specpath,pathlib.Path(__file__)]
try:
 comparison=read(folder/'comparison.json');calls=list(map(json.loads,(folder/'requests.jsonl').read_text().splitlines()));replies=list(map(json.loads,(folder/'responses.jsonl').read_text().splitlines()));assert len(calls)==len(replies)==57
 sources.extend([folder/'comparison.json',folder/'requests.jsonl',folder/'responses.jsonl',folder/'actual_workers.json']);phases={};peaks={}
 workers=read(folder/'actual_workers.json');assert len(workers)==6 and [r['uuid'] for r in workers]==spec['serving_gpu_uuids'] and [r['rank'] for r in workers]==list(range(6)) and all(r['name']==f'VLLM::Worker_PP{r["rank"]}' for r in workers)
 key=lambda r:(r['warmup'],r['session'],r['turn'])
 for phase in ('serial_before','concurrent2','serial_after'):
  requests=[r for r in calls if r['phase']==phase];responses=[r for r in replies if r['phase']==phase];lookup={key(r):r for r in responses};assert len(lookup)==len(requests)==19
  assert [key(r) for r in requests]==[(True,0,0)]+[(False,i,t) for t in range(3) for i in range(6)]
  for call in requests:
   row=lookup[key(call)];prompt=data['sessions'][call['session']]['turns'][call['turn']]['prompt_token_ids'];assert call['payload']==dict(model=spec['overrides']['model'],prompt=prompt,add_special_tokens=False,temperature=0.,seed=42,max_tokens=128,min_tokens=128,ignore_eos=True,return_token_ids=True,return_tokens_as_token_ids=True,logprobs=5)
   usage=row['reply']['usage'];choice=row['reply']['choices'][0];assert usage['prompt_tokens']==len(prompt) and usage['completion_tokens']==len(choice['token_ids'])==128 and usage['prompt_tokens_details']['cached_tokens']==0 and row['before_ns']<row['after_ns']
   assert len(choice['logprobs']['top_logprobs'])==128 and all(len(logs)==5 and all(math.isfinite(v) for v in logs.values()) for logs in choice['logprobs']['top_logprobs'])
  measured=[lookup[key(r)] for r in requests if not r['warmup']];p=folder/(phase+'.json');value=read(p);sources.append(p);assert value['responses']==measured
  assert value['wall_seconds']>=(max(r['after_ns'] for r in measured)-min(r['before_ns'] for r in measured))/1e9-.001
  active=peak=0
  for _,delta in sorted([(r['before_ns'],1) for r in measured]+[(r['after_ns'],-1) for r in measured]):active+=delta;peak=max(peak,active)
  assert peak==(2 if phase=='concurrent2' else 1) and active==0;peaks[phase]=peak;phases[phase]=value
  for label in ('before','after'):
   p=folder/(phase+'_'+label+'.metrics.json');value=read(p);parsed=parse_metrics(value['raw']);assert parsed.keys()==value['metrics'].keys() and all(v==value['metrics'][k] or math.isnan(v) and math.isnan(value['metrics'][k]) for k,v in parsed.items());keys=[k for k in parsed if k.startswith('vllm:num_preemptions_total{')];assert keys and all(parsed[k]==0 for k in keys);sources.append(p)
 def equal(a,b):return matched(a,b) and all(x['reply']['choices'][0]['text']==y['reply']['choices'][0]['text'] and x['reply']['choices'][0]['finish_reason']==y['reply']['choices'][0]['finish_reason'] for x,y in zip(a,b,strict=True))
 passed=all(equal(phases['serial_before']['responses'],phases[p]['responses']) for p in ('concurrent2','serial_after'));ratio=min(phases['serial_before']['wall_seconds'],phases['serial_after']['wall_seconds'])/phases['concurrent2']['wall_seconds'] if passed else None
 assert comparison['paired_frozen_screen_passed']==passed and comparison['conservative_concurrency_gain']==ratio and receipt['exit_code']==(0 if passed else 1) and not receipt['timed_out']
 differences=[]
 for phase in ('concurrent2','serial_after'):
  for a,b in zip(phases['serial_before']['responses'],phases[phase]['responses'],strict=True):
   if not equal([a],[b]):differences.append(dict(phase=phase,session=a['session'],turn=a['turn'],tokens_identical=a['reply']['choices'][0]['token_ids']==b['reply']['choices'][0]['token_ids']))
 config=read(run/'server_config.json');relative=pathlib.Path(config['native_server_log_path']).relative_to('/kaggle/working');raw=subprocess.check_output(['docker','run','--rm','--network','none','--cpuset-cpus','30-31','--cpus','2','--memory','1g','--entrypoint','/bin/cat','--mount',f'type=bind,source={run},target=/run,readonly',spec['image_id'],str(pathlib.Path('/run')/relative)]);log=prep/'31b_concurrency2_screen_native_server_v1.log'
 if log.exists():assert log.read_bytes()==raw
 else:log.write_bytes(raw)
 lines=[l for l in raw.decode(errors='replace').splitlines() if 'Initializing a V1 LLM engine' in l];assert len(lines)==1 and all(s in lines[0] for s in ['seed=42,','tensor_parallel_size=1,','pipeline_parallel_size=6,','dtype=torch.bfloat16,','quantization=compressed-tensors,','enforce_eager=False,','max_seq_len=32768,','enable_prefix_caching=False,']);sources.extend([log,run/'server_config.json'])
 result=dict(completed=True,promoted=False,paired_frozen_screen_passed=passed,serial_repeats_passed=equal(phases['serial_before']['responses'],phases['serial_after']['responses']),conservative_concurrency_gain=ratio,phase_wall_seconds={k:v['wall_seconds'] for k,v in phases.items()},measured_responses=54,warmup_responses=3,independent_HTTP_request_peaks=peaks,frozen_gate_differences=differences,full_quality_qualified=False,final600second_comparison=False,queue_wall_seconds=receipt['wall_seconds'],source_sha256={str(p):sha(p) for p in sources},scope='Independently checked actual57payloads/coverage/fixed128/top5/uncachedwork/rawzero-preemptions/canonicalPP6UUIDs/configuration/HTTPintervals and allstrict outputgates. Onlypassing frozenwork permits aggregate independentrequest speed ratio. Native scheduling only, not Mirage or fullpersistentmegakernel, full1501 functional quality or final600s actor comparison. Failed frozen gate receives no matchedquality speed credit and no automaticfullcorpus retry.')
 (prep/'31b_concurrency2_screen_closed_audit_v1.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:v for k,v in result.items() if k not in ['source_sha256']},indent=2))
finally:
 retain(job,d/'31b_concurrency2_screen_v1/queue');retain(run,d/'31b_concurrency2_screen_v1/run')
