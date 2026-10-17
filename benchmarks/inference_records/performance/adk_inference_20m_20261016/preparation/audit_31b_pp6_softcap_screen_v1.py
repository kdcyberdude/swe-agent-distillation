import hashlib,json,math,pathlib,subprocess,sys
import torch
root=pathlib.Path('/home/kd/Desktop/proj/gemma_swe');perf=root/'benchmarks/training_perf';d=root/'benchmarks/inference_records/performance/adk_inference_20m_20261016';prep=d/'preparation';q=root/'benchmarks/results/training_perf/gpu_queue/jobs';sys.path.insert(0,str(perf));sys.path.insert(0,'/tmp')
from inference_adk_31b_pp6_softcap_screen import contract,dispatch
from inference_adk_metrics import parse_metrics
from inference_adk_request_screen import matched
from retain_inference_evidence import retain
read=lambda p:json.loads(p.read_text());sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();job=q/'adk-31b-32k-pp6-softcap-screen-native030-20261017-v1';receipt=read(job/'receipt.json');assert not receipt['timed_out'];manifest=read(job/'job.json');specpath=pathlib.Path(manifest['command'][manifest['command'].index('--spec')+1]);spec=read(specpath);contract(spec)
for name,digest in manifest['source_sha256'].items():assert sha(pathlib.Path(name))==digest and sha(job/'sources'/digest)==digest
run=pathlib.Path(read(job/'worker/campaign_location.json')['directory']);folder=run/'pp6_softcap_screen';data=read(pathlib.Path(spec['data']));comparison=read(folder/'comparison.json');calls=list(map(json.loads,(folder/'requests.jsonl').read_text().splitlines()));replies=list(map(json.loads,(folder/'responses.jsonl').read_text().splitlines()));assert len(calls)==len(replies)==57;sources=[job/'receipt.json',job/'job.json',specpath,folder/'comparison.json',folder/'requests.jsonl',folder/'responses.jsonl',pathlib.Path(__file__)];phases={};counters={}
for phase,enabled in [('native_before',False),('mirage',True),('native_after',False)]:
 requests=[r for r in calls if r['phase']==phase];responses=[r for r in replies if r['phase']==phase];assert len(requests)==len(responses)==19
 assert [(r['warmup'],r['session'],r['turn']) for r in requests]==[(True,0,0)]+[(False,i,t) for t in range(3) for i in range(6)]
 for call,row in zip(requests,responses,strict=True):
  assert tuple(call[k] for k in ['phase','warmup','session','turn'])==tuple(row[k] for k in ['phase','warmup','session','turn'])
  prompt=data['sessions'][call['session']]['turns'][call['turn']]['prompt_token_ids'];assert call['payload']==dict(model=spec['overrides']['model'],prompt=prompt,add_special_tokens=False,temperature=0.,seed=42,max_tokens=128,min_tokens=128,ignore_eos=True,return_token_ids=True,return_tokens_as_token_ids=True,logprobs=5)
  usage=row['reply']['usage'];choice=row['reply']['choices'][0];assert usage['prompt_tokens']==len(prompt) and usage['completion_tokens']==len(choice['token_ids'])==128 and usage['prompt_tokens_details']['cached_tokens']==0 and row['before_ns']<row['after_ns']
  assert len(choice['logprobs']['top_logprobs'])==128 and all(len(logs)==5 and all(math.isfinite(v) for v in logs.values()) for logs in choice['logprobs']['top_logprobs'])
 p=folder/(phase+'.json');value=read(p);sources.append(p);assert value['responses']==responses[1:] and value['wall_seconds']>=(responses[-1]['after_ns']-responses[1]['before_ns'])/1e9-.001
 for a,b in zip(responses,responses[1:]):assert a['after_ns']<=b['before_ns']
 before=read(folder/(phase+'.selector_before.json'));after=read(folder/(phase+'.selector_after.json'))
 for rows in (before,after):
  assert len(rows)==6 and {r['rank'] for r in rows}==set(range(6))
  for row in rows:assert row['uuid']==spec['serving_gpu_uuids'][row['rank']].removeprefix('GPU-') and row['enabled'] is enabled and row['worker_class']=='PP6SoftcapMirageWorker' and row['eligible_layers']==int(row['rank']==5)
 counters[phase]=dispatch(before,after,enabled);sources.extend([folder/(phase+'.selector_before.json'),folder/(phase+'.selector_after.json')]);phases[phase]=value
 for label in ('before','after'):
  p=folder/(phase+'_'+label+'.metrics.json');value=read(p);parsed=parse_metrics(value['raw']);assert parsed.keys()==value['metrics'].keys() and all(v==value['metrics'][k] or math.isnan(v) and math.isnan(value['metrics'][k]) for k,v in parsed.items());keys=[k for k in parsed if k.startswith('vllm:num_preemptions_total{')];assert keys and all(parsed[k]==0 for k in keys);sources.append(p)
passed=True
for phase in ('mirage','native_after'):
 a,b=phases['native_before']['responses'],phases[phase]['responses'];passed &= matched(a,b) and all(x['reply']['choices'][0]['text']==y['reply']['choices'][0]['text'] and x['reply']['choices'][0]['finish_reason']==y['reply']['choices'][0]['finish_reason'] for x,y in zip(a,b,strict=True))
ratio=min(phases['native_before']['wall_seconds'],phases['native_after']['wall_seconds'])/phases['mirage']['wall_seconds'] if passed else None
assert comparison['paired_frozen_screen_passed']==passed and comparison['conservative_throughput_ratio']==ratio and comparison['device_counter_delta']==counters
audits=[]
if receipt['exit_code']==0:
 execution=run/'mirage/execution.json';assert read(execution)['passed'];sources.append(execution)
 paths=list((run/'mirage/actual_inputs').glob('gpu-*/report.json'));assert len(paths)==1
 report=read(paths[0]);assert report['uuid']==spec['serving_gpu_uuids'][5].removeprefix('GPU-') and report['rank']==5 and report['audit'] and len(report['layers'])==1
 tensor=paths[0].parent/'actual_logits.pt';values=torch.load(tensor,weights_only=True,map_location='cpu');x,native,candidate=values['x'],values['native'],values['candidate'];reference=torch.tanh((x.double()/30.).to(torch.bfloat16).double()).to(torch.bfloat16).double()*30.
 assert x.shape==native.shape==candidate.shape==(1,262144) and torch.isfinite(x).all() and torch.isfinite(candidate).all() and torch.equal(native.view(torch.int16),candidate.view(torch.int16)) and torch.equal(values['reference'],reference)
 delta=candidate.double()-reference;rel=(delta.norm()/reference.norm().clamp_min(1e-30)).item();rms=(delta.abs().max()/reference.square().mean().sqrt().clamp_min(1e-30)).item();assert rel<=.01 and rms<=.1
 audits.append(dict(uuid=report['uuid'],native_BF16_bit_identical=True,CPU_F64_relative_l2=rel,CPU_F64_max_error_over_reference_rms=rms,tensor_sha256=sha(tensor)));sources.extend(paths+[tensor])
config=read(run/'server_config.json');relative=pathlib.Path(config['native_server_log_path']).relative_to('/kaggle/working');raw=subprocess.check_output(['docker','run','--rm','--network','none','--cpuset-cpus','30-31','--cpus','2','--memory','1g','--entrypoint','/bin/cat','--mount',f'type=bind,source={run},target=/run,readonly',spec['image_id'],str(pathlib.Path('/run')/relative)]);log=prep/'31b_pp6_softcap_screen_native_server_v1.log'
if log.exists():assert log.read_bytes()==raw
else:log.write_bytes(raw)
lines=[l for l in raw.decode(errors='replace').splitlines() if 'Initializing a V1 LLM engine' in l];assert lines and all(all(s in l for s in ['seed=42,','tensor_parallel_size=1,','pipeline_parallel_size=6,','dtype=torch.bfloat16,','quantization=compressed-tensors,','enforce_eager=False,','max_seq_len=32768,','enable_prefix_caching=False,']) for l in lines);sources.extend([log,run/'server_config.json'])
result=dict(completed=True,promoted=False,paired_frozen_screen_passed=passed,conservative_throughput_ratio=ratio,phase_wall_seconds={k:v['wall_seconds'] for k,v in phases.items()},device_counter_delta=counters,actual_softcap_input_audits=audits,full_candidate_quality_qualified=False,final600second_comparison=False,queue_wall_seconds=receipt['wall_seconds'],source_sha256={str(p):sha(p) for p in sources},scope='SelectedexactBF16softcap inactualnativequalityPP6/compileddefaults. All57requests and54measuredresponsepayloads/work/actualUUIDselectors/nativezero/GPU5positive counters independentlychecked; frozenfulltoken/text/finish/top5/5e-4/cache0/rawpreempt0 comparison. Onsuccess oneactualGPU5 full262144logit snapshot independentlyreconstructs originalround-aware FP64 semanticreference and complete nativeBF16bits. Thisshortmeasurement isnotfullcandidate1501quality/final600s or a fullpersistentmegakernel. Any modeltime ratio is only thisinstrumentedsameenginehistoryscreen, not newactor/closedloopgain.')
(prep/'31b_pp6_softcap_screen_closed_audit_v1.json').write_text(json.dumps(result,indent=2)+'\n');retain(job,d/'31b_pp6_softcap_screen_v1/queue');retain(run,d/'31b_pp6_softcap_screen_v1/run');print(json.dumps({k:result[k] for k in ['paired_frozen_screen_passed','conservative_throughput_ratio','phase_wall_seconds','actual_softcap_input_audits','queue_wall_seconds']},indent=2))
