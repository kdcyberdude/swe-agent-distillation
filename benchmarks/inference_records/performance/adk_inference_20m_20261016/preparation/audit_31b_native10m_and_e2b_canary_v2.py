import hashlib,json,math,pathlib,subprocess,sys
root=pathlib.Path('/home/kd/Desktop/proj/gemma_swe');perf=root/'benchmarks/training_perf';d=root/'benchmarks/inference_records/performance/adk_inference_20m_20261016';prep=d/'preparation';q=root/'benchmarks/results/training_perf/gpu_queue/jobs';sys.path.insert(0,str(perf));sys.path.insert(0,'/tmp')
from inference_adk_metrics import parse_metrics
from inference_quality import numeric_answer
from retain_inference_evidence import retain
read=lambda p:json.loads(p.read_text());sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def closed(label):
 job=q/label;receipt=read(job/'receipt.json');assert receipt['exit_code']==0 and not receipt['timed_out']
 manifest=read(job/'job.json');assert manifest['gpus']==list(range(6))
 for name,digest in manifest['source_sha256'].items():assert sha(pathlib.Path(name))==digest and sha(job/'sources'/digest)==digest
 location=read(job/'worker/campaign_location.json');run=pathlib.Path(location['directory']);spec=read(pathlib.Path(manifest['command'][manifest['command'].index('--spec')+1]));assert location['spec_sha256']==sha(pathlib.Path(manifest['command'][manifest['command'].index('--spec')+1]))
 return job,receipt,run,spec
def native_log(run,spec,name):
 config=read(run/'server_config.json');relative=pathlib.Path(config['native_server_log_path']).relative_to('/kaggle/working')
 raw=subprocess.check_output(['docker','run','--rm','--network','none','--cpuset-cpus','30-31','--cpus','2','--memory','1g','--entrypoint','/bin/cat','--mount',f'type=bind,source={run},target=/run,readonly',spec['image_id'],str(pathlib.Path('/run')/relative)])
 path=prep/name
 if path.exists():assert path.read_bytes()==raw
 else:path.write_bytes(raw)
 lines=[l for l in raw.decode(errors='replace').splitlines() if 'Initializing a V1 LLM engine' in l]
 assert lines and all(all(s in l for s in ['seed=42,','dtype=torch.bfloat16,','max_seq_len=32768,','enable_prefix_caching=False,']) for l in lines)
 return path,lines
job,receipt,run,spec=closed('adk-31b-32k-qualified-native10m-native030-20261017-v1')
from inference_adk_31b_qualified_native_10m import contract
contract(spec);path=d/'ten_minute/readout10_31b_qualified_native_v1.json';r=read(path)
for name,digest in r['evidence_sha256'].items():assert sha(pathlib.Path(name))==digest
assert r['valid_10minute_workload'] and r['seconds']==600 and r['summary']['budget_minutes']==10 and r['summary']['errors']==0
assert r['hardware']['all_six_DRAM_PCIe_coverage_passed'] and r['power_energy']['min_power_coverage']>=.995
assert r['request_metrics']['completed_call_latency_counter_join'] and r['request_metrics']['completed_provider_calls']==49
log,lines=native_log(run,spec,'31b_qualified_native10m_native_server_v1.log');assert all('tensor_parallel_size=1,' in l and 'pipeline_parallel_size=6,' in l and "quantization=compressed-tensors," in l for l in lines)
samples=run/'performance/server_metrics.jsonl';count=0
for line in samples.open():
 row=json.loads(line)
 if 'metrics' not in row:continue
 values=row['metrics'];preempt=[v for k,v in values.items() if k.startswith('vllm:num_preemptions_total{')];assert preempt and all(v==0 for v in preempt);count+=1
assert count>=590
intervals=[];sources=[job/'receipt.json',job/'job.json',path,samples,log,pathlib.Path(__file__),pathlib.Path(spec['native_full_quality']),pathlib.Path(spec['native_full_spec'])]
for p in sorted((run/'episodes').glob('*/provider_calls.jsonl')):
 rows=[json.loads(l) for l in p.open()];ends={r['call_id']:r for r in rows if r['type'] in ('finish','error')}
 for row in rows:
  if row['type']=='start':intervals.append((row['model_started_ns'],ends[row['call_id']]['finished_ns']))
 sources.append(p)
for a,b in zip(sorted(intervals),sorted(intervals)[1:]):assert a[1]<=b[0]
proof=dict(completed=True,native_full_quality_qualified=True,valid_real_600second_actor_window=True,final_native_baseline=True,Mirage_candidate_qualified=False,full_three_model_milestone_complete=False,
 actual_source_budget_minutes=10,seconds=600,all_six_hardware_coverage=True,raw_preemption_scrapes=count,zero_preemptions=True,one_global_inflight_request=True,
 request_metrics={k:v for k,v in r['request_metrics'].items() if not k.startswith('server_endpoint')},context=r['context'],useful_matrix_MFU_reference_bounds_percent=[r['useful_matrix_MFU']['BF16_reference_pct_lower'],r['useful_matrix_MFU']['BF16_reference_pct_upper']],
 six_board_mean_watts=r['power_energy']['sum_mean_board_watts'],observed_board_energy_joules=r['power_energy']['observed_power_integral_joules'],source_sha256={str(p):sha(p) for p in sources},
 scope='Actual10minute sourcebudget and600s postreadiness actor/hardware interval, not a slice of a20minrun. Complete independentlyqualified nativePP6 B1 serving/source/checkpoint/quality binding preserved. Original actor sampling0.2/topP.95/thinkingbudget4096 staysunchanged; frozen fullfunctional corpus is the separate originalgreedy policy. One completed/unresolved SWEtask doesnot establish taskaccuracy or candidatequality. Matrix-MFU uses accepted usefulwork/originalBF16 FP32accumulate reference, excludes scalar/rejected work and bounds partial requests; itisnot physicalutilization. No Mirage or fullpersistent megakernel claim.')
(prep/'31b_qualified_native10m_closed_audit_v1.json').write_text(json.dumps(proof,indent=2)+'\n');retain(job,d/'31b_qualified_native10m_v1/queue');retain(run,d/'31b_qualified_native10m_v1/run');print(json.dumps({k:proof[k] for k in ['valid_real_600second_actor_window','request_metrics','context','six_board_mean_watts']}))
job,receipt,run,spec=closed('adk-e2b-32k-eager-known-canary-native030-20261017-v2')
from inference_adk_e2b_functional import contract as original_contract
from inference_adk_e2b_eager_canary import INDICES
data,inputs,stock,scores=original_contract(spec);folder=run/'eager_canary';identity=run/'e2b_identity';mapping=read(identity/'verified_mapping.json');owners=read(identity/'nvml_processes.json');reports=[read(p) for p in sorted(identity.glob('GPU-*.json'))];assert len(reports)==6
for report in reports:
 matches=[r for r in owners if r['uuid']==report['uuid'] and r['namespace_pids'][-1]==report['pid']];assert len(matches)==1
 ranks=[int(r['title'].split('_DP')[1]) for r in report['lineage'] if r['title'].startswith('VLLM::EngineCore_DP')];assert len(ranks)==1
 row=next(r for r in mapping['actual_workers'] if r['rank']==ranks[0]);assert row['uuid']==report['uuid'] and row['pid']==matches[0]['pid'] and row['container_pid']==report['pid']
assert mapping['configured_CUDA_UUID_mask']==spec['serving_gpu_uuids'] and [r['uuid'] for r in mapping['actual_workers']]==spec['serving_gpu_uuids']
calls=[json.loads(l) for l in (folder/'requests.jsonl').open()];replies=[json.loads(l) for l in (folder/'responses.jsonl').open()];stored=[json.loads(l) for l in (folder/'grades.jsonl').open()];assert [r['index'] for r in calls]==INDICES and len(replies)==len(stored)==6
byindex={r['index']:r for r in inputs if r['dataset']=='gsm8k'};losses=[];graded=[]
from gpu_queue import UUIDS
for call in calls:
 i=call['index'];reply=next(r for r in replies if r['index']==i);choice=reply['reply']['choices'][0];payload=call['payload'];rank=call['rank'];assert reply['rank']==rank and reply['repeat']==call['repeat']==0
 assert mapping['actual_workers'][rank]['uuid']==UUIDS[i%6] and call['physical_gpu']==i%6
 assert payload==dict(model=spec['overrides']['model'],prompt=byindex[i]['prompt_token_ids'],add_special_tokens=False,temperature=0.,seed=42,max_tokens=512,return_token_ids=True)
 usage=reply['reply']['usage'];assert usage['prompt_tokens']==len(payload['prompt']) and usage['completion_tokens']==len(choice['token_ids']) and usage['prompt_tokens_details']['cached_tokens']==0 and 0<len(choice['token_ids'])<=512 and choice['finish_reason'] in ('stop','length')
 passed=numeric_answer(choice['text'])==numeric_answer(data['gsm8k'][i]['answer']);saved=next(r for r in stored if r['index']==i);assert scores['gsm8k',i] and saved['candidate_passed']==passed
 assert saved['token_identical_to_original']==(choice['token_ids']==stock['gsm8k',i]['token_ids'])
 graded.append(dict(index=i,physical_gpu=i%6,DP_rank=rank,passed=passed,generated_tokens=len(choice['token_ids']),finish_reason=choice['finish_reason']))
 if not passed:losses.append(dict(repeat=0,index=i))
for label in ('before','after'):
 value=read(folder/(label+'.metrics.json'));parsed=parse_metrics(value['raw']);assert parsed.keys()==value['metrics'].keys() and all(v==value['metrics'][k] or math.isnan(v) and math.isnan(value['metrics'][k]) for k,v in parsed.items());assert all(v==0 for k,v in parsed.items() if k.startswith('vllm:num_preemptions_total{'))
result=read(folder/'result.json');assert losses==result['native_correct_candidate_incorrect']==[dict(repeat=0,index=408),dict(repeat=0,index=85)] and not result['short_gate_passed'] and result['completed_responses']==6
log,lines=native_log(run,spec,'e2b_eager_known_canary_v2_native_server_v1.log')
sources=[job/'receipt.json',job/'job.json',folder/'result.json',folder/'requests.jsonl',folder/'responses.jsonl',folder/'grades.jsonl',folder/'before.metrics.json',folder/'after.metrics.json',identity/'nvml_raw.txt',identity/'nvml_processes.json',identity/'verified_mapping.json',identity/'collective_rpc.json',*identity.glob('GPU-*.json'),log,pathlib.Path(__file__)]
proof=dict(completed=True,canary_quality_passed=False,full_quality_qualified=False,actual_native_worker_UUID_PID_DP_rank_verified=True,observed_order_matches_configured_mask=True,completed_responses=6,unrun_repeat_responses=6,native_correct_candidate_incorrect=losses,independent_grades=graded,zero_preemptions=True,queue_wall_seconds=receipt['wall_seconds'],source_sha256={str(p):sha(p) for p in sources},scope='Strong actualnativeworker/rank/UUID/PID evidence succeeds before all6unchanged originalphysical canaries. New eager42 policy losesboth408and85; fourothercanaries pass. Stops beforesecondround/full1501/72history/final600s. Thisnewloss occurswithverifiedcorrectrouting; no retrospectiveclaim about earlierunobservedworkerUUIDs. No qualitygate/precision/cap/seed waiver; no furtherAPIretryautomaticallyadmitted. Read-only identityextension overrides no native arithmetic method; existingeager0/compiled42/API/offline controls remainbinding.')
(prep/'e2b_eager_known_canary_closed_audit_v2.json').write_text(json.dumps(proof,indent=2)+'\n');retain(job,d/'e2b_eager_known_canary_v2/queue');retain(run,d/'e2b_eager_known_canary_v2/run');print(json.dumps(proof['independent_grades']))
