import hashlib,json,pathlib,sys
sys.path.insert(0,'/home/kd/Desktop/proj/gemma_swe/benchmarks/training_perf')
from inference_adk_pair_screen import controls
from inference_adk_request_screen import matched
from inference_adk_metrics import parse_metrics
root=pathlib.Path('/home/kd/Desktop/proj/gemma_swe');d=root/'benchmarks/inference_records/performance/adk_inference_20m_20261016/preparation';job=root/'benchmarks/results/training_perf/gpu_queue/jobs/adk-31b-32k-native-pair-screen-20261016-v1';specpath=root/'benchmarks/training_perf/research/inference_adk_31b_pair_screen_20261016_v1.json'
load=lambda p:json.loads(p.read_text());sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();spec=load(specpath);receipt=load(job/'receipt.json');assert receipt['exit_code']==0 and not receipt['timed_out']
for path,digest in load(job/'job.json')['source_sha256'].items():assert sha(pathlib.Path(path))==digest
reference=controls(spec);run=pathlib.Path(load(job/'worker/campaign_location.json')['directory']);result=load(run/'layout_screen/result.json');comparison=load(job/'worker/comparison.json');inputs=load(pathlib.Path(spec['data']))
requests=[json.loads(line) for line in (run/'layout_screen/requests.jsonl').read_text().splitlines()];responses=[json.loads(line) for line in (run/'layout_screen/responses.jsonl').read_text().splitlines()]
assert len(requests)==len(responses)==18 and result['responses']==responses
for request,response in zip(requests,responses,strict=True):
 assert (request['session'],request['turn'])==(response['session'],response['turn'])
 p=request['payload'];assert p['prompt']==inputs['sessions'][request['session']]['turns'][request['turn']]['prompt_token_ids']
 assert p['temperature']==0 and p['seed']==42 and p['max_tokens']==p['min_tokens']==128 and p['ignore_eos'] and not p['add_special_tokens']
 assert len(response['reply']['choices'][0]['token_ids'])==128
metrics={}
for name in ('before','after'):
 p=run/'layout_screen'/(name+'.metrics.json');row=load(p);assert parse_metrics(row['raw'])==row['metrics'];assert any(k.startswith('vllm:num_preemptions_total{') for k in row['metrics'])
 metrics[name]=sum(v for k,v in row['metrics'].items() if k.startswith('vllm:num_preemptions_total{'))
assert metrics['before']==metrics['after']==0
c=load(run/'server_config.json');assert len(c['gpu_names'])==2 and all('5090' in name for name in c['gpu_names'])
assert (c['tensor_parallel'],c['pipeline_parallel'],c['data_parallel'],c['context_length'],c['reserved_two_gpu_screen'])==(2,1,1,32768,True)
counts={name:sum(a['reply']['choices'][0]['token_ids']==b['reply']['choices'][0]['token_ids'] for a,b in zip(value['responses'],responses,strict=True)) for name,value in reference.items()}
assert comparison['qualified_gain'] is None and not comparison['frozen_model_screen_passed'] and comparison['descriptive_reference_time_ratio']<1
sources=[job/'job.json',job/'receipt.json',job/'worker/comparison.json',specpath,run/'layout_screen/result.json',run/'layout_screen/requests.jsonl',run/'layout_screen/responses.jsonl',run/'layout_screen/before.metrics.json',run/'layout_screen/after.metrics.json',run/'server_config.json']
audit=dict(completed=True,promoted=False,reject_slower_candidate=True,full_functional_quality_qualified=False,**{k:v for k,v in comparison.items() if k not in ['completed','promoted','full_functional_quality_qualified']},
 candidate_exact_token_sequences_vs_historical_controls=counts,queue_wall_seconds=receipt['wall_seconds'],original_prompt_payloads_verified=True,zero_preemptions=True,actual_visible_gpu_names=c['gpu_names'],source_sha256={str(p):sha(p) for p in sources},
 audit_scope='Only missing two-5090 TP2/PP1 branch. It fits and serves all18fixed real actor histories but is slower than both saved native TP2/PP3 controls and fails frozen model screen. Controls are historical, not new timing brackets. No duplicate weighted/control run; no final600s/fullfunctional admission or Mirage/megakernel gain.')
(d/'31b_pair_closed_audit_v1.json').write_text(json.dumps(audit,indent=2)+'\n');print(json.dumps({k:v for k,v in audit.items() if k!='source_sha256'},indent=2))
