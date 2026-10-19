import hashlib,json,pathlib,sys
root=pathlib.Path('/home/kd/Desktop/proj/gemma_swe');perf=root/'benchmarks/training_perf';sys.path.insert(0,str(perf));from inference_adk_request_screen import matched
art=pathlib.Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016');d=root/'benchmarks/inference_records/performance/adk_inference_20m_20261016';q=root/'benchmarks/results/training_perf/gpu_queue/jobs';sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();load=lambda p:json.loads(p.read_text())
job=q/'adk-qwen-32k-native-first-token-repro-20261016-v1';receipt=load(job/'receipt.json');assert receipt['exit_code']==0 and not receipt['timed_out'];specpath=perf/'research/inference_adk_qwen_native_repro_20261016_v1.json';spec=load(specpath);prompts=load(pathlib.Path(spec['data']));modes={};first={};sources=[job/'receipt.json',specpath]
for mode in ('production','uncached','compiled_no_graphs'):
 worker=job/'worker'/mode;run=pathlib.Path(load(worker/'campaign_location.json')['directory']);p=run/'native_repro';rows=[json.loads(line) for line in (p/'responses.jsonl').read_text().splitlines()];calls=[json.loads(line) for line in (p/'requests.jsonl').read_text().splitlines()];result=load(p/'result.json')
 assert len(rows)==len(calls)==19 and rows[0]['repeat']=='warmup' and len(rows[0]['reply']['choices'][0]['token_ids'])==128
 for call in calls:
  assert call['payload']['prompt']==prompts['sessions'][call['session']]['turns'][0]['prompt_token_ids']
  assert call['payload']['temperature']==0 and call['payload']['seed']==42 and call['payload']['max_tokens']==(128 if call['repeat']=='warmup' else 1)
 repeats=[[r for r in rows if r['repeat']==i] for i in range(3)]
 assert all(len(r)==6 and matched(repeats[0],r) for r in repeats)
 assert all(r['reply']['usage']['prompt_tokens_details']['cached_tokens']==0 for cohort in repeats for r in cohort)
 assert result['within_engine_frozen_first_token_repeat_passed'] and result['warmup_mtp']['positions']==list(range(4)) and result['warmup_mtp']['spec_decode_num_draft_tokens']>0
 c=load(run/'server_config.json');flags=c['vllm_extra_args'];assert c['context_length']==32768 and c['pipeline_parallel']==6 and c['tensor_parallel']==1
 assert ('--no-enable-prefix-caching' in flags)==(mode=='uncached')
 if mode=='compiled_no_graphs':assert json.loads(flags[flags.index('--compilation-config')+1])==dict(mode=3,cudagraph_mode=0)
 modes[mode]=dict(within_engine_exact_repeated_pairs=12,cold_first_token_responses=18,warmup_mtp=result['warmup_mtp'],run=str(run));first[mode]=repeats[0];sources += [p/'requests.jsonl',p/'responses.jsonl',p/'result.json',run/'server_config.json']
cross={}
for mode in ('uncached','compiled_no_graphs'):
 errors=[]
 for a,b in zip(first['production'],first[mode],strict=True):
  p=a['reply']['choices'][0]['logprobs']['top_logprobs'][0];r=b['reply']['choices'][0]['logprobs']['top_logprobs'][0];differences=[p[k]-r[k] for k in sorted(p.keys()&r.keys())]
  errors.append(dict(session=a['session'],top5_sets_match=p.keys()==r.keys(),token_ids_match=a['reply']['choices'][0]['token_ids']==b['reply']['choices'][0]['token_ids'],common_logprob_differences=differences))
 cross[mode]=dict(frozen_cross_mode_match=matched(first['production'],first[mode]),pairs=errors)
result=dict(completed=True,within_engine_all_modes_passed=True,modes=modes,cross_fresh_engine_modes=cross,promoted=False,full_quality_qualified=False,
 scope='Three different fresh native engines, one per mode. Within-engine cold repeats exact in each. Cross-mode differences remain confounded by engine restart, so cache/graphs/weights/backbone/head causes are not identified. Warmup counter deltas and source-enforced zero preemptions retained in result; raw diagnostic metric scrapes were not saved by v1.',source_sha256={str(p):sha(p) for p in sources})
(d/'preparation/qwen_native_repro_closed_audit_v1.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(Qwen={k:v for k,v in result.items() if k!='source_sha256'})))

job=q/'adk-e2b-32k-uncached-api-functional-native030-20261016-v1';receipt=load(job/'receipt.json');assert receipt['exit_code']==1 and not receipt['timed_out'];run=pathlib.Path(load(job/'worker/campaign_location.json')['directory']);p=run/'functional';result=load(p/'result.json');records=[json.loads(line) for line in (p/'outputs.jsonl').read_text().splitlines()];outcomes=[json.loads(line) for line in (p/'outcomes.jsonl').read_text().splitlines()];calls=[json.loads(line) for line in (p/'requests.jsonl').read_text().splitlines()]
assert len(records)==len(outcomes)==len(calls)==result['examples']==30
losses=[dict(dataset=r['dataset'],index=r['index']) for r in outcomes if r['native_passed'] and not r['candidate_passed']]
assert losses==result['native_correct_candidate_incorrect']==[dict(dataset='gsm8k',index=408)]
assert not result['full_corpus_complete'] and not result['paired_no_regression_on_full_corpus'] and not result['promoted']
spec=load(perf/'research/inference_adk_e2b_api_functional_20261016_v1.json');inputs={(r['dataset'],r['index']):r for r in [json.loads(s) for s in pathlib.Path(spec['requests']).read_text().splitlines()]}
for row in calls:
 assert row['payload']['prompt']==inputs[row['dataset'],row['index']]['prompt_token_ids']
 assert row['rank']==spec['serving_gpu_uuids'].index(__import__('gpu_queue').UUIDS[row['index']%6])
assert result['metrics_before'] and result['metrics_after']
def preemptions(values):return sum(v for k,v in values.items() if k.startswith('vllm:num_preemptions_total{'))
assert preemptions(result['metrics_after'])==preemptions(result['metrics_before'])==0
loss=next(r for r in records if r['index']==408);stock=next(json.loads(line) for line in (pathlib.Path(spec['reference_generation'])/'stock-gpu0/outputs.jsonl').open() if json.loads(line)['dataset']=='gsm8k' and json.loads(line)['index']==408)
result={k:v for k,v in result.items() if not k.startswith('metrics_')};result.update(audited_complete_records=30,preemptions=0,queue_wall_seconds=receipt['wall_seconds'],
 loss_detail=dict(dataset='gsm8k',index=408,native_tokens=len(stock['token_ids']),candidate_tokens=len(loss['reply']['choices'][0]['token_ids']),native_finish=stock['finish_reason'],candidate_finish=loss['reply']['choices'][0]['finish_reason']),
 attribution='Reference used offline per-GPU batches of six at.8memory; API used one request per GPU at.9memory. Numerical batching/serving differences are confounded. This fails the retained reference but does not establish that independent-request concurrency caused the loss. No criterion relaxed; remaining1471examples not run.',
 source_sha256={str(f):sha(f) for f in (job/'receipt.json',p/'requests.jsonl',p/'outputs.jsonl',p/'outcomes.jsonl',p/'result.json')})
(d/'preparation/e2b_api_functional_closed_audit_v1.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(E2B={k:v for k,v in result.items() if k not in ('reference_sha256','source_sha256')})))
