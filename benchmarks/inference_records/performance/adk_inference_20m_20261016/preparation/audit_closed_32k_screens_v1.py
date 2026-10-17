import hashlib,json,pathlib,sys
root=pathlib.Path('/home/kd/Desktop/proj/gemma_swe');sys.path.insert(0,str(root/'benchmarks/training_perf'))
from inference_adk_request_screen import matched
from inference_adk_qwen_matched import metric_delta
art=pathlib.Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016');d=root/'benchmarks/inference_records/performance/adk_inference_20m_20261016';q=root/'benchmarks/results/training_perf/gpu_queue/jobs'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
load=lambda p:json.loads(p.read_text())
def check_job(name,exit_code):
    job=q/name;receipt=load(job/'receipt.json');assert receipt['exit_code']==exit_code and not receipt['timed_out']
    manifest=load(job/'job.json');assert manifest['gpus']==list(range(6))
    for name,digest in manifest['source_sha256'].items():assert sha(pathlib.Path(name))==digest,name
    return job
def location(worker):return pathlib.Path(load(worker/'campaign_location.json')['directory'])
def compare(left,right):
    assert len(left)==len(right)==18
    exact=sum(a['reply']['choices'][0]['token_ids']==b['reply']['choices'][0]['token_ids'] for a,b in zip(left,right,strict=True))
    first=[];cache_equal=True
    for a,b in zip(left,right,strict=True):
        assert (a['session'],a['turn'])==(b['session'],b['turn'])
        p=a['reply']['choices'][0]['logprobs']['top_logprobs'][0];r=b['reply']['choices'][0]['logprobs']['top_logprobs'][0]
        first.append(max((abs(p[k]-r[k]) for k in p.keys()&r.keys()),default=None))
        cache_equal &= a['reply']['usage']['prompt_tokens_details']['cached_tokens']==b['reply']['usage']['prompt_tokens_details']['cached_tokens']
    return dict(frozen_screen_passed=matched(left,right),identical_token_sequences=exact,pairs=18,all_cached_work_equal=cache_equal,
        first_token_common_logprob_errors=first,scope='First-token errors precede generated-continuation divergence. They do not identify a numerical cause.')

job=check_job('adk-e2b-32k-uncached-concurrency-native030-20261016-v1',0);run=location(job/'worker');screen=run/'request_screen'
specpath=pathlib.Path(load(job/'worker/provenance.json')['spec']['campaign_driver']).parent/'research/inference_adk_e2b_uncached_concurrency_20261016_v1.json'
spec=load(specpath);data=load(pathlib.Path(spec['data']));assert sha(pathlib.Path(spec['data']))==spec['data_sha256']
phases={name:load(screen/(name+'.json')) for name in ('serial_before','parallel_cold','serial_after','parallel_warm')}
requests=[json.loads(line) for line in (screen/'requests.jsonl').read_text().splitlines()];assert len(requests)==72
for row in requests:
    payload=row['payload'];assert payload['prompt']==data['sessions'][row['session']]['turns'][row['turn']]['prompt_token_ids']
    assert payload['temperature']==0 and payload['seed']==42 and payload['max_tokens']==payload['min_tokens']==128
for phase in phases.values():
    assert len(phase['responses'])==18 and matched(phases['serial_before']['responses'],phase['responses'])
    for row in phase['responses']:
        reply=row['reply'];assert reply['usage']['prompt_tokens_details']['cached_tokens']==0
        assert reply['usage']['prompt_tokens']==len(data['sessions'][row['session']]['turns'][row['turn']]['prompt_token_ids'])
        assert len(reply['choices'][0]['token_ids'])==reply['usage']['completion_tokens']==128
gain=min(phases[k]['wall_seconds'] for k in ('serial_before','serial_after'))/phases['parallel_cold']['wall_seconds']
assert load(screen/'comparison.json')['conservative_concurrency_gain']==gain
result=dict(passed=True,completed_responses=72,comparison_pairs=54,exact_token_and_top5_logprob_screen=True,all_cached_tokens_zero=True,
    conservative_native_concurrency_gain=gain,phase_wall_seconds={k:v['wall_seconds'] for k,v in phases.items()},promoted=False,full_quality_qualified=False,
    scope='Six independent native sticky replicas; same eighteen128-token real histories each phase. Aggregate concurrency only, no single-request/Mirage/ADK10minute gain. Short controller did not separately retain preemption counters; final qualification still requires them.',
    source_sha256={str(p):sha(p) for p in (job/'receipt.json',screen/'comparison.json',screen/'requests.jsonl',screen/'responses.jsonl')})
(d/'preparation/e2b_uncached_concurrency_closed_audit_v1.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(E2B=result)))

job=check_job('adk-qwen-32k-production-matched-native030-20261016-v1',1);phases={k:location(job/'worker'/k) for k in ('native_before','mirage','native_after')};result={}
for policy in ('greedy42','sampled42','sampled43'):
    rows={k:load(p/'matched_screen'/(policy+'.json')) for k,p in phases.items()}
    for value in rows.values():
        assert len(value['responses'])==18;assert metric_delta(value['metrics_before'],value['metrics_after'])==value['mtp']
    result[policy]=dict(native_brackets=compare(rows['native_before']['responses'],rows['native_after']['responses']),
        native_vs_mirage=compare(rows['native_before']['responses'],rows['mirage']['responses']),
        wall_seconds={k:v['wall_seconds'] for k,v in rows.items()},qualified_gain=None)
actual=phases['mirage']/'mirage';execution=load(actual/'execution.json');assert execution['passed'] and len(execution['delta'])==6
audited=0
for report in sorted((actual/'actual_inputs').glob('*/report.json')):
    state=load(report);before=load(actual/'before'/report.parent.name/'report.json')
    active={name for name,value in state['hits'].items() if value>before['hits'][name]}
    assert active and active=={r['name'] for r in state['layers'] if 'native_BF16_identical' in r}
    for row in state['layers']:
        if row['name'] not in active:continue
        assert row['finite'] and row['native_BF16_identical']
        assert row['candidate_error']['relative_l2']<=.01 and row['candidate_error']['max_error_over_reference_rms']<=.1
        audited+=1
assert audited==96
assert all(not r['native_brackets']['frozen_screen_passed'] and not r['native_vs_mirage']['frozen_screen_passed'] for r in result.values())
result=dict(completed=True,paired_frozen_screen_passed=False,policies=result,actual_input_states=audited,native_BF16_and_F64_passed=True,promoted=False,
    scope='All162 fixed128-token responses complete. Native brackets themselves fail all three policies; no production causal gain qualified. Earlier eager quality shards retain their separate scope. Do not admit expensive remaining functional shards as if this production gate passed.',
    source_sha256={str(p):sha(p) for p in [job/'receipt.json',job/'worker/comparison.json',actual/'execution.json']})
(d/'preparation/qwen_production_matched_closed_audit_v1.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(Qwen=result)))

job=check_job('adk-31b-32k-native-layout-screen-20261016-v3',1);result=load(job/'worker/comparison.json');times=result['phase_wall_seconds']
assert times['weighted_pp3']>max(times['native_before'],times['native_after']) and result['comparisons']['weighted_pp3']['conservative_gain'] is None
assert not result['native_brackets_match'] and '5090_tp2' in result['failures']
result.update(weighted_slower_than_both_controls=True,full_quality_admitted=False,retry_whole_suite=False,
    pair_failure_cause='Isolated local_settings normalization accepted two visible GPUs, but frozen runtime.serve still required exactly six and exported six GPU names. Pair failed before model load; no pair performance evidence.',
    source_sha256={str(p):sha(p) for p in (job/'receipt.json',job/'worker/comparison.json',job/'worker/failures.json')})
(d/'preparation/31b_native_layout_closed_audit_v3.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(Gemma31B=result)))
