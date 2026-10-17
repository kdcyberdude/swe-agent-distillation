"""Reuse the closed medium PP3 experiment; separate prefill and decode timing."""
import hashlib,json,pathlib,statistics
root=pathlib.Path('/home/kd/Desktop/proj/gemma_swe');old=root/'benchmarks/inference_records/performance/mirage_20261015';d=root/'benchmarks/inference_records/performance/adk_inference_20m_20261016/preparation';read=lambda p:json.loads(p.read_text());sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
specpath=root/'benchmarks/training_perf/research/inference_qwen_pp3_20261015.json';spec=read(specpath);job=root/'benchmarks/results/training_perf/gpu_queue/jobs/qwen38-fp8-mtp4-medium-pp3-5090-screen-20261015-v1';receipt=read(job/'receipt.json');recovered=old/'implementation/qwen_pp3_screen_v1_recovered_comparisons.json';proof=read(recovered)
assert receipt['exit_code']==proof['controller_exit_code']==1 and not receipt['timed_out'] and proof['timing_samples_audited']==36 and proof['quality_probes_audited']==12 and proof['all_preemptions']==0 and not proof['promoted']
for row in proof['audited_files']:
 path=job/row['path'];assert path.stat().st_size==row['bytes'] and sha(path)==row['sha256'],path
auditpath=pathlib.Path(spec['baseline_audit']);assert sha(auditpath)==spec['baseline_audit_sha256'];baseline=pathlib.Path(spec['baseline_job']);baseaudit=read(auditpath)
for row in baseaudit['audited_files']:
 assert sha(baseline/row['path'])==row['sha256']
paths=[specpath,job/'receipt.json',recovered,pathlib.Path(__file__),auditpath];tables={};settings={};provenances={}
for phase,folder in [('native_before',baseline/'worker/model'),('pp3_5090',job/'worker/pp3_5090'),('native_after',job/'worker/stock_after')]:
 tables[phase]={};settings[phase]={};provenances[phase]={}
 for mode in ('greedy','sampled'):
  parent=folder/('sampled' if mode=='sampled' else '');provenance=parent/'provenance.json';p=read(provenance);paths.append(provenance);settings[phase][mode]=dict(config=p['config'],template=p['chat_template_kwargs'],sampling=p['sampling_parameters'],recorded_visible_devices=p.get('CUDA_VISIBLE_DEVICES'))
  assert p['chat_template_kwargs']['reasoning_effort']=='medium' and p['config']['max_model_len']==32768 and p['config']['speculative_config']==dict(method='mtp',num_speculative_tokens=4)
  provenances[phase][mode]=p
  if phase!='native_before':
   before=provenances['native_before'][mode]
   assert all(p[k]==before[k] for k in ('repo','revision','weights','model_config_sha256','versions','chat_template_kwargs','sampling_parameters'))
   c=dict(p['config']);b=dict(before['config']);assert c.pop('tensor_parallel_size')==b.pop('tensor_parallel_size')==1
   assert b.pop('pipeline_parallel_size')==6 and c.pop('pipeline_parallel_size')==(3 if phase=='pp3_5090' else 6) and c==b
  tables[phase][mode]={}
  for scenario in ('short','batch','long'):
   samples=[];prompts=parent/(scenario+'.prompts.json');paths.append(prompts)
   assert read(prompts)==read(baseline/'worker/model'/('sampled' if mode=='sampled' else '')/(scenario+'.prompts.json'))
   for repeat in range(3):
    path=parent/f'{scenario}.{repeat}.json';r=read(path);paths.append(path);assert r['repeat']==repeat and r['scenario']==scenario and r['preemptions']==0 and r['requested_output_tokens']==128
    assert len(r['replies'])==r['concurrency'] and r['output_tokens']==128*r['concurrency'] and abs(r['output_tokens_per_second']-r['output_tokens']/r['wall_seconds'])<1e-9
    rates=[]
    for reply in r['replies']:
     m=reply['metrics'];assert len(reply['token_ids'])==128 and m['num_generation_tokens']==128 and not m['num_preemptions'] and not m['is_corrupted'];rates.append(127/(m['last_token_ts']-m['first_token_ts']))
    assert abs(statistics.median(rates)-r['median_decode_tokens_per_second'])<1e-8
    assert r['mtp']['vllm:spec_decode_num_draft_tokens']>0 and 0<=r['mtp']['vllm:spec_decode_num_accepted_tokens']<=r['mtp']['vllm:spec_decode_num_draft_tokens']
    samples.append(r)
   fields=('wall_seconds','output_tokens_per_second','median_ttft_seconds','median_prefill_seconds','median_decode_tokens_per_second')
   tables[phase][mode][scenario]={k:statistics.median(r[k] for r in samples) for k in fields}
   tables[phase][mode][scenario]['MTP_accepted_fraction_range']=[min(r['mtp']['accepted_fraction'] for r in samples),max(r['mtp']['accepted_fraction'] for r in samples)]
 for mode in ('greedy','sampled'):
  current=settings[phase][mode];before=settings['native_before'][mode]
  assert current['template']==before['template'] and current['sampling']==before['sampling']
comparisons={}
for mode in ('greedy','sampled'):
 comparisons[mode]={}
 for scenario in ('short','batch','long'):
  candidate=tables['pp3_5090'][mode][scenario];a=tables['native_before'][mode][scenario];b=tables['native_after'][mode][scenario]
  comparisons[mode][scenario]=dict(descriptive_conservative_wall_rate_ratio=candidate['output_tokens_per_second']/max(a['output_tokens_per_second'],b['output_tokens_per_second']),descriptive_conservative_decode_rate_ratio=candidate['median_decode_tokens_per_second']/max(a['median_decode_tokens_per_second'],b['median_decode_tokens_per_second']),candidate_prefill_seconds=candidate['median_prefill_seconds'],native_prefill_seconds=[a['median_prefill_seconds'],b['median_prefill_seconds']])
 for phase in ('pp3_5090','stock_after'):
  q=proof['comparisons'][phase][mode]['quality_screen'];assert q['frozen_logprob_error_limit']==.0005 and not q['retained_model_screen_passed']
result=dict(completed=True,promoted=False,GPU_jobs_started=0,reused_prior_samples=54,prior_parser_failure_preserved=True,recovered_worker_files_SHA256_verified=len(proof['audited_files']),original_native_files_SHA256_verified=len(baseaudit['audited_files']),all_actual_prompts_and_full_policy_provenance_matched=True,original_reasoning_effort='medium',current_xhigh_comparison=False,full_quality_qualified=False,native_brackets_passed_frozen_model_screen=False,tables=tables,descriptive_comparisons=comparisons,recorded_configurations=settings,source_sha256={str(p):sha(p) for p in paths},scope='Existing closed medium/offline/default-compilation-era PP3/stock-after experiment only, not new xhigh/eager/API/quality-mode evidence. Recovered all36candidate/control timing records and12probes; reuse18original native timings after allbaseline/candidate file hashes and independent per-request127decode-token timing checks. Exact prompt bytes andall original checkpoint/version/sampling/template/config provenance matched, only declaredPP topology differs. Both candidate and freshnative fail frozen model screen; no quality-preserving speed or sole-cause attribution. Prefill/TTFT/decode are request metrics, not CUDA kernel or transport durations. MTP acceptance/output IDs differ, so rates are descriptive and not equal-target/draft-compute comparisons. No original request, sampled policy, precision, template, receipt or failure changed; no fullquality/final600s or persistentmegakernel claim.')
(d/'qwen_prior_PP3_closed_timing_audit_v2.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(prior_parser_failure_preserved=True,actual_files_checked=len(proof['audited_files'])+len(baseaudit['audited_files']),reused_timing_samples=54,long={k:v['long'] for k,v in comparisons.items()},new_GPU_jobs=0),indent=2))
