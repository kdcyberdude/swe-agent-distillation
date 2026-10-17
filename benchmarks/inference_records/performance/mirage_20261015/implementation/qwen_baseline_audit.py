from pathlib import Path
import hashlib,json,math,statistics,sys
sys.path.insert(0,str(Path.cwd()/'benchmarks/training_perf'))
from inference_qwen import mtp_delta
job=Path(sys.argv[1]);dest=Path(sys.argv[2]);receipt=json.loads((job/'receipt.json').read_text());assert receipt['exit_code']==0
w=job/'worker';assert json.loads((w/'completion.json').read_text())['completed'] is True
m=w/'model';assert json.loads((m/'measurements_complete.json').read_text())=={'timing_samples':18,'quality_probes':6,'quality_cap':8192,'thinking_effort':'medium','mtp_k':4}
def read(p):return json.loads(p.read_text())
report={'job':str(job.resolve()),'scope':'Native compatibility baseline; fixed128-output throughput includes prefill/scheduling and reasoning tokens. Six natural-EOS probes are a diagnostic, not general quality qualification.','modes':{},'promoted':False}
for mode,d in [('greedy',m),('sampled',m/'sampled')]:
 p=read(d/'provenance.json');c=p['config'];assert c['speculative_config']=={'method':'mtp','num_speculative_tokens':4};assert c['kv_cache_dtype']=='auto' and c['max_model_len']==32768 and c['dtype']=='bfloat16';assert p['chat_template_kwargs']=={'enable_thinking':True,'reasoning_effort':'medium','preserve_thinking':True}
 assert p['sampling_parameters']==({'temperature':0,'seed':42} if mode=='greedy' else {'temperature':1.,'top_p':.95,'top_k':20,'min_p':0.,'presence_penalty':0.,'repetition_penalty':1.,'seed':42})
 rows=[]
 for name,length,count in [('short',1024,1),('batch',4096,6),('long',31488,1)]:
  prompts=read(d/f'{name}.prompts.json');assert len(prompts)==count and all(len(x['prompt_token_ids'])==length for x in prompts)
  samples=[read(d/f'{name}.{r}.json') for r in range(3)]
  for r,x in enumerate(samples):
   assert [x[k] for k in ['repeat','prompt_tokens','concurrency','requested_output_tokens','output_tokens','preemptions']]==[r,length,count,128,count*128,0]
   assert len(x['replies'])==count and all(len(a['token_ids'])==128 for a in x['replies']);assert math.isfinite(x['wall_seconds']) and x['wall_seconds']>0
   assert math.isclose(x['output_tokens_per_second'],count*128/x['wall_seconds'],rel_tol=1e-9)
   metrics=read(d/f'{name}.{r}.metrics.json');assert mtp_delta(metrics['before'],metrics['after'])==x['mtp']
  rows.append({'scenario':name,'wall_output_tokens_per_second':statistics.median(x['output_tokens_per_second'] for x in samples),'median_ttft_seconds':statistics.median(x['median_ttft_seconds'] for x in samples),'median_prefill_seconds':statistics.median(x['median_prefill_seconds'] for x in samples),'median_decode_tokens_per_second':statistics.median(x['median_decode_tokens_per_second'] for x in samples),'accepted_fraction_by_repeat':[x['mtp']['accepted_fraction'] for x in samples],'drafted_tokens_by_repeat':[x['mtp']['vllm:spec_decode_num_draft_tokens'] for x in samples],'repeat_tokens_identical':all([a['token_ids'] for a in x['replies']]==[a['token_ids'] for a in samples[0]['replies']] for x in samples),'throughput_repeats':[x['output_tokens_per_second'] for x in samples]})
 quality=read(d/'quality.json');assert len(quality)==3
 for x in quality:
  assert x['token_ids'] and len(x['logprobs'])==len(x['token_ids']);assert all(math.isfinite(v) for lp in x['logprobs'] for v in lp.values())
 report['modes'][mode]={'timings':rows,'quality_probes':[{'finish_reason':x['finish_reason'],'output_tokens':len(x['token_ids']),'closed_thinking':'</think>' in x['text'],'text':x['text']} for x in quality]}
report['audited_files']=[{'path':str(p.relative_to(job)),'bytes':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in sorted(job.rglob('*.json')) if not any(k in ('cache','tmp') for k in p.relative_to(job).parts)]
dest.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({mode:data['timings'] for mode,data in report['modes'].items()},indent=2))
