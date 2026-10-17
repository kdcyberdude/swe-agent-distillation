import copy,hashlib,json,pathlib,runpy
root=pathlib.Path('/home/kd/Desktop/proj/gemma_swe');d=root/'benchmarks/inference_records/performance/adk_inference_20m_20261016/preparation';module=runpy.run_path(str(d/'audit_functional_shard_v3.py'));check=module['check_batches'];job=root/'benchmarks/results/training_perf/gpu_queue/jobs/adk-qwen-32k-mirage-functional-shard02-native030-20261016-v2';g=job/'worker/generation';specpath=root/'benchmarks/training_perf/research/inference_mirage_qwen_functional_20261016_v2.json';spec=json.loads(specpath.read_text());completion=json.loads((g/'completion.json').read_text());batches=[json.loads(l) for l in (g/'batches.jsonl').open()];records={}
for line in (g/'outputs.jsonl').open():
 r=json.loads(line);records[r['variant'],r['seed'],r['dataset'],r['index']]=r
zero=check(spec,batches,records,completion);assert len(zero)==1 and zero[0]['indices']==[770,802,834,866,898,930]
rejected=[]
for kind in ['native_hit','negative','missing_GPU','wrong_total','lost_worker','changed_zero_batch_tokens']:
 b=copy.deepcopy(batches);r=copy.deepcopy(records);c=copy.deepcopy(completion);u=next(iter(c['device_counter_delta']))
 if kind=='native_hit':b[0]['device_counter_delta'][u]=1
 elif kind=='negative':b[0]['device_counter_delta'][u]=-1
 elif kind=='missing_GPU':b[0]['device_counter_delta'].pop(u)
 elif kind=='wrong_total':c['device_counter_delta'][u]+=1
 elif kind=='lost_worker':
  for item in b:item['device_counter_delta'][u]=0
  c['device_counter_delta'][u]=0
 else:r['mirage',43,'gsm8k',770]['token_ids'][0]+=1
 try:check(spec,b,r,c)
 except AssertionError:rejected.append(kind)
 else:raise AssertionError('Accepted corrupted evidence: '+kind)
out=dict(passed=True,real_shard=2,zero_dispatch_candidate_batches=zero,strict_negative_checks=rejected,original_generation_untouched=True,scope='CPUaudit accounting correction only. Retained actual36batch/196response records; zero-hit six-response batch must exactly match native and gets zero Miragework. Native must havezero hits, allcounterkeys/nonnegativecounts/fullsum and positiveeveryworker preserved. Frozen fullcorpus/seeds/caps/grade/numericalrequirements unchanged. Per-batch eligible rowshape notcaptured.',auditor_sha256=hashlib.sha256((d/'audit_functional_shard_v3.py').read_bytes()).hexdigest());(d/'functional_auditor_v3_actual_data_CPU_v1.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))
