import hashlib,importlib.metadata,json,pathlib,subprocess,sys
root=pathlib.Path('/home/kd/Desktop/proj/gemma_swe');perf=root/'benchmarks/training_perf';d=root/'benchmarks/inference_records/performance/adk_inference_20m_20261016/preparation';sys.path.insert(0,str(perf))
from inference_adk_31b_functional import contract,CAPS,CANARIES,choices,complete_result
from inference_quality import numeric_answer,code_answer,sandbox
from inference_adk_metrics import parse_metrics
load=lambda p:json.loads(p.read_text());sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();job=root/'benchmarks/results/training_perf/gpu_queue/jobs/adk-31b-32k-api-functional-native030-20261016-v1';specpath=perf/'research/inference_adk_31b_api_functional_20261016_v1.json';spec=load(specpath);data,inputs,stock,native_scores=contract(spec);receipt=load(job/'receipt.json');assert receipt['exit_code']==0 and not receipt['timed_out']
for name,digest in load(job/'job.json')['source_sha256'].items():assert sha(pathlib.Path(name))==digest
oldspec=load(root/'benchmarks/training_perf/research/inference_qat_tp2_full_quality_20261015.json');assert importlib.metadata.version('numpy')==oldspec['numpy_version']
run=pathlib.Path(load(job/'worker/campaign_location.json')['directory']);folder=run/'functional';declared=load(folder/'result.json');requests=[json.loads(l) for l in (folder/'requests.jsonl').open()];responses=[json.loads(l) for l in (folder/'responses.jsonl').open()];outcomes=[json.loads(l) for l in (folder/'outcomes.jsonl').open()];bykey={(r['dataset'],r['index']):r for r in inputs};expected=set(bykey)
assert len(requests)==len(responses)==declared['HTTP_calls'] and [r['call'] for r in requests]==list(range(1,len(requests)+1)) and [r['call'] for r in responses]==list(range(1,len(requests)+1));actual={};memo={};source_calls={}
for request,response in zip(requests,responses,strict=True):
 call=request['call'];kind=request['dataset'];indices=request['indices'];p=request['payload'];prompts=[bykey[kind,i]['prompt_token_ids'] for i in indices]
 assert p['prompt']==(prompts if len(prompts)>1 else prompts[0]) and p['temperature']==0 and p['seed']==42 and p['max_tokens']==CAPS[kind] and not p['add_special_tokens']
 assert set(p)=={'model','prompt','add_special_tokens','temperature','seed','max_tokens','return_token_ids'}
 for index,choice in zip(indices,choices(response['reply'],prompts,CAPS[kind]),strict=True):
  key=kind,index;old=stock[key];exact=choice['token_ids']==old['token_ids'];task=data[kind][index]
  if exact and choice['text']==old['text']:passed=native_scores[key]
  elif kind=='humaneval':
   code=code_answer(choice['text'],task);identity=(index,code)
   if identity not in memo:memo[identity]=sandbox(code,task,spec['docker_image'])
   passed=memo[identity]
  else:
   answer=numeric_answer(choice['text']);passed=answer is not None and answer==numeric_answer(task['answer'])
  identity=request['phase'],kind,index;assert identity not in actual;actual[identity]=dict(choice=choice,source_call=call,passed=bool(passed),native_passed=native_scores[key],original_tokens_identical=exact)
  source_calls[call,key]=actual[identity]
full={};seen=set()
for row in outcomes:
 phase,kind,index=row['phase'],row['dataset'],row['index'];key=kind,index;identity=phase,kind,index;assert identity not in seen;seen.add(identity)
 if row.get('reused_from'):
  assert phase=='full' and row['reused_from']=='canary1' and any(kind==k and index in selected for k,selected in CANARIES);source=actual['canary1',kind,index]
 else:source=actual[identity]
 assert all(row[k]==source[k] for k in ['choice','source_call','passed','native_passed','original_tokens_identical'])
 if phase=='full':full[key]=row
canary0={(k,i):r for (phase,k,i),r in actual.items() if phase=='canary0'};canary1={(k,i):r for (phase,k,i),r in actual.items() if phase=='canary1'};expected_canary={(k,i) for k,selected in CANARIES for i in selected};assert set(canary0)==expected_canary
loss0=[key for key,r in canary0.items() if r['native_passed'] and not r['passed']]
if canary1:assert set(canary1)==expected_canary
mismatch=[dict(dataset=k,index=i) for (k,i),row in canary1.items() if row['choice']['token_ids']!=canary0[k,i]['choice']['token_ids'] or row['choice']['text']!=canary0[k,i]['choice']['text']]
canary_passed=not loss0 and set(canary1)==expected_canary and not mismatch and not any(r['native_passed'] and not r['passed'] for r in canary1.values());assert declared['canary_passed']==canary_passed and declared['canary_repeat_mismatches']==mismatch
assert not full if not canary_passed else expected_canary<=full.keys()
independent_canary_losses=[dict(dataset=k,index=i) for (k,i),r in (canary1 or canary0).items() if r['native_passed'] and not r['passed']];assert declared['canary_native_correct_candidate_incorrect']==independent_canary_losses
computed=complete_result(expected,full)
for key in computed:assert declared[key]==computed[key]
reused=[r for r in outcomes if r.get('reused_from')];assert len(reused)==declared['reused_canary_full_rows']==(12 if canary_passed else 0)
for label in ('before','after_canary','after'):
 m=load(folder/(label+'.metrics.json'));assert parse_metrics(m['raw'])==m['metrics'];keys=[k for k in m['metrics'] if k.startswith('vllm:num_preemptions_total{')];assert keys and sum(m['metrics'][k] for k in keys)==0
config=load(run/'server_config.json');relative=pathlib.Path(config['native_server_log_path']).relative_to('/kaggle/working')
raw=subprocess.check_output(['docker','run','--rm','--network','none','--cpuset-cpus','30-31','--cpus','2','--memory','1g','--entrypoint','/bin/cat','--mount',f'type=bind,source={run},target=/run,readonly',spec['image_id'],str(pathlib.Path('/run')/relative)])
log=d/'31b_full_functional_native_server_v1.log'
if log.exists():assert log.read_bytes()==raw
else:log.write_bytes(raw)
core=[line for line in raw.decode(errors='replace').splitlines() if 'Initializing a V1 LLM engine' in line]
assert core and all(all(v in line for v in ['seed=42,','tensor_parallel_size=1,','pipeline_parallel_size=6,','dtype=torch.bfloat16,','quantization=compressed-tensors,','max_seq_len=32768,']) for line in core)
paths=[pathlib.Path(__file__),log,run/'server_config.json',specpath,job/'receipt.json',folder/'result.json',folder/'requests.jsonl',folder/'responses.jsonl',folder/'outcomes.jsonl',folder/'before.metrics.json',folder/'after_canary.metrics.json',folder/'after.metrics.json']
result=dict(completed=True,promoted=False,**{k:v for k,v in computed.items() if k!='promoted'},canary_passed=canary_passed,canary_repeat_mismatches=mismatch,canary_native_correct_candidate_incorrect=independent_canary_losses,actual_HTTP_calls=len(requests),actual_generated_responses=len(actual),reused_canary_rows=len(reused),original_full_examples=1501,zero_preemptions=True,queue_wall_seconds=receipt['wall_seconds'],scores={k:sum(r['passed'] for (kind,i),r in full.items() if kind==k) for k in data},scope='Independent CPU regrading/accounting of the complete or explicitlypartial nativePP6 API attempt. Every actualpayload/output/cache/cap/index/sourcecall andpredeterminedcanaryreuse checked; originalpublicnumeric/HumanEvalgrader/image/NumPyversion preserved. Originalfullreference/cases/seeds/caps unchanged. NoMirage/speed/generalquality/600squalification; actualworkerUUIDs notinstrumented, configuredcanonicalmask only.',source_sha256={str(p):sha(p) for p in paths})
(d/'31b_full_functional_closed_audit_v2.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:v for k,v in result.items() if k!='source_sha256'},indent=2))
