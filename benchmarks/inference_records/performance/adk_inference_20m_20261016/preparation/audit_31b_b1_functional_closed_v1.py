"""Audit the terminal full/partial native B1 run, reusing only its verified prefix grades."""
import hashlib,importlib.metadata,json,math,pathlib,subprocess,sys
root=pathlib.Path('/home/kd/Desktop/proj/gemma_swe');perf=root/'benchmarks/training_perf';d=root/'benchmarks/inference_records/performance/adk_inference_20m_20261016/preparation';sys.path.insert(0,str(perf));import inference_adk_31b_functional as original
from inference_quality import numeric_answer,code_answer,sandbox
from inference_adk_metrics import parse_metrics
read=lambda p:json.loads(p.read_text());sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();specpath=perf/'research/inference_adk_31b_b1_functional_20261016_v1.json';spec=read(specpath);data,inputs,stock,scores=original.contract(spec);job=root/'benchmarks/results/training_perf/gpu_queue/jobs/adk-31b-32k-b1-api-functional-native030-20261016-v1';receipt=read(job/'receipt.json');assert receipt['exit_code']==0 and not receipt['timed_out']
for p,h in read(job/'job.json')['source_sha256'].items():assert sha(pathlib.Path(p))==h
prefixpath=d/'31b_b1_closed_prefix_audit_v1.json';prefix=read(prefixpath);assert prefix['closed_prefix_audited'] and not prefix['full_quality_qualified']
for p,h in prefix['source_sha256'].items():assert sha(pathlib.Path(p))==h
for p,record in prefix['prefix_sha256'].items():
 with pathlib.Path(p).open() as stream:raw=''.join(stream.readline() for _ in range(record['lines'])).encode()
 assert len(raw)==record['bytes'] and hashlib.sha256(raw).hexdigest()==record['sha256']
gradepath=d/'31b_b1_prefix_independent_grades_v1.jsonl';assert sha(gradepath)==prefix['independent_grades_sha256'];cached={r['source_call']:r for r in [json.loads(l) for l in gradepath.open()]};assert len(cached)==24
assert importlib.metadata.version('numpy')==read(perf/'research/inference_qat_tp2_full_quality_20261015.json')['numpy_version'];run=pathlib.Path(read(job/'worker/campaign_location.json')['directory']);folder=run/'functional';declared=read(folder/'result.json');loadrows=lambda p:[json.loads(l) for l in p.open()];requests=loadrows(folder/'requests.jsonl');responses=loadrows(folder/'responses.jsonl');outcomes=loadrows(folder/'outcomes.jsonl');assert len(requests)==len(responses)==declared['HTTP_calls'] and len(requests)>=24
bykey={(r['dataset'],r['index']):r for r in inputs};expected=set(bykey);actual={};memo={};previous=loadrows(run/'history_screen/responses.jsonl')[-1]['after_ns']
for call,(request,response) in enumerate(zip(requests,responses,strict=True),1):
 phase,kind,index=request['phase'],request['dataset'],request['index'];key=kind,index;identity=phase,kind,index;assert identity not in actual and request['call']==response['call']==call;prompt=bykey[key]['prompt_token_ids'];assert request['payload']==dict(model=spec['overrides']['model'],prompt=prompt,add_special_tokens=False,temperature=0.,seed=42,max_tokens=original.CAPS[kind],return_token_ids=True);assert response['after_ns']>response['before_ns']>=previous;previous=response['after_ns'];choice=original.choices(response['reply'],[prompt],original.CAPS[kind])[0];old=stock[key];exact=choice['token_ids']==old['token_ids'];task=data[kind][index]
 if call in cached:
  row=cached[call];assert (row['phase'],row['dataset'],row['index'],row['choice'])==(phase,kind,index,choice);passed=row['passed']
 elif exact and choice['text']==old['text']:passed=scores[key]
 elif kind=='humaneval':
  code=code_answer(choice['text'],task);identifier=index,code
  if identifier not in memo:memo[identifier]=sandbox(code,task,spec['docker_image'])
  passed=memo[identifier]
 else:
  answer=numeric_answer(choice['text']);passed=answer is not None and answer==numeric_answer(task['answer'])
 actual[identity]=dict(phase=phase,dataset=kind,index=index,source_call=call,choice=choice,native_passed=scores[key],passed=bool(passed),original_tokens_identical=exact)
expected_canaries={(kind,i) for kind,indices in original.CANARIES for i in indices};assert len(expected_canaries)==12
expected_prefix=[(phase,kind,i) for phase in ('canary0','canary1') for kind,indices in original.CANARIES for i in indices];assert [(r['phase'],r['dataset'],r['index']) for r in requests[:24]]==expected_prefix
full={};seen=set();reused=0
for outcome in outcomes:
 phase,kind,index=outcome['phase'],outcome['dataset'],outcome['index'];key=kind,index;identity=phase,kind,index;assert identity not in seen;seen.add(identity)
 if outcome.get('reused_from'):
  assert phase=='full' and outcome['reused_from']=='canary1' and key in expected_canaries;source=dict(actual['canary1',kind,index],phase='full',reused_from='canary1');reused+=1
 else:source=actual[identity]
 assert outcome==source
 if phase=='full':full[key]=outcome
assert reused==declared['reused_canary_full_rows']==12 and len(outcomes)==len(actual)+12
order=[(kind,i) for shard in range(17) for kind,items in data.items() for i in range(len(items)) if i%17==shard and (kind,i) not in expected_canaries];full_requests=[(r['dataset'],r['index']) for r in requests if r['phase']=='full'];assert full_requests==order[:len(full_requests)] and len(full)==len(full_requests)+12
losses=[dict(dataset=kind,index=i) for kind,i in full_requests if full[kind,i]['native_passed'] and not full[kind,i]['passed']]
if losses:assert losses==[dict(dataset=full_requests[-1][0],index=full_requests[-1][1])]
computed=original.complete_result(expected,full)
for key,value in computed.items():assert declared[key]==value
assert declared['history_passed'] and declared['canary_passed'] and declared['canary_repeat_mismatches']==[] and declared['canary_native_correct_candidate_incorrect']==[]
paths=[specpath,prefixpath,gradepath,job/'receipt.json',job/'job.json',folder/'result.json',folder/'requests.jsonl',folder/'responses.jsonl',folder/'outcomes.jsonl',run/'actual_workers_before.json',pathlib.Path(__file__)]
for label in ('before','after_history','after_canary','after'):
 path=folder/(label+'.metrics.json');m=read(path);parsed=parse_metrics(m['raw']);assert parsed.keys()==m['metrics'].keys() and all(v==m['metrics'][k] or math.isnan(v) and math.isnan(m['metrics'][k]) for k,v in parsed.items());keys=[k for k in parsed if k.startswith('vllm:num_preemptions_total{')];assert keys and all(parsed[k]==0 for k in keys);paths.append(path)
config=read(run/'server_config.json');f=config['vllm_extra_args'];assert (config['tensor_parallel'],config['pipeline_parallel'],config['data_parallel'],config['context_length'],config['gpu_memory_utilization'])==(1,6,1,32768,.8) and f[f.index('--seed')+1]=='42' and f[f.index('--max-num-seqs')+1]=='6' and '--no-enable-prefix-caching' in f and '--worker-cls' not in f and '--enforce-eager' not in f
relative=pathlib.Path(config['native_server_log_path']).relative_to('/kaggle/working');raw=subprocess.check_output(['docker','run','--rm','--network','none','--cpuset-cpus','30-31','--cpus','2','--memory','1g','--entrypoint','/bin/cat','--mount',f'type=bind,source={run},target=/run,readonly',spec['image_id'],str(pathlib.Path('/run')/relative)]);log=d/'31b_b1_functional_native_server_v1.log'
if log.exists():assert log.read_bytes()==raw
else:log.write_bytes(raw)
core=[l for l in raw.decode(errors='replace').splitlines() if 'Initializing a V1 LLM engine' in l];assert core and all(all(v in l for v in ['seed=42,','tensor_parallel_size=1,','pipeline_parallel_size=6,','dtype=torch.bfloat16,','quantization=compressed-tensors,','max_seq_len=32768,']) for l in core);paths += [log,run/'server_config.json']
result=dict(completed=True,**computed,prefix_grades_reused=24,actual_functional_HTTP_calls=len(requests),actual_history_HTTP_calls=37,actual_generated_responses=len(requests)+37,full_examples_reused_from_fixed_canary=12,original_examples=1501,unrun_examples=1501-len(full),zero_preemptions=True,actual_canonical_six_UUID_mapping_verified=True,one_global_inflight_request_verified=True,queue_wall_seconds=receipt['wall_seconds'],scores={kind:sum(r['passed'] for (k,i),r in full.items() if k==kind) for kind in data},scope='Closed full or explicitlypartial original nativePP6 B1 quality attempt only. Reuses exact independentlyaudited prefixgrades aftersource/prefix hashchecks; remaining outputs regraded withunchangedpublicgrader/sandboximage/NumPy. Every originalpayload/cap/response/index/schedule/fixedreuse/coverage/rawcounter andactualnativecoreprecision/seed/topology checked. OriginalB6 APIfailure remainsrejected; thisB1 evidence cannotapprovebatchedAPI/Mirage/speed/final600s orallthree-model milestone.',source_sha256={str(p):sha(p) for p in paths});(d/'31b_b1_functional_closed_audit_v1.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:v for k,v in result.items() if k!='source_sha256'},indent=2))
