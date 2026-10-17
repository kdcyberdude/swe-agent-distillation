"""Read only the closed history/canary prefix while the full native B1 run continues."""
import hashlib,importlib.metadata,json,math,pathlib,shutil,sys
root=pathlib.Path('/home/kd/Desktop/proj/gemma_swe');perf=root/'benchmarks/training_perf';d=root/'benchmarks/inference_records/performance/adk_inference_20m_20261016/preparation';sys.path.insert(0,str(perf));import inference_adk_31b_functional as original
from inference_adk_request_screen import matched
from inference_adk_metrics import parse_metrics
from inference_quality import numeric_answer,code_answer,sandbox
read=lambda p:json.loads(p.read_text());sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();job=root/'benchmarks/results/training_perf/gpu_queue/jobs/adk-31b-32k-b1-api-functional-native030-20261016-v1';specpath=perf/'research/inference_adk_31b_b1_functional_20261016_v1.json';spec=read(specpath);data,inputs,stock,scores=original.contract(spec)
for p,h in read(job/'job.json')['source_sha256'].items():assert sha(pathlib.Path(p))==h
run=pathlib.Path(read(job/'worker/campaign_location.json')['directory']);folder=run/'functional';assert (folder/'after_canary.metrics.json').exists();history=run/'history_screen';history_result=read(history/'result.json');requests=[json.loads(l) for l in (history/'requests.jsonl').open()];responses=[json.loads(l) for l in (history/'responses.jsonl').open()];assert len(requests)==len(responses)==37;histories=read(pathlib.Path(spec['data']));assert sha(pathlib.Path(spec['data']))==spec['data_sha256'];phases={name:[] for name in ('warmup','before','after')};schedule=[('warmup',0,0)]+[(name,i,t) for name in ('before','after') for t in range(3) for i in range(6)];last_end=0
for call,(request,response),(phase,i,t) in zip(range(1,38),zip(requests,responses,strict=True),schedule,strict=True):
 assert (request['call'],request['phase'],request['session'],request['turn'])==(call,phase,i,t) and all(response[k]==request[k] for k in ('call','phase','session','turn'));prompt=histories['sessions'][i]['turns'][t]['prompt_token_ids'];p=request['payload'];assert p==dict(model=spec['overrides']['model'],prompt=prompt,add_special_tokens=False,temperature=0.,seed=42,max_tokens=128,min_tokens=128,ignore_eos=True,return_token_ids=True,return_tokens_as_token_ids=True,logprobs=5);choice=original.choices(response['reply'],[prompt],128)[0];assert len(choice['token_ids'])==len(choice['logprobs']['top_logprobs'])==128 and all(len(v)==5 and all(math.isfinite(x) for x in v.values()) for v in choice['logprobs']['top_logprobs']);assert response['after_ns']>response['before_ns']>=last_end;last_end=response['after_ns'];phases[phase].append(response)
assert len(phases['before'])==len(phases['after'])==18 and matched(phases['before'],phases['after']) and history_result['passed'] and history_result['responses']==37
for a,b in zip(phases['before'],phases['after'],strict=True):assert a['reply']['choices'][0]['text']==b['reply']['choices'][0]['text'] and a['reply']['choices'][0]['finish_reason']==b['reply']['choices'][0]['finish_reason']
prefixes={}
def first_lines(path,n):
 with path.open() as stream:lines=[stream.readline() for _ in range(n)]
 assert all(line.endswith('\n') for line in lines);raw=''.join(lines).encode();prefixes[str(path)]=dict(lines=n,bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest());return [json.loads(l) for l in lines]
calls=first_lines(folder/'requests.jsonl',24);out=first_lines(folder/'responses.jsonl',24);outcomes=first_lines(folder/'outcomes.jsonl',24);expected=[(phase,kind,i) for phase in ('canary0','canary1') for kind,indices in original.CANARIES for i in indices];bykey={(r['dataset'],r['index']):r for r in inputs};cache={};grades=[];snapshots={}
assert importlib.metadata.version('numpy')==read(perf/'research/inference_qat_tp2_full_quality_20261015.json')['numpy_version']
for call,(request,response,outcome),(phase,kind,index) in zip(range(1,25),zip(calls,out,outcomes,strict=True),expected,strict=True):
 assert (request['call'],request['phase'],request['dataset'],request['index'])==(call,phase,kind,index) and response['call']==call;prompt=bykey[kind,index]['prompt_token_ids'];assert request['payload']==dict(model=spec['overrides']['model'],prompt=prompt,add_special_tokens=False,temperature=0.,seed=42,max_tokens=original.CAPS[kind],return_token_ids=True);assert response['after_ns']>response['before_ns']>=last_end;last_end=response['after_ns'];choice=original.choices(response['reply'],[prompt],original.CAPS[kind])[0];old=stock[kind,index];exact=choice['token_ids']==old['token_ids'];task=data[kind][index]
 if exact and choice['text']==old['text']:passed=scores[kind,index]
 elif kind=='humaneval':
  code=code_answer(choice['text'],task);key=index,code
  if key not in cache:cache[key]=sandbox(code,task,spec['docker_image'])
  passed=cache[key]
 else:
  answer=numeric_answer(choice['text']);passed=answer is not None and answer==numeric_answer(task['answer'])
 row=dict(phase=phase,dataset=kind,index=index,source_call=call,choice=choice,native_passed=scores[kind,index],passed=bool(passed),original_tokens_identical=exact);assert row==outcome and not(row['native_passed'] and not row['passed']);grades.append(row)
 if phase=='canary0':snapshots[kind,index]=choice
 else:assert snapshots[kind,index]['token_ids']==choice['token_ids'] and snapshots[kind,index]['text']==choice['text']
paths=[specpath,job/'job.json',history/'requests.jsonl',history/'responses.jsonl',history/'result.json',run/'actual_workers_before.json']
for label in ('before','after_history','after_canary'):
 path=folder/(label+'.metrics.json');m=read(path);parsed=parse_metrics(m['raw']);assert parsed.keys()==m['metrics'].keys() and all(v==m['metrics'][k] or math.isnan(v) and math.isnan(m['metrics'][k]) for k,v in parsed.items());keys=[k for k in parsed if k.startswith('vllm:num_preemptions_total{')];assert keys and all(parsed[k]==0 for k in keys);paths.append(path)
workers=read(run/'actual_workers_before.json');assert len(workers)==6 and {r['rank'] for r in workers}==set(range(6))
for row in workers:assert row['uuid']==spec['serving_gpu_uuids'][row['rank']] and row['name']=='VLLM::Worker_PP'+str(row['rank'])
proof=dict(closed_prefix_audited=True,promoted=False,full_quality_qualified=False,original_full_examples=1501,history_responses=37,history_exact_frozen_pairs=18,canary_responses=24,canary_new_losses=[],canary_repeats_exact=True,actual_canonical_six_UUIDs_verified=True,all_closed_prefix_preemptions_zero=True,one_inflight_global_request_verified=True,prefix_sha256=prefixes,source_sha256={str(p):sha(p) for p in paths},scope='Independent closed prefix only while fullrunmaycontinue. Every original realhistory payload/token/top5/5e-4/cache-work andoriginalnatural512/1024knowncompanion grade/repeat checked. Growing functional files bound byexact first24 complete lines, not whole-file hashes. No full1501/32Kretrieval/final600s/servingquality/speed promotion; closed nativecore log still needs final audit.')
gradepath=d/'31b_b1_prefix_independent_grades_v1.jsonl';gradepath.write_text(''.join(json.dumps(r)+'\n' for r in grades));proof['independent_grades_sha256']=sha(gradepath);(d/'31b_b1_closed_prefix_audit_v1.json').write_text(json.dumps(proof,indent=2)+'\n');shutil.copyfile(pathlib.Path(__file__),d/pathlib.Path(__file__).name);print(json.dumps({k:v for k,v in proof.items() if k not in ['prefix_sha256','source_sha256']},indent=2))
