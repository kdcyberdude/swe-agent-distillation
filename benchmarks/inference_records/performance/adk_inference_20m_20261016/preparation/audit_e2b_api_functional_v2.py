"""Independent full/partial E2B API grade and work audit; never starts model workers."""
import argparse,hashlib,json,pathlib,subprocess,sys
root=pathlib.Path('/home/kd/Desktop/proj/gemma_swe');perf=root/'benchmarks/training_perf';sys.path.insert(0,str(perf))
from collections import deque
from gpu_queue import UUIDS
from inference_adk_e2b_functional import contract,complete_result
from inference_quality import code_answer,numeric_answer,sandbox
load=lambda p:json.loads(p.read_text());sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()

def audit(version):
 d=root/'benchmarks/inference_records/performance/adk_inference_20m_20261016/preparation';label=f'adk-e2b-32k-{"uncached-" if version==1 else ""}api-functional-native030-20261016-v{version}';job=root/'benchmarks/results/training_perf/gpu_queue/jobs'/label;specpath=perf/f'research/inference_adk_e2b_api_functional_20261016_v{version}.json';spec=load(specpath);data,inputs,stock,scores=contract(spec);receipt=load(job/'receipt.json');assert receipt['exit_code'] in (0,1) and not receipt['timed_out']
 for path,digest in load(job/'job.json')['source_sha256'].items():assert sha(pathlib.Path(path))==digest
 run=pathlib.Path(load(job/'worker/campaign_location.json')['directory']);folder=run/'functional';declared=load(folder/'result.json');read=lambda p:[json.loads(l) for l in p.open()];calls=read(folder/'requests.jsonl');rows=read(folder/'outputs.jsonl');outcomes=read(folder/'outcomes.jsonl');assert len(calls)==len(rows)==len(outcomes)==declared['examples']
 bykey={(r['dataset'],r['index']):r for r in inputs};expected=set(bykey);schedule=[];ends=set()
 for shard in range(17):
  buckets={rank:deque() for rank in range(6)}
  for item in inputs:
   if item['index']%17==shard:
    rank=spec['serving_gpu_uuids'].index(UUIDS[item['index']%6]);buckets[rank].append((item['dataset'],item['index'],rank))
  while any(buckets.values()):
   schedule += [items.popleft() for items in buckets.values() if items];ends.add(len(schedule))
 actual_order=[(r['dataset'],r['index'],r['rank']) for r in calls];assert actual_order==schedule[:len(calls)] and len(calls) in ends
 seen=set();losses=[];graded=[];memo={};rank_end={};exact_count=0
 for call,row,outcome in zip(calls,rows,outcomes,strict=True):
  kind,index,rank=row['dataset'],row['index'],row['rank'];key=kind,index;assert key not in seen;seen.add(key);assert (call['dataset'],call['index'],call['rank'])==(kind,index,rank);prompt=bykey[key]['prompt_token_ids'];cap=min(dict(gsm8k=512,humaneval=1024,retrieval=128)[kind],32768-len(prompt));p=call['payload'];assert p==dict(model=spec['overrides']['model'],prompt=prompt,add_special_tokens=False,temperature=0.,seed=42,max_tokens=cap,return_token_ids=True)
  reply=row['reply'];assert len(reply['choices'])==1;choice=reply['choices'][0];tokens=choice['token_ids'];assert tokens and len(tokens)<=cap and choice['finish_reason'] in ('stop','length');assert reply['usage']['prompt_tokens']==len(prompt) and reply['usage']['completion_tokens']==len(tokens) and reply['usage']['prompt_tokens_details']['cached_tokens']==0
  assert row['after_ns']>row['before_ns']>=rank_end.get(rank,0);rank_end[rank]=row['after_ns'];text=choice['text'];old=stock[key];exact=tokens==old['token_ids'];exact_count+=exact;task=data[kind][index]
  if exact and text==old['text']:passed=scores[key]
  elif kind=='humaneval':
   code=code_answer(text,task);identity=index,code
   if identity not in memo:memo[identity]=sandbox(code,task,spec['docker_image'])
   passed=memo[identity]
  else:
   answer=numeric_answer(text);passed=answer is not None and answer==numeric_answer(task['answer'])
  assert outcome==dict(dataset=kind,index=index,native_passed=scores[key],candidate_passed=passed,token_identical=exact)
  graded.append(dict(dataset=kind,index=index,native_passed=scores[key],candidate_passed=bool(passed)))
  if scores[key] and not passed:losses.append(dict(dataset=kind,index=index))
 result=complete_result(expected,rows,losses)
 for key,value in result.items():assert declared[key]==value
 if losses:
  first=next(i+1 for i,r in enumerate(graded) if r['native_passed'] and not r['candidate_passed']);assert len(rows)==min(n for n in ends if n>=first)
 assert receipt['exit_code']==(0 if result['paired_no_regression_on_full_corpus'] else 1)
 for name in ('metrics_before','metrics_after'):
  values=declared[name];keys=[k for k in values if k.startswith('vllm:num_preemptions_total{')];assert keys and sum(values[k] for k in keys)==0
 c=load(run/'server_config.json');flags=c['vllm_extra_args'];assert (c['tensor_parallel'],c['pipeline_parallel'],c['data_parallel'],c['context_length'])==(1,1,6,32768);assert flags[flags.index('--max-num-seqs')+1]=='6' and '--no-enable-prefix-caching' in flags and not any(k in flags for k in ('--kv-sharing-fast-prefill','--worker-cls','--enforce-eager'))
 expected_seed=0 if version==1 else 42
 if version==2:assert c['gpu_memory_utilization']==.8 and flags[flags.index('--seed')+1]=='42'
 relative=pathlib.Path(c['native_server_log_path']).relative_to('/kaggle/working');raw=subprocess.check_output(['docker','run','--rm','--network','none','--cpuset-cpus','30-31','--cpus','2','--memory','1g','--entrypoint','/bin/cat','--mount',f'type=bind,source={run},target=/run,readonly',spec['image_id'],str(pathlib.Path('/run')/relative)]);log=d/f'e2b_api_functional_v{version}_native.log'
 if log.exists():assert log.read_bytes()==raw
 else:log.write_bytes(raw)
 core=[line for line in raw.decode(errors='replace').splitlines() if 'Initializing a V1 LLM engine' in line];assert core and all(f'seed={expected_seed},' in line and 'dtype=torch.bfloat16,' in line and 'quantization=None,' in line for line in core)
 paths=[specpath,job/'receipt.json',job/'job.json',log,run/'server_config.json',folder/'requests.jsonl',folder/'outputs.jsonl',folder/'outcomes.jsonl',folder/'result.json',pathlib.Path(__file__)]
 result.update(completed=True,full_quality_qualified=result['paired_no_regression_on_full_corpus'],independently_regraded_examples=len(rows),original_reference_examples=1501,all_original_payloads_verified=True,all_caps_cache_physical_assignment_verified=True,one_inflight_per_replica_verified=True,first_loss_stopped_before_next_batch=bool(losses),zero_preemptions=True,preemption_evidence='Parsed before/after counters retained by unchanged original controller; raw scrapes not retained for this full-quality run.',reported_native_engine_seed=expected_seed,exact_to_original_outputs=exact_count,queue_wall_seconds=receipt['wall_seconds'],scores={kind:sum(r['candidate_passed'] for r in graded if r['dataset']==kind) for kind in data},unrun_examples=1501-len(rows),source_sha256={str(p):sha(p) for p in paths},scope='Independent CPU regrading and exact original schedule/payload/response/cap/cache/rank/no-overlap audit of full or explicit partial attempt. Unchanged original1501reference/17shards/greedy42/naturalcaps. Original correct losses remain binding. No reference answers/tests in HTTP. Actual logged nativeBF16/engine seed checked; configured UUID mask only. No Mirage/final600s/general quality promotion.')
 target=d/('e2b_api_functional_closed_audit_v1_recheck_v2.json' if version==1 else 'e2b_api_functional_closed_audit_v2.json');target.write_text(json.dumps(result,indent=2)+'\n');return result
if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('--version',type=int,choices=(1,2),required=True);args=parser.parse_args();result=audit(args.version);print(json.dumps({k:v for k,v in result.items() if k not in ['source_sha256']},indent=2))
