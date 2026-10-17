import argparse,hashlib,json,pathlib,sys
root=pathlib.Path('/home/kd/Desktop/proj/gemma_swe');sys.path.insert(0,str(root/'benchmarks/training_perf'))
from inference_mirage_functional import full_contract,selection,policy
from inference_quality import datasets,code_answer,numeric_answer,sandbox
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()

def check_batches(spec,batches,records,completion):
 expected=set(completion['device_counter_delta']);assert len(expected)==spec['workers']
 total={u:0 for u in expected};zero=[]
 for b in batches:
  delta=b['device_counter_delta'];assert set(delta)==expected and all(type(v) is int and v>=0 for v in delta.values())
  if b['variant']=='native':assert not any(delta.values())
  else:
   assert b['variant']=='mirage'
   for u,v in delta.items():total[u]+=v
   if not any(delta.values()):
    # Selected kernels have native fallbacks; a full batch need not visit M1/M5/M6.
    # Preserve these paired outputs, count no Mirage work, and require exact controls.
    for i in b['indices']:
     a=records['native',b['seed'],b['dataset'],i];c=records['mirage',b['seed'],b['dataset'],i]
     assert a['token_ids']==c['token_ids'] and a['text']==c['text'] and a['finish_reason']==c['finish_reason']
    zero.append({k:b[k] for k in ('dataset','indices','seed','variant','device_counter_delta')})
 assert total==completion['device_counter_delta'] and all(v>0 for v in total.values())
 return zero

def audit(job,specpath):
 spec=json.loads(specpath.read_text());full_contract(spec);data=datasets(spec)
 receipt=json.loads((job/'receipt.json').read_text());assert receipt['exit_code']==0 and not receipt['timed_out']
 directory=job/'worker/generation';completion=json.loads((directory/'completion.json').read_text());provenance=json.loads((directory/'provenance.json').read_text())
 assert completion['completed'] and completion['spec_sha256']==sha(specpath) and provenance['spec_sha256']==sha(specpath)
 assert provenance['config']==spec['engine_config'];shard=completion['shard'];records={};requests={}
 expected={(v,s,k,i) for v in ('native','mirage') for s in spec['seeds'] for k,items in data.items() for i in selection(spec,k,len(items),shard)}
 for filename,target in [('requests.jsonl',requests),('outputs.jsonl',records)]:
  for line in (directory/filename).open():
   row=json.loads(line);key=(row['variant'],row['seed'],row['dataset'],row['index']);assert key not in target;target[key]=row
 assert records.keys()==requests.keys()==expected and completion['calls']==len(expected)
 scores={};memo={};exact=0
 for key,row in sorted(records.items()):
  v,s,k,i=key;request=requests[key];assert request['prompt_token_ids']==requests['native',s,k,i]['prompt_token_ids']
  assert request['sampling']==row['sampling']==policy(spec,k,len(request['prompt_token_ids']),s)
  assert row['token_ids'] and row['metrics'] is not None and not row['metrics']['is_corrupted']
  if v=='mirage':exact+=row['token_ids']==records['native',s,k,i]['token_ids']
  task=data[k][i]
  if k=='humaneval':
   code=code_answer(row['text'],task);identity=(i,code)
   if identity not in memo:memo[identity]=sandbox(code,task,spec['docker_image'])
   passed=memo[identity]
  else:
   answer=numeric_answer(row['text']);passed=answer is not None and answer==numeric_answer(task['answer'])
  scores[key]=bool(passed)
 losses=sorted((s,k,i) for v,s,k,i in expected if v=='native' and scores['native',s,k,i] and not scores['mirage',s,k,i])
 batches=[json.loads(line) for line in (directory/'batches.jsonl').open()]
 zero_dispatch=check_batches(spec,batches,records,completion)
 assert len(completion['device_counter_delta'])==spec['workers'] and all(v>0 for v in completion['device_counter_delta'].values())
 reports=list((directory/'actual_inputs').glob('**/report.json'));actual=[]
 assert len(reports)==spec['workers']
 for report in reports:
  after=json.loads(report.read_text());before=json.loads((directory/'before'/report.parent.name/'report.json').read_text())
  active={name for name,value in after['hits'].items() if value>before['hits'][name]}
  audited={r['name'] for r in after['layers'] if 'native_BF16_identical' in r}
  assert after['audit'] and active==audited and active
  assert sum(after['hits'][name]-before['hits'][name] for name in active)==completion['device_counter_delta'][after['uuid']]
  actual += [r for r in after['layers'] if r['name'] in active]
 assert actual
 for r in actual:
  assert r['native_BF16_identical'] and r['finite'] and r['candidate_error']['relative_l2']<=.01 and r['candidate_error']['max_error_over_reference_rms']<=.1
 paths=[specpath,job/'receipt.json',directory/'completion.json',directory/'provenance.json',directory/'outputs.jsonl',directory/'requests.jsonl',directory/'batches.jsonl']+reports
 return dict(shard=shard,shards=spec['shards'],shard_complete=True,full_corpus_qualified=False,promoted=False,
  shard_paired_no_regression=not losses,native_correct_candidate_incorrect=losses,
  zero_dispatch_candidate_batches=zero_dispatch,all_batch_counters_sum_to_completion=True,
  paired_examples=len(expected)//2,exact_token_pairs=exact,actual_input_audited_states=len(actual),native_BF16_identical=True,
  shard_counts={k:len(selection(spec,k,len(items),shard)) for k,items in data.items()},
  scores={str(s):{v:{k:sum(ok for (variant,seed,kind,i),ok in scores.items() if (variant,seed,kind)==(v,s,k)) for k in data} for v in ('native','mirage')} for s in spec['seeds']},
  queue_wall_seconds=receipt['wall_seconds'],generation_batch_wall_seconds=sum(b['wall_seconds'] for b in batches),
  generated_tokens=sum(len(r['token_ids']) for r in records.values()),source_sha256={str(p):sha(p) for p in paths},
  scope='One closed complete shard only. Zero-dispatch candidate batches retain exact paired outputs and receive no Mirage work credit; eligible shape coverage is required globally on every worker with unchanged active-state numerical audits. No per-batch input shape trace was captured. Original full-corpus/seeds/policies retained; separate CPU sandbox grades references after generation. Full qualification requires all remaining shards and unchanged full grader. APC-off eager quality does not qualify APC-on serving or final production speed.')

if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('job',type=pathlib.Path);parser.add_argument('spec',type=pathlib.Path);parser.add_argument('output',type=pathlib.Path);args=parser.parse_args()
 result=audit(args.job,args.spec);args.output.write_text(json.dumps(result,indent=2)+'\n')
 print(json.dumps({k:v for k,v in result.items() if k!='source_sha256'},indent=2))
 if not result['shard_paired_no_regression']:raise SystemExit(1)
