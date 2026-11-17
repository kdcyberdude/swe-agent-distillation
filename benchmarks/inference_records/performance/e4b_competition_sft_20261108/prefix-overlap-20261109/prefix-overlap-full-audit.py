import collections,gzip,hashlib,json,pathlib,resource,time
resource.setrlimit(resource.RLIMIT_CPU,(240,240))
root=pathlib.Path('/alex/gemma_swe_artifacts/e4b_competition_sft_20261108')
data=root/'replay-v5-full'
files=sorted(data.glob('shard-*/train/*.jsonl.gz'),key=lambda p:hashlib.sha256(str(p.relative_to(data)).encode()).hexdigest())
limits=[1,4,8,1000000]
totals={str(n):collections.Counter() for n in limits}
traces=[];teachers=collections.Counter();families=collections.Counter();began=time.monotonic()
for file in files:
 with gzip.open(file,'rt') as f:rows=[json.loads(l) for l in f]
 teachers[rows[0]['source']['teacher']]+=1;families[rows[0]['axes']['family']]+=1
 original_tokens=sum(r['token_count'] for r in rows)
 original_targets=sum(r['target_tokens'] for r in rows)
 summary_tokens=sum(r['token_count'] for r in rows if r['kind']=='summary')
 trace=dict(file=str(file.relative_to(data)),sha256=hashlib.sha256(file.read_bytes()).hexdigest(),rows=len(rows),original_tokens=original_tokens,target_tokens=original_targets,summary_tokens=summary_tokens,plans={})
 for limit in limits:
  groups=[];active=[]
  def finish():
   if active:groups.append(list(active));active.clear()
  for row in rows:
   if row['kind']=='summary':finish();groups.append([row]);continue
   if active:
    previous=active[-1]
    valid=(len(active)<limit and previous['summary_number']==row['summary_number'] and len(previous['input_ids'])<=row['loss_start'] and row['input_ids'][:len(previous['input_ids'])]==previous['input_ids'])
    if not valid:finish()
   active.append(row)
  finish()
  total=targets=masked=0;max_targets=0
  for group in groups:
   merged=group[-1]['input_ids'];assert len(merged)<=32768
   previous_end=0;group_targets=0
   for row in group:
    assert merged[:len(row['input_ids'])]==row['input_ids']
    assert previous_end<=row['loss_start']
    assert row['target_tokens']==len(row['input_ids'])-row['loss_start']
    group_targets+=row['target_tokens'];previous_end=len(row['input_ids'])
   total+=len(merged);targets+=group_targets;max_targets=max(max_targets,group_targets)
  assert targets==original_targets
  stats=dict(groups=len(groups),processed_tokens=total,target_tokens=targets,saved_tokens=original_tokens-total,merged_rows=sum(len(g) for g in groups if len(g)>1),max_decisions_in_group=max(map(len,groups)),max_target_tokens=max_targets)
  totals[str(limit)].update({k:stats[k] for k in ['groups','processed_tokens','target_tokens','saved_tokens','merged_rows']})
  trace['plans'][str(limit)]=stats
 traces.append(trace)
 if len(traces)%256==0:print(json.dumps(dict(checked_traces=len(traces),elapsed_seconds=time.monotonic()-began)),flush=True)
original=totals['1']['processed_tokens']
report=dict(status='passed_cpu_context_and_mask_feasibility_only',sample_method='All admitted train episodes; no sampling or task outcome-based selection',population_traces=len(list(data.glob('shard-*/train/*.jsonl.gz'))),sample_traces=len(traces),sample_teacher_counts=teachers,sample_family_counts=families,checks=['every original target token counted exactly once','every original full sequence is an exact prefix of its merged sequence','supervised spans never overlap','merged sequences at most 32768 tokens','summary examples retained separately','no action merge across summary-number change'],plans={k:dict(v,processed_token_reduction_percent=100*(1-v['processed_tokens']/original),processed_token_ratio=original/v['processed_tokens']) for k,v in totals.items()},traces=traces,elapsed_seconds=time.monotonic()-began,limitations=['No GPU forward/backward, throughput, memory, or quality test performed.','Grouping changes minibatch composition; current suffix-only loader cannot ingest multi-span masks.','Token reduction is not measured wall-time speedup; longer sequences, masks, KV sharing, and backward work affect performance.','Current training data, sources, masks, optimizer and process were not changed.'])
folder=root/'diagnostics-20261109';folder.mkdir(exist_ok=True)
(folder/'prefix-overlap-full-audit.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps({k:v for k,v in report.items() if k!='traces'},indent=2))
