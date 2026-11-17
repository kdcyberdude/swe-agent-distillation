"""Verify every retained native window before admitting the new two-epoch run."""
import gzip,hashlib,json,sys,time
from collections import Counter,defaultdict
from pathlib import Path
from transformers import AutoTokenizer

root=Path('/alex/gemma_swe_artifacts/e4b_competition_sft_20261108')
sources=root/'sources-full-v5'
sys.path[:0]=[str(sources/'sft_data'),str(root/'next-run-sources/e4b-reasoning-v5-2ep-20261108-r1')]
from replay_adk_compaction import render_target,digest,valid_summary,native_task_text,RECIPE
from e4b_compaction_lora import cohorts
from admission import protected_index,external_rejection_reason

def sha(path):
 with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def save(path,value):
 temp=path.with_suffix('.tmp');temp.write_text(json.dumps(value,indent=2)+'\n');temp.replace(path)

data=Path(sys.argv[1]);mode=sys.argv[2] if len(sys.argv)>2 else 'full'
screen=mode.startswith('screen');partial=mode.endswith('shard')
report=dict(status='checking',started=time.time(),data=str(data),screen=screen,checks=Counter())
save(data/'quality-check-progress.json',report)
tokenizer=AutoTokenizer.from_pretrained('/alex/gemma_swe_artifacts/models/gemma-4-e4b-it-qat-w4a16-ct',local_files_only=True)
protected_root=Path('/alex/gemma_swe_artifacts/e4b_compaction_sft_20261106/admission-inputs')
protected=protected_index(map(json.loads,(protected_root/'data/tasks.jsonl').open()),json.loads((protected_root/'benchmarks/task_ids.json').read_text()))
assert len(protected['ids'])==129
corpus={split:{digest(e):e for e in map(json.loads,(root/'corpus-v1'/(split+'.jsonl')).open())} for split in ('train','validation')}
for episodes in corpus.values():
 for e in episodes.values():assert external_rejection_reason(e,protected) is None
report['protected_tasks']=129;report['source_traces']=sum(map(len,corpus.values()))
dirs=[data] if (data/'train').exists() else sorted(data.glob('shard-*'))
assert dirs
stats={s:dict(tasks=0,windows=0,kinds=Counter(),teachers=Counter(),families=Counter(),input_tokens=0,target_tokens=0,max_tokens=0,max_input_tokens=0,max_target_tokens=0) for s in corpus}
statuses={s:Counter() for s in corpus};failures={s:Counter() for s in corpus}
provider_hashes={};seen=set()
for directory in dirs:
 manifest=json.loads((directory/'manifest.json').read_text())
 assert manifest['source_sha256']==sha(sources/'sft_data/replay_adk_compaction.py')
 assert manifest['recipe']==RECIPE and manifest['recipe_sha256']==sha(sources/'sft_data/e4b_competition_recipe.json')
 for split in corpus:assert manifest['corpus_sha256'][split]==sha(root/('screen-corpus-v1' if screen else 'corpus-v1')/(split+'.jsonl'))
 responses=set()
 calls=directory/'provider_calls.jsonl';provider_hashes[str(calls.relative_to(data))]=sha(calls)
 for event in map(json.loads,calls.open()):
  if event['type']!='finish' or event['status']!=200:continue
  choice=event['response']['choices'][0]
  if choice['finish_reason']!='stop':continue
  m=choice['message'];target=dict(role='assistant',content=m.get('content',''))
  if m.get('reasoning') or m.get('reasoning_content'):target['reasoning_content']=m.get('reasoning') or m['reasoning_content']
  responses.add(digest(target))
 for split in corpus:
  for receipt in sorted((directory/split).glob('*.json')):
   result=json.loads(receipt.read_text());key=result['episode_sha256'];assert key in corpus[split] and key not in seen;seen.add(key)
   statuses[split][result['status']]+=1
   if result['status']!='complete':failures[split][result.get('error','unknown')]+=1;continue
   episode=corpus[split][key];expected=[i for i,m in enumerate(episode['messages']) if m['role']=='assistant']
   actual=[];latest=None;count=Counter();q=stats[split];q['tasks']+=1
   path=receipt.with_suffix('.jsonl.gz')
   for row in map(json.loads,gzip.open(path,'rt')):
    assert row['source']==episode['source'] and row['axes']==episode['axes']
    rebuilt=render_target(tokenizer,row['messages'],row['target'],row['tools'])
    for name in ('input_ids','loss_start','token_count','target_tokens','rendered_sha256','label_mask_sha256','serialization_version'):
     assert rebuilt[name]==row[name],(path,name)
    assert row['history_messages_dropped']==0
    if row['kind']=='action':
     assert row['loss_start']+RECIPE['actor_generation']['max_output_tokens']<=32768
     assert row['target_tokens']<=RECIPE['actor_generation']['max_output_tokens']
     assert row['target']==episode['messages'][row['target_turn_index']]
     text=tokenizer.decode(row['input_ids'][:row['loss_start']],skip_special_tokens=False,clean_up_tokenization_spaces=False)
     assert native_task_text(episode['source']['task_text']) in text
     if latest is not None:assert latest['content'] in text
     actual.append(row['target_turn_index'])
    else:
     valid_summary(dict(finish_reason='stop',message=row['target']))
     if row['summary_target_method']=='teacher_generation':assert digest(row['target']) in responses
     else:assert row['summary_target_method']=='unchanged_previous_summary' and row['target']==latest
     latest=row['target']
    count[row['kind']]+=1;q['windows']+=1;q['kinds'][row['kind']]+=1;q['teachers'][row['source']['teacher']]+=1;q['families'][row['axes']['family']]+=1
    q['input_tokens']+=row['token_count'];q['target_tokens']+=row['target_tokens']
    q['max_tokens']=max(q['max_tokens'],row['token_count']);q['max_input_tokens']=max(q['max_input_tokens'],row['loss_start']);q['max_target_tokens']=max(q['max_target_tokens'],row['target_tokens'])
   assert actual==expected and len(actual)==result['actions'] and count['summary']==result['summaries'] and sum(count.values())==result['windows']
   report['checks']['complete_episodes']+=1;report['checks']['exact_windows']+=sum(count.values())
   if report['checks']['complete_episodes']%25==0:
    report['elapsed_seconds']=time.time()-report['started'];save(data/'quality-check-progress.json',report)
report.update(cohorts=stats,statuses=statuses,quarantine_reasons=failures,provider_sha256=provider_hashes)
if screen and not partial:
 assert sum(s['complete'] for s in statuses.values())>=16
elif not partial:
 assert len(seen)==2700
 assert stats['train']['tasks']>=1000 and stats['validation']['tasks']>=100
 for split in corpus:
  assert set(stats[split]['teachers'])=={e['source']['teacher'] for e in corpus[split].values()}
  assert set(stats[split]['families'])=={e['axes']['family'] for e in corpus[split].values()}
train,validation,inputs=cohorts(data)
assert len(train)==stats['train']['windows'] and len(validation)==stats['validation']['windows']
report.update(status='passed',episode_sha256=sorted(seen),input_sha256=inputs,elapsed_seconds=time.time()-report['started'],limitations=[
 'Publisher success is not locally verified task accuracy.',
 'Exact token, source, mask and context checks do not certify every summary fact.',
 'Native summary prompt omits structured tool payloads; recent actor tool messages remain intact.',
 'Quarantined episodes remain preserved and are excluded from training.'])
save(data/('shard-quality.json' if partial else 'screen-quality.json' if screen else 'training-admission.json'),report)
print(json.dumps(dict(status=report['status'],cohorts=stats,statuses=statuses,elapsed_seconds=report['elapsed_seconds'])),flush=True)
