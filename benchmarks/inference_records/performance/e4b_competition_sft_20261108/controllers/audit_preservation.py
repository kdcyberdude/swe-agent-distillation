"""Independent published-span/observation audit; no reference columns or commands."""
import hashlib,json,re,sys
from collections import Counter
from pathlib import Path
import pyarrow.parquet as pq
root=Path('/alex/gemma_swe_artifacts/e4b_competition_sft_20261108')
old=Path('/alex/gemma_swe_artifacts/e4b_compaction_sft_20261106')
pathmap=re.compile(r'(?<![\w./-])(?:/home/nonroot)?/testbed(?=/|$|[^\w./-])')
sha=lambda text:hashlib.sha256(text.encode()).hexdigest()
selected={}
for split in ('train','validation'):
 for line in (root/'corpus-v1'/(split+'.jsonl')).open():
  row=json.loads(line);s=row['source'];selected[(s['dataset_id'],s['source_file'],s['record_id'])]=(split,row)
counts=Counter();seen=set()
for item in json.loads((old/'expanded-source-manifest-v1.json').read_text()):
 p=old/'downloads'/item['local_name']
 with p.open('rb') as stream:assert hashlib.file_digest(stream,'sha256').hexdigest()==item['sha256']
 columns=['messages','trajectory_id'] if item['protocol']=='nvidia-mini-bash' else ['messages']
 for batch in pq.ParquetFile(p).iter_batches(batch_size=16,columns=columns):
  for record in batch.to_pylist():
   rid=record['trajectory_id'] if 'trajectory_id' in record else hashlib.sha256(json.dumps(record['messages'],sort_keys=True).encode()).hexdigest()
   key=item['dataset_id'],item['path'],rid
   if key not in selected:continue
   assert key not in seen;seen.add(key)
   split,row=selected[key];raw=record['messages'];native=[m for m in row['messages'] if m['role']=='assistant'];native_obs=[m for m in row['messages'] if m['role']=='tool']
   assert row['source']['raw_messages_sha256']==sha(json.dumps(raw,sort_keys=True,ensure_ascii=False,separators=(',',':')))
   action_no=0
   for i,m in enumerate(raw):
    if m['role']!='assistant':continue
    content=m.get('content') or ''
    if item['protocol']=='nvidia-mini-bash':
     if not m.get('tool_calls'):continue
     command=json.loads(m['tool_calls'][0]['function']['arguments'])['command']
    else:
     blocks=list(re.finditer(r'```(?:bash|sh)\s*\n(.*?)```',content,re.S));assert len(blocks)==1
     command=blocks[0][1].strip();content=content[:blocks[0].start()]
    mapped=native[action_no];texts=[];fields=[]
    for field,value in [('reasoning',m.get('reasoning')),('reasoning_content',m.get('reasoning_content')),('content',content)]:
     if not value:continue
     assert isinstance(value,str)
     fields.append(field);texts.append(pathmap.sub('/workspace',value))
     counts[split+'_'+('reasoning' if field!='content' else 'prose')+'_spans']+=1
    expected='\n\n'.join(texts)
    assert mapped.get('reasoning_content','')==expected
    assert mapped['content']==''
    ledger=mapped.get('reasoning_provenance',[]);assert [s['field'] for s in ledger]==fields
    for text,span in zip(texts,ledger):
     assert span['source_message_index']==i
     value=content if span['field']=='content' else m[span['field']]
     assert span['source_sha256']==sha(value) and span['mapped_sha256']==sha(text)
     assert expected[span['start']:span['end']]==text
    action_no+=1;counts[split+'_actions']+=1
    terminal='COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT' in command
    if terminal:
     assert mapped['tool_calls'][0]['function']['name']=='submit_patch'
     assert action_no==len(native)
     break
    obs=raw[i+1]
    if item['protocol']=='nvidia-mini-bash':expected_obs=pathmap.sub('/workspace',obs['content'])
    else:
     found=re.fullmatch(r'<returncode>(-?\d+)</returncode>\s*<output>\n?(.*?)</output>\s*',obs['content'],re.S);assert found
     expected_obs=pathmap.sub('/workspace',json.dumps(dict(returncode=int(found[1]),output=found[2])))
    assert native_obs[action_no-1]['content']==expected_obs
    counts[split+'_observations']+=1
   counts[split+'_traces']+=1
 print(json.dumps(dict(shard=item['local_name'],audited=len(seen))),flush=True)
assert seen==set(selected)
report=dict(status='passed',traces=len(seen),counts=counts,missing_or_changed_spans=0,missing_or_changed_observations=0,
 checks=['immutable shard hashes','raw message hashes','all preterminal assistant actions','all separate reasoning fields and visible preaction prose','causal source span ledger hashes/offsets','all intermediate historical observations','terminal narration retained before submit'],
 limitations=['Allowed workspace path mapping changes bytes','Preaction visible prose changes channel to Gemma reasoning','Postterminal source tail excluded from native continuation and retained in original shard','No task commands executed or task accuracy established'])
(root/'preservation-audit-v1.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)
