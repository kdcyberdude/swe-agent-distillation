import copy,json,tempfile
from collections import defaultdict
from pathlib import Path
from prepare_partition import HERE,save,sha
from partial_prefill_discarded_audit import audit_discarded
proof=json.loads((HERE/'prefill_first_native_closed_audit_v1.json').read_text());original=Path(proof['run']);spec=json.loads((HERE/'prefill_first_native_spec_v1.json').read_text())
responses=list(map(json.loads,(original/'natural_pipeline/responses.jsonl').read_text().splitlines()));prompts=[len(r['turns'][0]['prompt_token_ids']) for r in json.loads(Path(spec['data']).read_text())['sessions']]
prefixes={r['reply']['id']+'-0-':prompts[r['session']] for r in responses}
counts=defaultdict(int);chunks=[]
for row in map(json.loads,(original/'request_pipeline_steps.jsonl').read_text().splitlines()):
 for request,n in row['scheduled'].items():
  matches=[length for prefix,length in prefixes.items() if request.startswith(prefix)]
  if matches and counts[request]+n<matches[0]:chunks.append(dict(request_id=request,computed_prefill_tokens=counts[request],scheduled_tokens=n,prompt_tokens=matches[0]))
  counts[request]+=n
assert chunks
with tempfile.TemporaryDirectory(prefix='partial-draft-auditor-') as tmp:
 run=Path(tmp);(run/'request_pipeline_steps.jsonl').symlink_to(original/'request_pipeline_steps.jsonl');(run/'natural_pipeline').symlink_to(original/'natural_pipeline')
 def write(rows):
  for edge in ('before','after_frozen','after'):
   snapshots=[]
   for rank in range(6):
    selected=rows if rank==5 and edge!='before' else []
    snapshots.append(dict(rank=rank,fallback_delegates=True,installed_for_entire_engine=True,
      native_propose_source_sha256='5b97f54e20ddf65b98e939832d050745f67ef43cfa145786da300f1a8322e3c6',
      gemma_speculator_source_sha256='9991210d7babd2caf2cd10797ca8688543dedeafbc3b86bc7c979c1a6ae9f949',
      discarded_chunks=selected,skipped_calls=len(selected),skipped_prompt_tokens=sum(r['scheduled_tokens'] for r in selected),delegated_calls=1))
   (run/f'partial_prefill_{edge}.json').write_text(json.dumps(dict(results=snapshots)))
 write(chunks);positive=audit_discarded(run,spec);assert positive['qualified'];rejected=[]
 for poison in ('off_by_one_position','final_chunk','incorrect_prompt'):
  rows=copy.deepcopy(chunks)
  if poison=='off_by_one_position':rows[0]['computed_prefill_tokens']+=1
  elif poison=='final_chunk':rows[0]['prompt_tokens']=rows[0]['computed_prefill_tokens']+rows[0]['scheduled_tokens']
  else:rows[0]['prompt_tokens']+=1
  write(rows)
  try:audit_discarded(run,spec)
  except AssertionError:rejected.append(poison)
  else:raise AssertionError('Observer accepted '+poison)
 save(HERE/'partial_prefill_discarded_auditor_CPU_v1.json',dict(passed=True,CPU_only=True,GPU_devices=0,model_startups=0,
   synthetic_valid_witness_accepted=positive,poisoned_witnesses_rejected=rejected,
   source_sha256=sha(HERE/'partial_prefill_discarded_audit.py'),
   scope='CPU observer test with retained original ledger/inputs and synthetic omission witnesses. No omitted GPU work, model correctness or speed evidence.'))
print('Discarded-work observer: synthetic valid ledger accepted; position/final-chunk/prompt poison all rejected.')
