import json,pathlib
from transformers import AutoTokenizer
from inference_quality import datasets,prompt
from inference_qwen import reasoning_prompt
from inference_mirage_functional import policy

spec=json.loads(pathlib.Path('/spec.json').read_text());data=datasets(spec)
tokenizer=AutoTokenizer.from_pretrained(spec['engine_config']['model'],local_files_only=True)
rows=[]
for kind,items in data.items():
 lengths=[];bad=[]
 for i,item in enumerate(items):
  length=len(reasoning_prompt(tokenizer,prompt(kind,item)));params=policy(spec,kind,length,42);lengths.append(length)
  if params['max_tokens']<=0 or length+params['max_tokens']>32768:bad.append(dict(index=i,prompt_tokens=length,max_tokens=params['max_tokens']))
 rows.append(dict(dataset=kind,count=len(items),prompt_min=min(lengths),prompt_max=max(lengths),invalid=bad,
  retrieval_prompt_lengths=lengths if kind=='retrieval' else None))
result=dict(passed=not any(r['invalid'] for r in rows),context_tokens=32768,reasoning_effort='xhigh',datasets=rows,
 scope='CPU-only tokenization of every frozen public math/code/retrieval prompt using the exact serving image and original local tokenizer. No questions, reference answers or verifier tests emitted. No source/policy/data edits.')
pathlib.Path('/out/qwen_full_quality_prompt_lengths_v1.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
if not result['passed']:raise SystemExit(1)
