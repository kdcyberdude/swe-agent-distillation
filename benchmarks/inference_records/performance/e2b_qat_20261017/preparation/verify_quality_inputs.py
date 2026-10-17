import hashlib,json,sys
from pathlib import Path
sys.path.insert(0, '/repo/benchmarks/training_perf')
from transformers import AutoTokenizer
from inference_bench import chat_prompt
from inference_quality import datasets,prompt
base=json.loads(Path('/repo/benchmarks/training_perf/research/inference_adk_e2b_api_functional_20261016_v2.json').read_text())
rows=[json.loads(line) for line in Path(base['requests']).read_text().splitlines()]
data=datasets(base)
model=Path('/model')
tokenizer=AutoTokenizer.from_pretrained(model,local_files_only=True)
mismatches=[]
for row in rows:
    ids=chat_prompt(tokenizer,prompt(row['dataset'],data[row['dataset']][row['index']]))['prompt_token_ids']
    if ids!=row['prompt_token_ids']:mismatches.append([row['dataset'],row['index']])
result=dict(examples=len(rows),datasets={k:len(v) for k,v in data.items()},all_fresh_QAT_prompts_identical=not mismatches,
    mismatches=mismatches,maximum_prompt_tokens=max(len(r['prompt_token_ids']) for r in rows),
    tokenizer_sha256=hashlib.sha256((model/'tokenizer.json').read_bytes()).hexdigest(),
    tokenizer_config_sha256=hashlib.sha256((model/'tokenizer_config.json').read_bytes()).hexdigest(),
    prompt_file_sha256=hashlib.sha256(Path(base['requests']).read_bytes()).hexdigest(),
    scope='Only frozen input token IDs are reused; no BF16 outputs, grades or quality claims transfer to QAT.')
print(json.dumps(result,indent=2))
assert result['examples']==1501 and not mismatches
