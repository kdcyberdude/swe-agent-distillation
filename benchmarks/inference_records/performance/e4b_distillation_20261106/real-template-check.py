from pathlib import Path
import hashlib,json,sys
from transformers import AutoTokenizer
root=Path('/home/kd/.codex/worktrees/agentic-inference-speed/gemma_swe')
state=Path('/alex/gemma_swe_artifacts/e4b_distillation_20261106')
sys.path.insert(0,str(root/'benchmarks/sft_data'))
from prepare_windows import make_window
base=Path('/alex/gemma_swe_artifacts/models/gemma-4-e4b-it-qat-w4a16-ct')
tokenizer=AutoTokenizer.from_pretrained(base,local_files_only=True)
episode={'source':{'record_id':'task-free-mask-fixture'},'axes':{},'messages':[
 {'role':'system','content':'Use the available tools.'},{'role':'user','content':'Task-free serialization fixture.'},
 {'role':'assistant','content':None,'tool_calls':[{'id':'fixture-1','type':'function','function':{'name':'run_command','arguments':{'command':'cd /workspace && true'}}}]},
 {'role':'tool','tool_call_id':'fixture-1','content':'PRIOR_TOOL_OBSERVATION_FIXTURE'},
 {'role':'assistant','content':None,'tool_calls':[{'id':'fixture-2','type':'function','function':{'name':'run_command','arguments':{'command':'cd /workspace && git diff --stat'}}}]},
 {'role':'tool','tool_call_id':'fixture-2','content':'LATEST_TOOL_OBSERVATION_FIXTURE'},
 {'role':'assistant','content':None,'tool_calls':[{'id':'fixture-3','type':'function','function':{'name':'submit_patch','arguments':{}}}]}]}
kwargs={'tools':json.loads((state/'adk-tools.json').read_text()),'enable_thinking':True}
results=[]
for index,name in [(4,'run_command'),(6,'submit_patch')]:
 row=make_window(tokenizer,episode,index,32768,template_kwargs=kwargs,allow_history_drop=False)
 assert row is not None
 full=tokenizer.apply_chat_template(row['messages'],tokenize=False,add_generation_prompt=False,**kwargs)
 ids=tokenizer(full,add_special_tokens=False)['input_ids']
 target=tokenizer.decode(ids[row['loss_start']:],skip_special_tokens=False)
 prefix=tokenizer.decode(ids[:row['loss_start']],skip_special_tokens=False)
 assert '<|tool_call>' in target and 'call:'+name in target and '<tool_call|>' in target
 assert 'PRIOR_TOOL_OBSERVATION_FIXTURE' in prefix and 'OBSERVATION_FIXTURE' not in target
 results.append({'target_name':name,'loss_start':row['loss_start'],'target_tokens':row['target_tokens'],'decoded_target':target,'rendered_sha256':hashlib.sha256(full.encode()).hexdigest()})
report={'status':'passed','protected_tasks_loaded':0,'tokenizer_template_sha256':hashlib.sha256((base/'chat_template.jinja').read_bytes()).hexdigest(),'results':results}
(state/'real-template-check.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report))
