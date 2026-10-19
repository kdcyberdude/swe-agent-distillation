import ast,hashlib,json
from pathlib import Path
base=Path('/usr/local/lib/python3.12/dist-packages/vllm')
paths=['v1/attention/backends/triton_attn.py','v1/worker/gpu/model_runner.py','v1/worker/gpu/attn_utils.py','v1/worker/gpu/states.py','compilation/cuda_graph.py']
rows=[]
for name in paths:
 p=base/name
 if not p.exists():
  rows.append(dict(path=name,exists=False));continue
 source=p.read_text();tree=ast.parse(source);found=[]
 for node in ast.walk(tree):
  if isinstance(node,(ast.FunctionDef,ast.AsyncFunctionDef)) and (node.name in ('forward','__call__','execute_model','_build_attn_metadata','build_attn_metadata','prepare_attn_metadata','build_attention_metadata') or ('attn' in node.name and 'metadata' in node.name)):
   text=ast.get_source_segment(source,node)
   if node.name=='forward' and name.endswith('triton_attn.py') and ('kv_cache' not in text or 'attn_metadata' not in text):continue
   found.append(dict(name=node.name,line=node.lineno,source=text))
 rows.append(dict(path=name,sha256=hashlib.sha256(p.read_bytes()).hexdigest(),functions=found))
print(json.dumps(dict(files=rows,gpu_directory=[p.name for p in (base/'v1/worker/gpu').iterdir()],CUDA_calls=0)))