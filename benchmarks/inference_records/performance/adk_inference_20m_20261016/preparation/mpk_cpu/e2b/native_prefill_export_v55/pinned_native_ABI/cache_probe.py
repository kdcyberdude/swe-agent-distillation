import ast,hashlib,json
from pathlib import Path
base=Path('/usr/local/lib/python3.12/dist-packages/vllm')
paths=['v1/worker/gpu/model_states/default.py','v1/worker/gpu/model_runner.py','model_executor/layers/attention/attention.py','v1/attention/backends/triton_attn.py']
rows=[]
for name in paths:
 p=base/name
 if not p.exists():
  rows.append(dict(path=name,exists=False));continue
 source=p.read_text();tree=ast.parse(source);functions=[]
 for node in ast.walk(tree):
  if isinstance(node,ast.FunctionDef) and (node.name in ('prepare_attn','get_kv_cache_shape','_get_kv_cache_shape') or node.name=='__init__' and name.endswith('attention.py') or node.name=='initialize_kv_cache_tensors'):
   functions.append(dict(name=node.name,line=node.lineno,source=ast.get_source_segment(source,node)))
 lines=source.splitlines();selected={}
 for i,line in enumerate(lines):
  if 'self.kv_caches' in line or 'self.kv_cache' in line or 'self.layer_name' in line:
   for j in range(max(0,i-2),min(len(lines),i+3)):selected[str(j+1)]=lines[j]
 rows.append(dict(path=name,sha256=hashlib.sha256(p.read_bytes()).hexdigest(),functions=functions,cache_lines=selected))
print(json.dumps(dict(files=rows,CUDA_calls=0)))