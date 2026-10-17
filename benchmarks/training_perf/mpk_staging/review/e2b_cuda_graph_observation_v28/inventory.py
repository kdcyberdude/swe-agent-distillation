"""Inventory exact cached source, not proof of a loaded layer/B1 dispatch."""
import ast,hashlib,json
from pathlib import Path
from materialized import Point,prepare_points
CACHE=Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016/e2b_closed_native_compile_cache_v1/cache')
def audit():
 records=[]
 for path in sorted(CACHE.rglob('*.py')):
  source=path.read_text();tree=ast.parse(source)
  cls=next((n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='Runner'),None)
  if cls is None:continue
  f=next((n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='call'),None)
  if f is None:continue
  calls={ast.unparse(n.value.func):n for n in ast.walk(f) if isinstance(n,ast.Expr) and isinstance(n.value,ast.Call)}
  norm=calls.get('triton_red_fused_add_rms_norm_0.run');gelu=calls.get('triton_poi_fused_gelu_mul_slice_1.run')
  if norm is None or gelu is None:continue
  gate=next(n for n in ast.walk(f) if isinstance(n,ast.Expr) and isinstance(n.value,ast.Call) and ast.unparse(n.value.func)=='extern_kernels.mm' and any(k.arg=='out' and ast.unparse(k.value)=='buf4' for k in n.value.keywords))
  alloc=next(n.value for n in ast.walk(f) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='buf4' for t in n.targets));width=ast.literal_eval(alloc.args[0].elts[1]);digest=hashlib.sha256(source.encode()).hexdigest()
  points=[Point(digest+':norm-output',norm.lineno,ast.unparse(norm.value),'buf3',('s72',1536),(1536,1),'torch.bfloat16'),Point(digest+':gate-output',gate.lineno,ast.unparse(gate.value),'buf4',('s72',width),(width,1),'torch.bfloat16'),Point(digest+':gelu-output',gelu.lineno,ast.unparse(gelu.value),'buf5',('s72',width//2),(width//2,1),'torch.bfloat16')]
  _,proof=prepare_points(source,digest,points)
  records.append(dict(path=str(path),sha256=digest,gate_width=width,points=[p.__dict__ for p in points],ASTproof=proof,actual_loaded_layer_binding=False))
 return records
if __name__=='__main__':print(json.dumps(audit(),indent=2))
