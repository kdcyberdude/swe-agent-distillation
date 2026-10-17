import importlib.util,json,sys
from pathlib import Path
import torch,mirage as mi
from mirage.core import generate_triton_program
sys.path.insert(0,'/home/kd/Desktop/proj/gemma_swe/benchmarks/training_perf')
from inference_mirage_bf16_gemv_graph import graph
from inference_mirage_fp8_graph import standalone
A=Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016');out=A/'mirage_bf16_gemv_cpu_v1';out.mkdir(exist_ok=False);rows=[]
for tn in [8,16,32,64,128,256]:
 raw=generate_triton_program(graph(mi,256,256,tn).cygraph,target_cc=120)['code'];code,name=standalone(raw);p=out/f'tn{tn}.py';p.write_text(code)
 spec=importlib.util.spec_from_file_location(p.stem,p);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
 for seed in [42,43]:
  torch.manual_seed(seed);x=torch.randn(1,256,dtype=torch.bfloat16);w=torch.randn(256,256,dtype=torch.bfloat16);y=torch.empty(1,256,dtype=torch.bfloat16)
  getattr(module,name)[(256//tn,1,1)](y,x,w);control=x@w.t();reference=x.double()@w.double().t();d=y.double()-reference
  row=dict(tile_n=tn,seed=seed,native_BF16_identical=bool(torch.equal(y,control)),relative_l2=(d.norm()/reference.norm()).item(),max_error_over_reference_rms=(d.abs().max()/reference.square().mean().sqrt()).item(),finite=bool(torch.isfinite(y).all()));rows.append(row)
  assert row['finite'] and row['relative_l2']<=.01 and row['max_error_over_reference_rms']<=.1
assert not torch.cuda.is_initialized()
(out/'completion.json').write_text(json.dumps(dict(completed=True,gpu_executed=False,cases=len(rows),rows=rows,scope='CPU interpreter with BF16 represented inputs and FP64 reference. Not GPU correctness, speed or model quality.'),indent=2)+'\n');print(json.dumps(dict(cases=len(rows),native_BF16_identical=sum(r['native_BF16_identical'] for r in rows))))
