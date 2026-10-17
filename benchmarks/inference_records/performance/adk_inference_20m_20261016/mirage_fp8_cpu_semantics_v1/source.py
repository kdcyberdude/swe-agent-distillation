import importlib.util,json,sys
from pathlib import Path
import torch,mirage as mi
from mirage.core import generate_triton_program
sys.path.insert(0,'/home/kd/Desktop/proj/gemma_swe/benchmarks/training_perf')
from inference_mirage_fp8_graph import graph,standalone
from vllm.model_executor.layers.quantization.utils.fp8_utils import _w8a8_triton_block_scaled_mm as native
A=Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016');out=A/'mirage_fp8_cpu_semantics_v1';out.mkdir(exist_ok=False);rows=[]
for m in [1,5,6]:
 for tn in [32,64,128]:
  raw=generate_triton_program(graph(mi,m,256,256,tn).cygraph,target_cc=89)['code'];code,name=standalone(raw);p=out/f'm{m}_tn{tn}.py';p.write_text(code)
  spec=importlib.util.spec_from_file_location(p.stem,p);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
  for seed in [42,43]:
   torch.manual_seed(seed);k=n=256;x=torch.randn(m,k).to(torch.float8_e4m3fn);w=torch.randn(n,k).to(torch.float8_e4m3fn);a=torch.rand(m,k//128);b=torch.rand(n//128,k//128);expanded=b.repeat_interleave(128//tn,dim=0)
   candidate=torch.empty((m,n),dtype=torch.bfloat16);control=torch.empty_like(candidate)
   getattr(module,name)[(n//tn,1,1)](candidate,x,w,a,expanded)
   native[(n//128,)](x,w,control,a,b,m,n,k,128,128,k,1,1,k,n,1,k//128,1,1,k//128,BLOCK_SIZE_M=16,BLOCK_SIZE_N=128,BLOCK_SIZE_K=128,GROUP_SIZE_M=32)
   ref=sum((x[:,i:i+128].float().double()*a[:,i//128].double()[:,None])@(w[:,i:i+128].float().double()*b[:,i//128].double().repeat_interleave(128)[:,None]).t() for i in range(0,k,128))
   row=dict(m=m,tile_n=tn,seed=seed,native_BF16_identical=bool(torch.equal(candidate,control)))
   for label,value in [('native',control),('mirage',candidate)]:
    d=value.double()-ref;row[label]=dict(finite=bool(torch.isfinite(value).all()),relative_l2=(d.norm()/ref.norm()).item(),maxerr_over_rms=(d.abs().max()/ref.square().mean().sqrt()).item())
   row['passed']=all(row[k]['finite'] and row[k]['relative_l2']<=.01 and row[k]['maxerr_over_rms']<=.1 for k in ['native','mirage']);rows.append(row)
   (out/'results.json').write_text(json.dumps(rows,indent=2)+'\n')
assert all(r['passed'] for r in rows) and not torch.cuda.is_initialized()
(out/'completion.json').write_text(json.dumps(dict(completed=True,gpu_executed=False,cases=len(rows),all_native_BF16_identical=all(r['native_BF16_identical'] for r in rows),scope='CPU Triton interpreter with represented FP8 values, nonuniform original FP32 scales, output tiling/replication and FP64 reference. GPU correctness/performance remains unqualified.',rows=rows),indent=2)+'\n');print(json.dumps(dict(cases=len(rows),all_native_BF16_identical=all(r['native_BF16_identical'] for r in rows))))
