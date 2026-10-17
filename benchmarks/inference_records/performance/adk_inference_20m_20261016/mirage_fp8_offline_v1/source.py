import hashlib,json,sys,time
from pathlib import Path
import torch,triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource
sys.path.insert(0,'/home/kd/Desktop/proj/gemma_swe/benchmarks/training_perf')
from inference_mirage_fp8_graph import load
A=Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016');D=A/'mirage_fp8_export_v1';out=A/'mirage_fp8_offline_v1';out.mkdir(exist_ok=False);rows=[]
for record in json.loads((D/'manifest.json').read_text())['records']:
 f=load(D,record);signature=dict(zip(f.arg_names,['*bf16','*fp8e4nv','*fp8e4nv','*fp32','*fp32'],strict=True))
 for arch in [89,120]:
  started=time.monotonic();kernel=triton.compile(ASTSource(f,signature,{}),target=GPUTarget('cuda',arch,32),options={'num_warps':4,'num_stages':2})
  stem=Path(record['source']).stem+f'_sm{arch}';ptx=kernel.asm['ptx'];(out/(stem+'.ptx')).write_text(ptx);(out/(stem+'.cubin')).write_bytes(kernel.asm['cubin'])
  tensor=[line.strip() for line in ptx.splitlines() if 'mma.' in line];assert tensor and any('e4m3' in line for line in tensor)
  rows.append(dict(source=record['source'],source_sha256=record['source_sha256'],arch=arch,seconds=time.monotonic()-started,shared=kernel.metadata.shared,tensor_op=tensor[0],cubin_sha256=hashlib.sha256(kernel.asm['cubin']).hexdigest()))
  (out/'results.json').write_text(json.dumps(rows,indent=2)+'\n')
  print(json.dumps(rows[-1]),flush=True)
assert not torch.cuda.is_initialized()
(out/'completion.json').write_text(json.dumps(dict(completed=True,gpu_executed=False,cases=len(rows),torch=torch.__version__,triton=triton.__version__,records=rows),indent=2)+'\n')
