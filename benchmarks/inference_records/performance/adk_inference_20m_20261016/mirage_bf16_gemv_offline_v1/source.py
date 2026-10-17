import json,sys,hashlib
from pathlib import Path
import torch,triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource
sys.path.insert(0,'/home/kd/Desktop/proj/gemma_swe/benchmarks/training_perf')
from inference_mirage_fp8_graph import load
A=Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016');D=A/'mirage_bf16_gemv_export_v1';out=A/'mirage_bf16_gemv_offline_v1';out.mkdir(exist_ok=False);rows=[]
for r in json.loads((D/'manifest.json').read_text())['records']:
 f=load(D,r);kernel=triton.compile(ASTSource(f,dict(zip(f.arg_names,['*bf16']*3,strict=True)),{}),target=GPUTarget('cuda',120,32),options={'num_warps':4,'num_stages':2});ptx=kernel.asm['ptx'];assert 'mma.sync' not in ptx
 (out/(Path(r['source']).stem+'.ptx')).write_text(ptx);(out/(Path(r['source']).stem+'.cubin')).write_bytes(kernel.asm['cubin'])
 rows.append(dict(source=r['source'],shared=kernel.metadata.shared,source_sha256=r['source_sha256'],cubin_sha256=hashlib.sha256(kernel.asm['cubin']).hexdigest()))
assert not torch.cuda.is_initialized()
(out/'completion.json').write_text(json.dumps(dict(completed=True,gpu_executed=False,cases=len(rows),arch=120,rows=rows),indent=2)+'\n');print(json.dumps(dict(cases=len(rows),max_shared=max(r['shared'] for r in rows))))
