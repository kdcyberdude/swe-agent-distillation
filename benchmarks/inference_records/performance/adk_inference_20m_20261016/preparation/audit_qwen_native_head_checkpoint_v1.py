import hashlib,json,pathlib
import torch
from safetensors import safe_open
torch.set_num_threads(2)
root=pathlib.Path('/home/kd/Desktop/proj/gemma_swe');art=pathlib.Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016');model=pathlib.Path('/alex/gemma_swe_artifacts/mirage_inference_20261015/models/Qwen3.8-27B-FP8')
worker=art/'qwen32k_native_snapshot_v1/runs/20261016T182938Z-f76eb9ff/native_snapshot/workers/gpu-1738707b-dfa6-96df-839a-a291d4272011';report=json.loads((worker/'report.json').read_text());parameter=report['parameters']['target:language_model.lm_head.weight']
index=json.loads((model/'model.safetensors.index.json').read_text());source=model/index['weight_map']['lm_head.weight'];digest=hashlib.sha256();copied=0
with safe_open(source,framework='pt',device='cpu') as handle:
 view=handle.get_slice('lm_head.weight');assert list(view.get_shape())==parameter['shape']
 for start in range(0,parameter['shape'][0],4096):
  tensor=view[start:min(start+4096,parameter['shape'][0])];assert tensor.dtype==torch.bfloat16
  raw=tensor.contiguous().view(torch.uint8).numpy();digest.update(raw);copied+=raw.nbytes
 actual=torch.load(worker/'head.pt',map_location='cpu',weights_only=True);weights=torch.cat([view[int(i):int(i)+1] for i in actual['columns']]);expected=actual['hidden'].double()@weights.double().t()
error=(expected-actual['reference']).abs().max().item()
assert copied==parameter['bytes'] and digest.hexdigest()==parameter['sha256'] and error<1e-8
result=dict(passed=True,whole_original_head_bytes=copied,whole_original_head_tensor_sha256=digest.hexdigest(),loaded_head_equals_original_checkpoint=True,
 seven_column_F64_reference_max_abs_CPU_GPU_difference=error,source=str(source),worker_report_sha256=hashlib.sha256((worker/'report.json').read_bytes()).hexdigest(),
 snapshot_sha256=hashlib.sha256((worker/'head.pt').read_bytes()).hexdigest(),scope='CPU streaming hash of every original BF16 head row equals actual loaded GPU parameter fingerprint. Independent seven-column FP64 reconstruction uses original checkpoint rows and captured real BF16 hidden input. First engine only; no whole-model or cross-engine quality/performance claim.')
path=root/'benchmarks/inference_records/performance/adk_inference_20m_20261016/preparation/qwen_native_head_checkpoint_audit_v1.json';path.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
