"""Represented BF16 fixture isolates native attention probability cast, CPU only."""
import hashlib,json,math,struct
from pathlib import Path
ROOT=Path('/home/kd/Desktop/proj/gemma_swe')
STAGE=Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016/mpk_staging_v3/source')
def f32(x):return struct.unpack('<f',struct.pack('<f',x))[0]
def bf16(x):
    b=struct.unpack('<I',struct.pack('<f',x))[0];b=(b+0x7fff+((b>>16)&1))&0xffff0000
    return struct.unpack('<f',struct.pack('<I',b))[0]
def run():
    # One BF16 query dimension q=1. Two BF16 keys0,-1 give exact scores0,-1.
    # One BF16 value coordinate0,1; all remaining256/512 dimensionszero.
    p=f32(math.exp(-1.));denominator=f32(1.+p)
    staged=bf16(f32(p/denominator));native_cast_model=bf16(f32(bf16(p)/denominator))
    assert staged==.26953125 and native_cast_model==.267578125
    native=ROOT/'benchmarks/.venv/lib/python3.12/site-packages/vllm/v1/attention/ops/triton_unified_attention.py'
    callback=STAGE/'include/mirage/persistent_kernel/tasks/gemma4/gemma4_attention.cuh'
    assert 'acc += tl.dot(P.to(V.dtype), V)' in native.read_text()
    assert 'accumulator[j]+=probability*float(v[' in callback.read_text()
    result=dict(CPU_only=True,Torch_imports=0,CUDA_imports=0,fixture=dict(BF16_query_nonzero=[1],BF16_keys_nonzero=[0,-1],BF16_values_coordinate=[0,1],scores=[0,-1],head_dimensions=[256,512]),
       FP32_exp_model=p,BF16_probability=bf16(p),FP32_denominator=denominator,current_callback_BF16=staged,native_probability_cast_model_BF16=native_cast_model,
       conclusion='Actual source omits native BF16 probability cast. Fixture proves cast can change final represented output; native device fast-exp/reduction/segmentation are not executed or established by this CPU model.',
       source_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in (native,callback,Path(__file__))})
    target=ROOT/'benchmarks/inference_records/performance/adk_inference_20m_20261016/preparation/mpk_cpu/qualification_divergence/onepass_review_v2/probability_cast_reproduction.json'
    target.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
if __name__=='__main__':run()
