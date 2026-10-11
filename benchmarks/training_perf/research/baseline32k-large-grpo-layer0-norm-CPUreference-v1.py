"""Tiny direct-scale Gemma4 normalization reference on one retained BF16 row."""
import argparse
import ast
from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path
import resource
import struct
import time

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
SITE=ROOT/'benchmarks/.venv/lib/python3.12/site-packages'
BASE=ROOT/'models/gemma-4-31b-it-qat-w4a16-ct/model.safetensors'
HF=SITE/'transformers/models/gemma4/modeling_gemma4.py'
IR=SITE/'vllm/ir/ops/layernorm.py'
LOADER=SITE/'vllm/model_executor/model_loader/weight_utils.py'
NATIVE_MODEL=SITE/'vllm/model_executor/models/gemma4.py'
NATIVE_NORM=SITE/'vllm/model_executor/layers/layernorm.py'
EMBED_REF=HERE/'baseline32k-large-grpo-embedding-row-CPUreference-v1.json'
LEARNER=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/baseline32k-large-grpo-original-first-wave-passive-learner-KV-q-diagnostic-v13/worker/rank1.learner-first-layer-witness.json'
OUTPUT=HERE/'baseline32k-large-grpo-layer0-norm-CPUreference-v1.json'
FIXTURE=HERE/'baseline32k-large-grpo-layer0-norm-CPUfixture-v1.json'
def read(path):return json.loads(path.read_text())
def ref(path):return dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())
def stat(path):
    x=path.stat();return [x.st_dev,x.st_ino,x.st_size,x.st_mtime_ns,x.st_ctime_ns]
def extract(path,name,namespace):
    node=next(x for x in ast.parse(path.read_text()).body if isinstance(x,(ast.FunctionDef,ast.ClassDef)) and x.name==name)
    node.decorator_list=[]
    exec(compile(ast.fix_missing_locations(ast.Module(body=[node],type_ignores=[])),str(path)+':CPU_source_body','exec'),namespace)
    return namespace[name]
def write(path,value):
    with path.open('x') as stream:json.dump(value,stream,indent=2);stream.write('\n')
def raw(torch,value):return value.detach().contiguous().view(torch.uint8).numpy().tobytes()
def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='' and os.sched_getaffinity(0)=={45}
    started=time.monotonic();embedding=read(EMBED_REF);before=stat(BASE)
    assert before==embedding['checkpoint_stat_after']
    vectors={};rows={};read_bytes=0
    with BASE.open('rb') as stream:
        length=struct.unpack('<Q',stream.read(8))[0];header_raw=stream.read(length);read_bytes+=8+length
        assert length<=2**20 and hashlib.sha256(header_raw).hexdigest()==embedding['header_sha256']
        header=json.loads(header_raw)
        for suffix,shape in [('input_layernorm.weight',[5376]),('self_attn.k_norm.weight',[256]),('self_attn.q_norm.weight',[256])]:
            name='model.language_model.layers.0.'+suffix;meta=header[name]
            start,end=meta['data_offsets'];assert meta['dtype']=='BF16' and meta['shape']==shape and end-start==2*shape[0]
            stream.seek(8+length+start);payload=stream.read(end-start);read_bytes+=len(payload)
            assert len(payload)==end-start
            vectors[suffix]=payload;rows[name]=dict(dtype='BF16',shape=shape,absolute_file_offset=8+length+start,
                bytes=len(payload),sha256=hashlib.sha256(payload).hexdigest())
    after=stat(BASE);assert after==before and read_bytes<=32*2**20
    import torch
    assert not torch.cuda.is_initialized()
    hidden=next(x for x in read(LEARNER)['boundaries'] if x['boundary']==0)
    input_raw=bytes.fromhex(hidden['BF16_hex'])
    assert hashlib.sha256(input_raw).hexdigest()==embedding['BF16_scaled_embedding_reference_sha256']
    x=torch.frombuffer(bytearray(input_raw),dtype=torch.bfloat16).clone().reshape(1,5376)
    w=torch.frombuffer(bytearray(vectors['input_layernorm.weight']),dtype=torch.bfloat16).clone()
    namespace=dict(torch=torch,nn=torch.nn,Tensor=object)
    hf=extract(HF,'Gemma4RMSNorm',namespace)(5376,eps=1e-6).to(dtype=torch.bfloat16)
    loader=extract(LOADER,'default_weight_loader',dict(torch=torch))
    loader(hf.weight,w);assert raw(torch,hf.weight)==vectors['input_layernorm.weight']
    native=extract(IR,'rms_norm',dict(torch=torch,Tensor=object))
    with torch.no_grad():
        actual_hf=hf(x);actual_native=native(x,w,1e-6)
        reference64=x.double()*(x.double().square().mean(-1,keepdim=True)+1e-6).pow(-.5)*w.double()
        reference32=x.float()*torch.rsqrt(x.float().square().mean(-1,keepdim=True)+1e-6)*w.float()
    def compare(value,reference):
        difference=value.double()-reference.double();absolute=difference.abs().reshape(-1);order=absolute.argsort(descending=True)
        return dict(relative_L2=float(difference.norm()/reference.double().norm()),mean_abs=float(absolute.mean()),
            max_abs=float(absolute.max()),P90_abs=float(absolute.sort().values[int(.9*absolute.numel())]),
            top_outliers=[dict(dimension=int(i),value=float(value.reshape(-1)[i]),reference=float(reference.reshape(-1)[i]),
                absolute_error=float(absolute[i])) for i in order[:8]])
    fixture=dict(input_prediction_position=1609,input_token_id=107,input_shape=[1,5376],dtype='BF16',
        BF16_input_hex=input_raw.hex(),BF16_input_sha256=hashlib.sha256(input_raw).hexdigest(),
        direct_BF16_scale_vectors={name:dict(shape=rows['model.language_model.layers.0.'+name]['shape'],
            BF16_hex=value.hex(),sha256=hashlib.sha256(value).hexdigest()) for name,value in vectors.items()},
        original_model_stat=before,actual_native_pre_QKV_input_retained=False)
    write(FIXTURE,fixture)
    value=dict(checked_at_UTC=datetime.now(timezone.utc).isoformat(),CPU_affinity=[45],actual_seconds=time.monotonic()-started,
        peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,CUDA_initialized=torch.cuda.is_initialized(),
        checkpoint_stat_before=before,checkpoint_stat_after=after,actual_checkpoint_bytes_read=read_bytes,selected_vectors=rows,
        source_contract=dict(native_Gemma4_class='RMSNorm, direct learned weight, not GemmaRMSNorm',
            HF_Gemma4_class='Gemma4RMSNorm, direct learned weight initializedones',
            additive_1_plus_weight_used=False,actual_CPU_default_weight_loader_preserved_BF16_bytes=True,
            native_IR_rounding='FP32 normalization, cast normalized result to BF16 scale dtype, BF16 multiply',
            stock_HF_rounding='FP32 normalization and direct FP32 scale multiply, thenBF16',
            actual_current_learner='Original factory25 _C.rms_norm; no actual C GPU operation executed in this CPU diagnostic.'),
        native_IR_BF16_vs_stock_HF_BF16=compare(actual_native,actual_hf),
        native_IR_BF16_vs_FP64_operation_reference=compare(actual_native,reference64),
        stock_HF_BF16_vs_FP64_operation_reference=compare(actual_hf,reference64),
        FP32_reference_vs_FP64_operation_reference=compare(reference32,reference64),
        source_native_IR_output_BF16_sha256=hashlib.sha256(raw(torch,actual_native)).hexdigest(),
        source_HF_output_BF16_sha256=hashlib.sha256(raw(torch,actual_hf)).hexdigest(),
        HF_native_equal_output_elements=int((actual_native==actual_hf).sum()),elements=5376,
        actual_native_pre_QKV_input_measured=False,actual_native_norm_GPU_output_measured=False,actual_learner_C_norm_GPU_output_measured=False,
        scope='One represented learner embedding row and actual checkpoint directscale. CPU FP64 is a tiny operation reference, no FP64 GPU/model computation. Actual native compiled norm/body operands remain unknown.',
        causal_attribution_to_original_q_gap=False,wholemodel_numerical_qualified=False,training_quality_qualified=False,
        optimizer_steps=0,new_rollouts=0,MFU=None,
        evidence=[ref(path) for path in (Path(__file__).resolve(),HF,IR,LOADER,NATIVE_MODEL,NATIVE_NORM,EMBED_REF,LEARNER,FIXTURE)])
    assert value['peak_RSS_bytes']<=2*2**30 and not value['CUDA_initialized']
    write(OUTPUT,value)
    print(json.dumps(dict(output=ref(OUTPUT),seconds=value['actual_seconds'],model_bytes_read=read_bytes,
        additive_1_plus_weight_used=False,equal_elements=value['HF_native_equal_output_elements'],
        native_HF_max_abs=value['native_IR_BF16_vs_stock_HF_BF16']['max_abs'])))
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--CPU-reference',action='store_true')
    if parser.parse_args().CPU_reference:main()
    else:print('{"default_off":true,"GPU_framework_calls":0}')
