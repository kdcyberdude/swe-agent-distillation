"""Check exact native head configuration/dispatch on CPU; no numerical execution."""
import ast
import __future__
from enum import Enum
import hashlib
import json
import os
from pathlib import Path
import resource
import signal
import struct
from types import SimpleNamespace as NS

BASE = Path(__file__).resolve().parents[1]
PREP = BASE/'preparation/fp32_head_source_v502_cache'
Dtype = Enum('Dtype', ['bfloat16', 'float32', 'float16'])
calls = []
final = NS()
projected = NS(reshape=lambda *shape: (calls.append(('output_shape', shape)), final)[1])
torch = NS(dtype=Dtype, float32=Dtype.float32,
    mm=lambda x,w,**kw: (calls.append(('mm',x,w,kw)),projected)[1])
current_platform = NS(is_cuda=lambda:True, is_rocm=lambda:False,
    supported_dtypes=[Dtype.bfloat16,Dtype.float32,Dtype.float16])
_STR_DTYPE_TO_TORCH_DTYPE = {d.name:d for d in Dtype}


class PlainMethod:
    def apply(self, layer, hidden, *, bias):
        calls.append(('original_apply',layer,hidden,bias))
        return final


UnquantizedEmbeddingMethod = PlainMethod
UnquantizedLinearMethod = type('PlainLinearMethod', (PlainMethod,), {})


def load(path, name, owner=None):
    nodes = ast.parse(path.read_text()).body
    if owner:
        nodes = next(n for n in nodes if isinstance(n,ast.ClassDef) and n.name==owner).body
    node = next(n for n in nodes if isinstance(n,ast.FunctionDef) and n.name==name)
    module = ast.fix_missing_locations(ast.Module(body=[node],type_ignores=[]))
    exec(compile(module,str(path),'exec',flags=__future__.annotations.compiler_flag),globals())


if __name__ == '__main__':
    signal.alarm(15)
    resource.setrlimit(resource.RLIMIT_AS,(256*2**20,256*2**20))
    os.sched_setaffinity(0,{26});os.sched_setscheduler(0,os.SCHED_IDLE,os.sched_param(0))
    config_source=PREP/'vllm/config/model.py'
    logits_source=PREP/'model_executor/layers/logits_processor.py'
    load(config_source,'_get_head_dtype')
    load(logits_source,'_apply_head',owner='LogitsProcessor')
    for value,wanted in [(None,Dtype.bfloat16),('model',Dtype.bfloat16),('float32',Dtype.float32)]:
        assert _get_head_dtype(NS(head_dtype=value),Dtype.bfloat16,'generate')==wanted
    try:
        _get_head_dtype(NS(head_dtype='invalid'),Dtype.bfloat16,'generate')
    except ValueError:
        pass
    else:
        raise AssertionError('Native config failed to reject unsupported dtype')
    flat,transposed=object(),object()
    hidden=NS(dtype=Dtype.bfloat16,is_cuda=True,shape=(2,5,1536),reshape=lambda *shape:flat)
    # Missing .to methods cause this probe to fail if a CUDA path casts operands.
    weight=NS(t=lambda:transposed)
    head=NS(quant_method=PlainMethod(),weight=weight)
    assert _apply_head(NS(head_dtype=Dtype.bfloat16),head,hidden,None) is final
    assert calls==[('original_apply',head,hidden,None)]
    calls.clear()
    assert _apply_head(NS(head_dtype=Dtype.float32),head,hidden,None) is final
    assert calls==[('mm',flat,transposed,dict(out_dtype=Dtype.float32)),('output_shape',(2,5,-1))]
    head.quant_method=object()
    try:
        _apply_head(NS(head_dtype=Dtype.float32),head,hidden,None)
    except ValueError:
        pass
    else:
        raise AssertionError('Native fp32 path admitted a quantized head')
    cfgpath=BASE/'preparation/graph640_fd4096_v502_cache/prepared_sources/run-config.json'
    cfg=json.loads(cfgpath.read_text());modeldir=Path(cfg['model_dir'])
    rawconfig=(modeldir/'config.json').read_bytes();model=json.loads(rawconfig);text=model.get('text_config',model)
    assert model.get('head_dtype') is None and text.get('head_dtype') is None
    assert '--hf-overrides' not in cfg['vllm_extra_args']
    assert text['hidden_size']==1536 and text['vocab_size']==262144 and text['tie_word_embeddings']
    with (modeldir/'model.safetensors').open('rb') as stream:
        length=struct.unpack('<Q',stream.read(8))[0];assert length<8*2**20
        header_bytes=stream.read(length);header=json.loads(header_bytes)
    embeddings={k:v for k,v in header.items() if k.endswith('.embed_tokens.weight')
                and v.get('shape')==[262144,1536]}
    assert embeddings and all(v['dtype']=='BF16' for v in embeddings.values())
    sources=[config_source,logits_source,PREP/'model_executor/models/gemma4.py',
        PREP/'model_executor/layers/linear.py',PREP/'model_executor/layers/vocab_parallel_embedding.py',
        PREP/'torch/version.py',cfgpath,Path(__file__)]
    result=dict(passed=True,configuration_cases=4,dispatch_cases=3,default_head='bfloat16',
        native_option=dict(head_dtype='float32'),embedding_header=embeddings,
        safetensors_header_sha256=hashlib.sha256(header_bytes).hexdigest(),
        checkpoint_config_sha256=hashlib.sha256(rawconfig).hexdigest(),
        source_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
        findings='Default forwards native quant_method.apply unchanged. The native CUDA fp32-head branch calls mm with fp32 output using the same BF16 operands and preserves output shape, without operand .to casts; incompatible quantized heads are rejected. Existing tied embedding storage is BF16. Gemma4 softcapping follows projection in the resulting dtype.',
        limitations='Exact native Python dispatch with symbolic operands only; no Torch import, GPU arithmetic, precision/error, actual installed runtime route, memory, performance or quality proof. Actual-input FP64 gates, costed GPU screens and original task quality checks are required before admission. Current jobs/configuration are unchanged.')
    with (PREP/'CPU_route_proof.json').open('x') as stream:
        stream.write(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(passed=True,configuration_cases=4,dispatch_cases=3,BF16_embedding_names=list(embeddings))))
