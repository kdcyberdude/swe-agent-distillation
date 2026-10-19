"""Installed JIT/source and actual native host launch proof, no GPU/model."""
import inspect
import json
from types import FunctionType

import torch
from triton.runtime.jit import _triton_jit_function_registry
from vllm.v1.attention.ops.triton_unified_attention import unified_attention
from inference_31b_attention_operation import serving_pages
from inference_31b_value_columns import build

native_kernel=unified_attention.__globals__['kernel_unified_attention']
original_source=native_kernel.src;original_key=native_kernel.cache_key
registry_key=f'{native_kernel.module}:{native_kernel.fn.__qualname__}'
reports=[];candidate_keys=[]
for parts in (2,4):
    candidate=build(unified_attention,parts);router=candidate.value_columns_router
    kernel=router.candidate;candidate_keys.append(kernel.cache_key)
    assert inspect.signature(kernel.fn)==inspect.signature(native_kernel.fn)
    assert candidate.__kwdefaults__==unified_attention.__kwdefaults__
    assert kernel.cache_key!=original_key and kernel.src!=original_source
    assert native_kernel.src==original_source and native_kernel.cache_key==original_key
    assert _triton_jit_function_registry[registry_key] is native_kernel
    calls=[]
    class Capture:
        def __init__(self,name):self.name=name
        def __getitem__(self,grid):
            def launch(*args,**kwargs):calls.append((self.name,grid,args,kwargs))
            return launch
    router.native=Capture('fallback');router.candidate=Capture('columns')
    control=FunctionType(unified_attention.__code__,unified_attention.__globals__.copy(),
        unified_attention.__name__,unified_attention.__defaults__,unified_attention.__closure__)
    control.__kwdefaults__=unified_attention.__kwdefaults__.copy()
    control.__globals__['kernel_unified_attention']=Capture('control')
    control.__globals__['reduce_segments']=candidate.__globals__['reduce_segments']=Capture('reduce')
    observed=[]
    for count in (5,4,1):
        q=torch.zeros(count,32,512,dtype=torch.bfloat16)
        k,v=serving_pages(torch.zeros(33,2048,dtype=torch.bfloat16),torch.ones(33,2048,dtype=torch.bfloat16))
        scales=torch.ones((),dtype=torch.float32).expand(1,4)
        kwargs=dict(q=q,k=k,v=v,out=torch.empty_like(q),cu_seqlens_q=torch.tensor([0,count],dtype=torch.int32),
            max_seqlen_q=count,seqused_k=torch.tensor([33],dtype=torch.int32),max_seqlen_k=33,
            softmax_scale=1.,causal=True,window_size=(-1,-1),block_table=torch.arange(len(k),dtype=torch.int32)[None],
            softcap=0.,q_descale=None,k_descale=scales,v_descale=scales,
            kv_quant_mode=unified_attention.__globals__['KVQuantMode'].NONE,seq_threshold_3D=128,num_par_softmax_segments=16,
            softmax_segm_output=torch.empty(count,32,16,512),softmax_segm_max=torch.empty(count,32,16),
            softmax_segm_expsum=torch.empty(count,32,16))
        calls.clear();control(**kwargs);left=calls.copy()
        calls.clear();candidate(**kwargs);right=calls.copy()
        assert len(left)==len(right)
        for a,b in zip(left,right,strict=True):
            assert a[2]==b[2] and a[3].keys()==b[3].keys()
            assert all((a[3][key] is b[3][key]) if isinstance(a[3][key],torch.Tensor) else a[3][key]==b[3][key] for key in a[3])
            assert b[1]==(a[1]+(parts,) if count==5 and a[0]=='control' else a[1])
        assert right[0][0]==('columns' if count==5 else 'fallback')
        observed.append(dict(queries=count,native_grid=left[0][1],candidate_grid=right[0][1],all_native_arguments_preserved=True))
    assert router.selected==1 and router.fallback==2
    reports.append(dict(parts=parts,source_and_native_registry_unchanged=True,candidate_cache_key=kernel.cache_key,host_launches=observed))
assert len(set(candidate_keys))==2 and not torch.cuda.is_initialized()
print(json.dumps(dict(passed=True,CPU_only=True,GPU_devices=0,model_startups=0,comparisons=reports,
    scope='Actual installed JIT cloning/cache identity and native host dispatch executed on CPU tensors with only GPU launches intercepted. Custom2D grid adds2/4 value-column parts; all native argument objects, nativeq4/q1fallback and native reduction launch preserved. No GPU compilation, output accuracy, speed, model quality or MFU proof.')))
