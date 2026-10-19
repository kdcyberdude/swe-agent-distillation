"""Actual paired native host launches and independently reconstructed KV pages."""
import json
from types import FunctionType

import torch
from vllm.v1.attention.ops.triton_unified_attention import unified_attention
from inference_31b_value_columns_pairs import build
from inference_31b_value_pairs_operation import pages
from inference_31b_attention_operation import serving_pages

key=(torch.arange(66*2048).reshape(66,2048)%127).to(torch.bfloat16);value=-key
k,v,table=pages(key,value,(18,33))
assert list(k.stride())==list(v.stride())==[131072,1024,32768,1]
offset=0;page_sets=[]
for i,length in enumerate((18,33)):
    count=(length+31)//32
    assert torch.equal(k[offset:offset+count].reshape(-1,2048)[:length],key[:length])
    assert torch.equal(v[offset:offset+count].reshape(-1,2048)[:length],value[:length])
    assert torch.isnan(k[offset:offset+count].reshape(-1,2048)[length:]).all()
    assert table[i,:count].tolist()==list(range(offset,offset+count))
    page_sets.append(set(table[i,:count].tolist()));offset+=count
assert not page_sets[0]&page_sets[1] and torch.isnan(k[-1]).all() and torch.isnan(v[-1]).all()
assert table[0,1]==len(k)-1
candidate=build(unified_attention,4);router=candidate.value_columns_router
kernel_key=router.candidate.cache_key
calls=[]
class Capture:
    def __init__(self,name):self.name=name
    def __getitem__(self,grid):
        def call(*args,**kwargs):calls.append((self.name,grid,args,kwargs))
        return call
router.native=Capture('fallback');router.candidate=Capture('columns')
candidate.value_columns_host.__globals__['reduce_segments']=Capture('reduce')
candidate.native_fallback.__globals__['kernel_unified_attention']=Capture('fallback')
candidate.native_fallback.__globals__['reduce_segments']=Capture('reduce')
control=FunctionType(unified_attention.__code__,unified_attention.__globals__.copy(),unified_attention.__name__,unified_attention.__defaults__,unified_attention.__closure__)
control.__kwdefaults__=unified_attention.__kwdefaults__
control.__globals__['kernel_unified_attention']=Capture('control');control.__globals__['reduce_segments']=Capture('reduce')
reports=[]
for counts in ((5,5),(5,3),(1,1),(5,),(5,5,5)):
    sequences=len(counts);total=sum(counts)
    q=torch.zeros(total,32,512,dtype=torch.bfloat16)
    k,v=serving_pages(key[:64].repeat(sequences,1),value[:64].repeat(sequences,1))
    scales=torch.ones(()).expand(sequences,4);offsets=[0]
    for n in counts:offsets.append(offsets[-1]+n)
    kwargs=dict(q=q,k=k,v=v,out=torch.empty_like(q),cu_seqlens_q=torch.tensor(offsets,dtype=torch.int32),
        max_seqlen_q=max(counts),seqused_k=torch.full((sequences,),33,dtype=torch.int32),max_seqlen_k=33,
        softmax_scale=1.,causal=True,window_size=(-1,-1),block_table=torch.arange(sequences*2,dtype=torch.int32).reshape(sequences,2),
        softcap=0.,q_descale=None,k_descale=scales,v_descale=scales,
        kv_quant_mode=unified_attention.__globals__['KVQuantMode'].NONE,seq_threshold_3D=128,num_par_softmax_segments=16,
        softmax_segm_output=torch.empty(total,32,16,512),softmax_segm_max=torch.empty(total,32,16),softmax_segm_expsum=torch.empty(total,32,16))
    calls.clear();control(**kwargs);left=calls.copy()
    calls.clear();candidate(**kwargs);right=calls.copy()
    selected=counts in ((5,),(5,5))
    assert len(left)==len(right) and right[0][0]==('columns' if selected else 'fallback')
    for a,b in zip(left,right,strict=True):
        assert a[2]==b[2] and a[3].keys()==b[3].keys()
        assert all(a[3][key] is b[3][key] if isinstance(a[3][key],torch.Tensor) else a[3][key]==b[3][key] for key in a[3])
        assert b[1]==(a[1]+(4,) if selected and a[0]=='control' else a[1])
    reports.append(dict(counts=counts,selected=selected,native_grid=left[0][1],candidate_grid=right[0][1]))
assert router.selected==2 and not torch.cuda.is_initialized()
print(json.dumps(dict(passed=True,CPU_only=True,GPU_devices=0,model_startups=0,
    separate_KV_page_ranges_and_every_valid_BF16_word_verified=True,NaN_unused_and_guard_pages_verified=True,
    native_host_arguments_and_return_paths_preserved=True,derived_kernel_cache_key=kernel_key,launches=reports,
    scope='CPU-only real native host dispatch with GPU launches intercepted. q5 singleton/pair selected, partial pairs/q1/three requests native fallback. No GPU numerical or speed qualification.')))
