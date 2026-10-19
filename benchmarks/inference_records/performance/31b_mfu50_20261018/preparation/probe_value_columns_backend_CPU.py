"""Real installed backend slices padding and selects paired column attention."""
import json
from types import SimpleNamespace as S

import torch
from vllm.v1.attention.backends import triton_attn as backend
import inference_31b_value_columns_worker as candidate

router=candidate.CANDIDATE.value_columns_router
calls=[]
class Capture:
    def __init__(self,name,kernel=None):
        self.name=name
        if kernel is not None:self.src=kernel.src
    def __getitem__(self,grid):
        def call(*args,**kwargs):calls.append((self.name,grid,kwargs))
        return call
router.native=Capture('native',router.native);router.candidate=Capture('columns',router.candidate)
candidate.CANDIDATE.value_columns_host.__globals__['reduce_segments']=Capture('reduce')
candidate.CANDIDATE.native_fallback.__globals__['kernel_unified_attention']=Capture('native')
candidate.CANDIDATE.native_fallback.__globals__['reduce_segments']=Capture('reduce')
impl=S(attn_type=backend.AttentionType.DECODER,_is_per_token_head_quant=False,
    head_size=512,kv_cache_dtype='auto',_kv_quant_mode=backend.KVQuantMode.NONE,
    fp8_dtype=torch.float8_e4m3fn,scale=1.,alibi_slopes=None,use_alibi_sqrt=False,
    sliding_window=(-1,-1),logits_soft_cap=0.,sinks=None,chunk_lookback=-1,use_td=False)
layer=S(_q_scale=torch.ones(()),_k_scale=torch.ones(()),_v_scale=torch.ones(()))
q=torch.zeros(16,32,512,dtype=torch.bfloat16);raw=torch.zeros(4,4,32,1024,dtype=torch.bfloat16)
out=torch.full_like(q,float('nan'));reports=[]
for counts in ((5,5),(5,2),(1,1)):
    total=sum(counts)
    meta=S(use_cascade=False,num_actual_tokens=total,query_start_loc=torch.tensor([0,counts[0],total],dtype=torch.int32),
        seq_lens=torch.tensor([33,33],dtype=torch.int32),max_query_len=max(counts),max_seq_len=33,
        block_table=torch.tensor([[0,1],[2,3]],dtype=torch.int32),seq_threshold_3D=12,num_par_softmax_segments=16,
        softmax_segm_output=torch.empty(12,32,16,512),softmax_segm_max=torch.empty(12,32,16),
        softmax_segm_expsum=torch.empty(12,32,16),causal=True,mm_prefix_range_tensor=None,rswa_prefix_lens=None,rswa_window=None)
    calls.clear();result=backend.TritonAttentionImpl.forward(impl,layer,q,None,None,raw,meta,out)
    assert result is out and len(calls)==(2 if max(counts)==1 else 1)
    name,grid,kwargs=calls[0]
    assert name==('columns' if counts==(5,5) else 'native')
    assert kwargs['query_ptr'].shape==(total,32,512) and kwargs['output_ptr'].shape==(total,32,512)
    assert kwargs['key_cache_ptr'].stride()==(131072,1024,32768,1)
    assert kwargs['k_scale'].shape==(2,4) and kwargs['k_scale'].stride()==(0,0)
    reports.append(dict(counts=counts,route=name,grid=grid,padded_rows_excluded=True,actual_KV_scales_and_views_preserved=True))
witness=candidate.ColumnCPUFeedbackWitness.gemma31b_value_columns_witness(S(rank=0))
assert witness['installed'] and witness['native_delegate'] and witness['selected_host_launches']==1
assert witness['selected_shapes']==[((10,32,512),(4,32,4,512),2)]
assert not torch.cuda.is_initialized()
print(json.dumps(dict(passed=True,CPU_only=True,GPU_devices=0,model_startups=0,launches=reports,
    witness=witness,scope='Actual TritonAttentionImpl.forward including16row padded input and native scalar scale views; GPU launches intercepted. Positive paired path, partial/q1 fallbacks, output identity and worker installation verified. No GPU model accuracy/speed proof.')))
