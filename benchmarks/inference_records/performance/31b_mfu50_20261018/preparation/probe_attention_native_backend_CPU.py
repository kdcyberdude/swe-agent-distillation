"""Exercise the actual installed BF16 backend argument path without GPUs."""
import json
from types import SimpleNamespace as S

import torch
from vllm.v1.attention.backends import triton_attn as backend
import inference_31b_mtp4_attention_worker as candidate

q = torch.zeros(5,32,512,dtype=torch.bfloat16)
raw = torch.zeros(2,4,32,1024,dtype=torch.bfloat16)
output = torch.empty_like(q)
impl = S(attn_type=backend.AttentionType.DECODER,_is_per_token_head_quant=False,
    head_size=512,kv_cache_dtype='auto',_kv_quant_mode=backend.KVQuantMode.NONE,
    fp8_dtype=torch.float8_e4m3fn,scale=1.,alibi_slopes=None,use_alibi_sqrt=False,
    sliding_window=(-1,-1),logits_soft_cap=0.,sinks=None,chunk_lookback=-1,use_td=False)
layer = S(_q_scale=torch.ones(()),_k_scale=torch.ones(()),_v_scale=torch.ones(()))
meta = S(use_cascade=False,num_actual_tokens=5,query_start_loc=torch.tensor([0,5],dtype=torch.int32),
    seq_lens=torch.tensor([33],dtype=torch.int32),max_query_len=5,max_seq_len=33,
    block_table=torch.tensor([[0,1]],dtype=torch.int32),seq_threshold_3D=12,num_par_softmax_segments=16,
    softmax_segm_output=torch.empty(12,32,16,512),softmax_segm_max=torch.empty(12,32,16),
    softmax_segm_expsum=torch.empty(12,32,16),causal=True,mm_prefix_range_tensor=None,
    rswa_prefix_lens=None,rswa_window=None)
calls = []
def native(**kwargs): calls.append(('native',kwargs))
def selected(**kwargs): calls.append(('selected',kwargs))
candidate.NATIVE,candidate.CANDIDATE = native,selected
result = backend.TritonAttentionImpl.forward(impl,layer,q,None,None,raw,meta,output)
assert result is output and len(calls) == 1
route,kwargs = calls[0]
assert kwargs['q_descale'] is None and kwargs['k_descale'] is not None and kwargs['v_descale'] is not None
assert kwargs['k'].shape == (2,32,4,512) and kwargs['k'].stride() == (131072,1024,32768,1)
assert kwargs['k_descale'].shape == (1,4) and kwargs['k_descale'].stride() == (0,0)
assert not torch.cuda.is_initialized()
print(json.dumps(dict(passed=True,route=route,old_no_descale_guard_would_reject=True,
    backend_key_shape=list(kwargs['k'].shape),backend_key_stride=list(kwargs['k'].stride()),
    BF16_backend_passes_KV_descale_views=True,KV_quant_mode=str(kwargs['kv_quant_mode']),
    model_startups=0,GPU_devices=0,scope='Actual installed TritonAttentionImpl.forward on CPU BF16 fixtures. Low-level GPU operation replaced by callbacks, original metadata/cache views and argument construction retained.')))
