"""Default-off resident FP32 attention tiles for small-GRPO learner capacity.

Keeps represented BF16 inputs, FP32 score/softmax/AV and shared-KV fan-in.
Floating-point accumulation order changes: numerical/quality qualification held.
No rewards, learner updates, actor changes or complete-cycle claims here.
"""
from contextlib import contextmanager
from types import MethodType, SimpleNamespace

QUERY_TILE = 256


@contextmanager
def binding(policy, torch, attention, *, enabled=False):
    if not enabled or policy.config.num_hidden_layers != 35 or policy.config.sliding_window != 512:
        raise ValueError('Explicit original35-layer/512-window learner binding')
    from torch.utils.checkpoint import checkpoint
    from transformers.models.gemma4.modeling_gemma4 import repeat_kv
    old_attention, old_forward = attention.attention_forward, policy.forward
    def tile(query, keys, values, start, kstart, window):
        qpos = torch.arange(start,start+query.shape[2],device=query.device)[:,None]
        kpos = torch.arange(kstart,kstart+keys.shape[2],device=query.device)[None,:]
        allowed = kpos <= qpos
        if window is not None:
            allowed &= kpos > qpos-window
        scores = torch.matmul(query,keys.transpose(2,3))
        # Match the original additive finite mask, including masked entries.
        scores = scores + torch.where(allowed,0.0,torch.finfo(torch.bfloat16).min)[None,None]
        probabilities = torch.nn.functional.softmax(scores,dim=-1,dtype=torch.float32)
        return torch.matmul(probabilities,values).to(torch.bfloat16)
    def forward(module,query,key,value,attention_mask,dropout=0.,scaling=None,softcap=None,**kwargs):
        length = query.shape[2]
        if (torch.backends.cuda.matmul.allow_tf32 or dropout!=0 or scaling!=1. or softcap is not None
                or kwargs.get('output_attentions',False) or query.dtype!=torch.bfloat16
                or key.dtype!=query.dtype or value.dtype!=query.dtype
                or query.shape[:2]!=(1,8) or key.shape[:2]!=(1,1)
                or query.shape[2:]!=key.shape[2:] or key.shape!=value.shape
                or query.shape[-1] not in (256,512) or not 1<length<=32768
                or attention_mask.length!=length or attention_mask.window!=module.sliding_window):
            raise ValueError('Original BF16/GQA8/scale1/no-dropout compact causal/local mask contract')
        q32 = query.float()
        k32 = repeat_kv(key.float(),8)
        v32 = repeat_kv(value.float(),8)
        pieces = []
        window = module.sliding_window
        for start in range(0,length,QUERY_TILE):
            end = min(start+QUERY_TILE,length)
            kstart = 0 if window is None else max(0,start-window+1)
            args = (q32[:,:,start:end],k32[:,:,kstart:end],v32[:,:,kstart:end],start,kstart,window)
            piece = checkpoint(tile,*args,use_reentrant=False) if torch.is_grad_enabled() else tile(*args)
            pieces.append(piece)
        output = torch.cat(pieces,dim=2).transpose(1,2).contiguous()
        if output.requires_grad:
            output.register_hook(attention.require_gradient_precision)
        if attention._active_calls is not None:
            attention._active_calls.append(dict(layer_idx=module.layer_idx,actual_tokens=length,
                head_dim=query.shape[-1],window=window,query_tile=QUERY_TILE,compact_mask=True,
                shared_FP32_casts=True,precision='FP32 score/softmax/AV; BF16 output'))
        return output,None
    def policy_forward(_policy,ids):
        if ids.ndim!=2 or ids.shape[0]!=1 or not 1<ids.shape[1]<=32768:
            raise ValueError('One complete original segment <=32768 tokens')
        masks = {kind:SimpleNamespace(length=ids.shape[1],window=512 if kind=='sliding_attention' else None)
                 for kind in _policy.text_model.unique_layer_types}
        return _policy.text_model(input_ids=ids,use_cache=False,attention_mask=masks).last_hidden_state
    replacement = MethodType(policy_forward,policy)
    attention.attention_forward, policy.forward = forward,replacement
    try:
        yield
    finally:
        if attention.attention_forward is not forward or policy.forward is not replacement:
            raise ValueError('Owned learner attention/forward binding changed')
        attention.attention_forward,policy.forward = old_attention,old_forward


if __name__ == '__main__':
    print('{"default_off":true,"GPU_calls":0,"numerical_qualified":false,"full_cycle_qualified":false}')
