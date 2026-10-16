"""Exact causal512 CSR mask for the fixed unpadded FlashAttention SFT fixture."""
from contextlib import contextmanager


def create(torch,tokens,device):
    window=512;first=min(tokens,window-1)
    prefix=torch.tril_indices(first,first,device=device,dtype=torch.int32)[1]
    rows=torch.arange(first,tokens,device=device,dtype=torch.int32)
    offsets=torch.arange(1-window,1,device=device,dtype=torch.int32)
    tail=(rows[:,None]+offsets[None,:]).flatten() if tokens>=window else rows[:0]
    columns=torch.cat((prefix,tail)).view(1,1,-1)
    counts=torch.arange(1,tokens+1,device=device,dtype=torch.int32).clamp_max(window)
    crow=torch.cat((torch.zeros(1,device=device,dtype=torch.int32),counts.cumsum(0,dtype=torch.int32))).view(1,1,-1)
    values=torch.ones(columns.shape,device=device,dtype=torch.bool)
    return torch.sparse_csr_tensor(crow,columns,values,size=(1,1,tokens,tokens),device=device,check_invariants=True)


@contextmanager
def binding(torch,gemma):
    original=gemma.create_sliding_window_causal_mask
    cache={};state=dict(calls=0,bytes=0,max_bytes=128*2**20,layout='Exact boolean CSR causal512')
    def compact(*,config,inputs_embeds,attention_mask,past_key_values,position_ids,**kwargs):
        assert not kwargs and config.sliding_window==512 and config._attn_implementation=='sdpa'
        assert attention_mask is None and past_key_values is None
        assert inputs_embeds.ndim==3 and inputs_embeds.shape[0]==1 and inputs_embeds.shape[-1]==1536
        tokens=inputs_embeds.shape[1];device=inputs_embeds.device
        assert 0<tokens<=32768 and tuple(position_ids.shape)==(1,tokens)
        assert torch.equal(position_ids,torch.arange(tokens,device=device).unsqueeze(0))
        key=(tokens,device)
        if key not in cache:
            assert not cache
            mask=create(torch,tokens,device);cache[key]=mask
            state['bytes']=sum(t.numel()*t.element_size()for t in (mask.crow_indices(),mask.col_indices(),mask.values()))
            assert state['bytes']<=state['max_bytes']
            state['tokens']=tokens;state['logical_dense_bytes']=tokens*tokens;state['nnz']=mask._nnz()
        state['calls']+=1
        return cache[key]
    gemma.create_sliding_window_causal_mask=compact
    try:yield state
    finally:
        gemma.create_sliding_window_causal_mask=original
        cache.clear()
