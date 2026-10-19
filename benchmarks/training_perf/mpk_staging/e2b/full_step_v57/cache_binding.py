"""Native Triton paged KV -> explicit contiguous state, with no reinterpretation.

Import/planning is CPU-only. pack_native_cache() performs device copies ONLY
inside a coordinator-admitted native prefill observer. No model mathematics.
"""
from dataclasses import dataclass

@dataclass(frozen=True)
class GatherPlan:
    start:int
    stop:int
    slots:tuple
    pages:tuple
    block_size:int
    head_dim:int


def gather_plan(block_table,cache_shape,seq_len,window):
    if len(cache_shape)!=4 or cache_shape[1]!=1 or cache_shape[3] not in (512,1024):
        raise ValueError('require original Triton cache [blocks,1,block_size,2D]')
    blocks,_,bs,twice=cache_shape
    if blocks<1 or bs<1 or seq_len<1 or seq_len>32768 or window not in (0,512):
        raise ValueError('invalid native cache dimensions/context/window')
    start=max(0,seq_len-window) if window else 0
    if len(block_table)<(seq_len+bs-1)//bs:
        raise ValueError('truncated logical native block table')
    slots=[];pages=[]
    for position in range(start,seq_len):
        page=int(block_table[position//bs])
        if page<0 or page>=blocks:raise ValueError('required native page is unavailable')
        slots.append(page*bs+position%bs)
        pages.append(page)
    return GatherPlan(start,seq_len,tuple(slots),tuple(pages),bs,twice//2)


def pack_native_cache(cache,plan):
    import torch
    if cache.device.type!='cuda' or cache.dtype!=torch.bfloat16 or cache.ndim!=4:
        raise ValueError('copy only original CUDA BF16 native KV')
    if tuple(cache.shape)[1:]!=(1,plan.block_size,2*plan.head_dim):
        raise ValueError('native cache shape changed after planning')
    # Gather physical page/offset pairs with ACTUAL native strides. Never
    # flatten/reshape the entire native cache: page padding could force a hidden
    # multi-GiB copy. These index vectors and gathers cover ONLY required tokens.
    pages=torch.tensor(plan.pages,dtype=torch.int64,device=cache.device)
    offsets=torch.tensor(tuple(slot%plan.block_size for slot in plan.slots),dtype=torch.int64,device=cache.device)
    keys=torch.empty((32768,plan.head_dim),dtype=cache.dtype,device=cache.device)
    values=torch.empty_like(keys)
    keys[plan.start:plan.stop].copy_(cache[pages,0,offsets,:plan.head_dim])
    values[plan.start:plan.stop].copy_(cache[pages,0,offsets,plan.head_dim:])
    # Uninitialized positions before sliding valid_start are never read: adapter
    # must reject replay/position rewind before the exported prompt boundary.
    ready=torch.cuda.Event()
    ready.record(torch.cuda.current_stream(cache.device))
    return {'k':keys,'v':values,'valid_start':plan.start,'valid_stop':plan.stop,
            'head_dim':plan.head_dim,'source_cache_shape':tuple(cache.shape),
            'source_cache_stride':tuple(cache.stride()),'block_table_pages':plan.pages,
            'native_cache_shape':tuple(cache.shape),'native_cache_stride':tuple(cache.stride()),
            'source_seq_len':plan.stop,'source_backend':'vllm.v1.attention.backends.triton_attn.TritonAttentionImpl',
            'device_index':int(cache.device.index),'block_table_used':tuple(dict.fromkeys(plan.pages)),
            'producer_event':ready}


def stop_policy(generation_config,max_tokens,prompt_tokens):
    ids=generation_config.get('eos_token_id')
    if not isinstance(ids,list) or set(ids)!={1,106,50}:
        raise ValueError('require actual original E2B generation-config EOS ids')
    if max_tokens<1 or prompt_tokens<1 or prompt_tokens+max_tokens>32768:
        raise ValueError('preserve combined32K remaining-generation limit')
    return {'eos_ids':frozenset(ids),'primary_eos_id':1,'max_tokens':max_tokens,'prompt_tokens':prompt_tokens}


def generate_greedy(first_token,step,policy,retain=None):
    """Executable HOST loop around a real persistent model step; not GPU loop.

    First token comes from native prefill. step consumes the previous token at
    its absolute position and returns an actual integer from original logits.
    No fake step/default callback or reference response is supplied here.
    """
    if not callable(step):raise NotImplementedError('actual persistent model step required')
    tokens=[]
    token=int(first_token)
    while True:
        if token<0 or token>=262144:raise ValueError('invalid generated vocabulary token')
        tokens.append(token)
        if retain is not None:retain(tuple(tokens))
        if token in policy['eos_ids']:
            return {'token_ids':tokens,'finish_reason':'stop',
                    'stop_reason':None if token==policy['primary_eos_id'] else token}
        if len(tokens)>=policy['max_tokens']:
            return {'token_ids':tokens,'finish_reason':'length','stop_reason':None}
        position=policy['prompt_tokens']+len(tokens)-1
        if position>=32768:raise ValueError('decode exceeds combined32K')
        token=int(step(token,position))
