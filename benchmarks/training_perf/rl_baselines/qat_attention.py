"""Inference-only D512 SDPA route and actual31B geometry qualification."""
from types import SimpleNamespace
CHUNK = 512


def install(torch, result):
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    native = ALL_ATTENTION_FUNCTIONS['sdpa']
    result['qat_prefill_allocator_clears'] = 0

    def routed(module, query, key, value, attention_mask, **kwargs):
        if query.shape[-2] > 1024 and not torch.is_grad_enabled():
            # Initializer/unshard scratch left fragmented reserved blocks;
            # release unused allocations before native mask conversion.
            torch.cuda.empty_cache()
            result['qat_prefill_allocator_clears'] += 1
        if torch.is_grad_enabled():
            raise ValueError('QAT generation route must not replace learner attention')
        groups = query.shape[1] // key.shape[1]
        states = torch.empty(query.shape[0],query.shape[2],query.shape[1],query.shape[3],
                             device=query.device,dtype=query.dtype)
        causal = kwargs.get('is_causal',getattr(module,'is_causal',True))
        causal = causal is not False and query.shape[-2]>1
        for head in range(0,query.shape[1],8):
            first,last = head//groups,(head+8)//groups
            repeated_k = key[:,first:last].repeat_interleave(groups,dim=1)
            repeated_v = value[:,first:last].repeat_interleave(groups,dim=1)
            for start in range(0,query.shape[-2],CHUNK):
                end = min(start+CHUNK,query.shape[-2])
                mask = attention_mask
                if mask is not None:
                    mask = mask[...,start:end,:] if mask.shape[-2]>1 else mask
                elif causal:
                    # Match native SDPA's upper-left causal convention. Cached
                    # multi-query prefix masks already arrive explicitly.
                    mask = (torch.arange(key.shape[-2],device=query.device)[None,:]
                            <=torch.arange(start,end,device=query.device)[:,None])[None,None]
                with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION]):
                    part = torch.nn.functional.scaled_dot_product_attention(query[:,head:head+8,start:end],
                        repeated_k,repeated_v,attn_mask=mask,scale=kwargs.get('scaling'),
                        dropout_p=0.,is_causal=False)
                states[:,start:end,head:head+8] = part.transpose(1,2)
            del repeated_k,repeated_v,part
        return states, None

    # BF16 represented inputs; predeclared2% relative-L2 limit against FP64.
    cases = []
    with torch.no_grad():
      for dim,kv_heads in [(512,4),(256,16)]:
        module = SimpleNamespace(num_key_value_groups=32//kv_heads,is_causal=True)
        for name, qlen, klen in [('causal',1024,1024), ('masked_tail',1024,1024), ('cached_prefix',768,1024)]:
            q = torch.randn(1,32,qlen,dim,device=0,dtype=torch.bfloat16) / dim**.25
            k = torch.randn(1,kv_heads,klen,dim,device=0,dtype=torch.bfloat16) / dim**.25
            v = torch.randn_like(k)
            mask = None
            if name!='causal':
                positions = torch.arange(qlen,device=0)[:,None]+(klen-qlen)
                mask = (torch.arange(klen,device=0)[None,:]<=positions)[None,None]
                if name=='masked_tail':
                    mask[:,:,:,-8:] = False
                    if dim==256:
                        mask &= torch.arange(klen,device=0)[None,None,None,:]>positions[None,None]-128
            expanded_k, expanded_v = k.repeat_interleave(module.num_key_value_groups,1), v.repeat_interleave(module.num_key_value_groups,1)
            with sdpa_kernel([SDPBackend.MATH]):
                ref = torch.nn.functional.scaled_dot_product_attention(q.double(),expanded_k.double(),
                    expanded_v.double(),attn_mask=mask,is_causal=mask is None,scale=1.).transpose(1,2)
                old = native(module,q,k,v,mask,scaling=1.,dropout=0.)[0]
            new = routed(module,q,k,v,mask,scaling=1.)[0]
            comparisons = {}
            for label, actual in [('native',old),('candidate',new)]:
                difference = (actual.double()-ref).abs()
                error = float(difference.norm()/ref.norm())
                comparisons[label] = dict(relative_l2=error,finite=bool(torch.isfinite(actual).all()),
                    max_absolute_error=float(difference.max()),
                    p99_absolute_error=float(torch.quantile(difference.flatten(),.99)),
                    passed=error<=.02)
            passed = all(row['finite'] and row['passed'] for row in comparisons.values())
            cases.append(dict(name=name,query_heads=32,kv_heads=kv_heads,head_dim=dim,query_chunk=CHUNK,head_chunk=8,
                query_tokens=qlen,key_tokens=klen,tolerance_relative_l2=.02,against_fp64=comparisons,
                passed=passed,inference_only=True))
            if not passed:
                raise ValueError('31B inference attention FP64 qualification failed: '+str(cases[-1]))
    result['qat_generation_attention_gate'] = cases
    ALL_ATTENTION_FUNCTIONS['sdpa'] = routed

    def restore():
        if ALL_ATTENTION_FUNCTIONS['sdpa'] is not routed:
            raise ValueError('QAT attention route changed unexpectedly')
        ALL_ATTENTION_FUNCTIONS['sdpa'] = native
    return restore
