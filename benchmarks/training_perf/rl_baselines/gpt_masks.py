"""Preserve native dense inference masks on CPU; transfer only attention tiles."""


def cpu_call(torch,native,kwargs):
    values=dict(kwargs)
    if values.get('use_vmap',False):
        raise ValueError('Only native causal/sliding inference masks are supported')
    values['device']=torch.device('cpu')
    if values.get('attention_mask') is not None:
        values['attention_mask']=values['attention_mask'].cpu()
    for name in ('q_offset','kv_offset'):
        if isinstance(values.get(name),torch.Tensor):
            values[name]=int(values[name])
    return native(**values)


def qualify(torch,device):
    from transformers import masking_utils as masks
    native=masks.ALL_MASK_ATTENTION_FUNCTIONS['eager']
    cases=[]
    with torch.no_grad():
        for name,q,k,qo,ko,window in [('causal',128,128,0,0,None),
                ('sliding',128,128,0,0,32),('cached_prefix',32,128,224,128,128)]:
            padding=torch.ones(2,k+ko,dtype=torch.bool,device=device)
            padding[0,:5]=False; padding[1,-3:]=False
            function=(masks.causal_mask_function if window is None else
                      masks.sliding_window_causal_mask_function(window))
            kwargs=dict(batch_size=2,q_length=q,kv_length=k,q_offset=qo,kv_offset=ko,
                mask_function=function,attention_mask=padding,dtype=torch.bfloat16,
                device=device,use_vmap=False,allow_is_causal_skip=False)
            expected=native(**kwargs);candidate=cpu_call(torch,native,kwargs)
            exact=torch.equal(expected.cpu(),candidate)
            cases.append(dict(name=name,represented_native_mask_exact=exact,
                padding_tested=True,query_offset=qo,key_offset=ko,passed=exact))
            if not exact:raise ValueError('Native CPU inference mask placement changed values')
    return cases


def install(torch,audit):
    from transformers import masking_utils as masks
    original=masks.ALL_MASK_ATTENTION_FUNCTIONS['eager']
    audit['gpt_CPU_mask_gate']=qualify(torch,0)
    audit['gpt_CPU_mask_calls']=0
    def routed(*args,**kwargs):
        if torch.is_grad_enabled():
            return original(*args,**kwargs)
        if args:raise ValueError('Expected native keyword-only mask interface call')
        result=cpu_call(torch,original,kwargs)
        audit['gpt_CPU_mask_calls']+=1
        return result
    masks.ALL_MASK_ATTENTION_FUNCTIONS['eager']=routed
    def restore():
        if masks.ALL_MASK_ATTENTION_FUNCTIONS['eager'] is not routed:
            raise ValueError('Native inference mask binding changed')
        masks.ALL_MASK_ATTENTION_FUNCTIONS['eager']=original
    return restore
