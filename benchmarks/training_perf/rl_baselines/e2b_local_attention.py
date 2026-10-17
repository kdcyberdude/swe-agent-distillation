"""Bound local attention to its actual512-token window, retaining native SDPA."""
from contextlib import nullcontext

CHUNK=512
WINDOW=512


def attention(torch,query,key,value,mask,scale,chunk=CHUNK,window=WINDOW):
    offset=key.shape[-2]-query.shape[-2]
    if offset<0:
        raise ValueError('Local attention requires the current query positions in KV')
    pieces=[]
    for start in range(0,query.shape[-2],chunk):
        stop=min(start+chunk,query.shape[-2])
        first=max(0,offset+start-window+1);last=offset+stop
        qpos=torch.arange(offset+start,offset+stop,device=query.device)[:,None]
        kpos=torch.arange(first,last,device=query.device)[None,:]
        allowed=(kpos<=qpos)&(kpos>qpos-window)
        if mask is not None:
            rows=slice(start,stop) if mask.shape[-2]!=1 else slice(None)
            supplied=mask[...,rows,first:last]
            allowed=(allowed&supplied if supplied.dtype==torch.bool else
                supplied.masked_fill(~allowed,float('-inf')))
        groups=query.shape[1]//key.shape[1]
        k=key[...,first:last,:].repeat_interleave(groups,dim=1)
        v=value[...,first:last,:].repeat_interleave(groups,dim=1)
        if query.is_cuda:
            from torch.nn.attention import SDPBackend,sdpa_kernel
            backend=sdpa_kernel(backends=[SDPBackend.EFFICIENT_ATTENTION])
        else:
            backend=nullcontext()
        with backend:
            pieces.append(torch.nn.functional.scaled_dot_product_attention(
                query[...,start:stop,:],k,v,attn_mask=allowed,dropout_p=0.,scale=scale))
    return torch.cat(pieces,dim=-2)


def qualify(torch,output):
    from torch.nn.attention import SDPBackend,sdpa_kernel
    generator=torch.Generator(device=0).manual_seed(997)
    records=[];retained=[]
    for name,n,m,pad,batch in [('short',128,128,0,1),('window_and_chunk_boundary',577,577,9,1),
                          ('cached_prefix',17,529,0,1),('batch_two',577,577,9,2)]:
        tensors=[(torch.randn(batch,h,s,256,device=0,dtype=torch.bfloat16,generator=generator)*.1).requires_grad_()
                 for h,s in [(8,n),(1,m),(1,m)]]
        q,k,v=tensors;offset=m-n
        qp=torch.arange(offset,offset+n,device=0)[:,None];kp=torch.arange(m,device=0)[None,:]
        mask=((kp<=qp)&(kp>qp-WINDOW))[None,None]
        if pad:mask[...,m-pad:]=False
        incoming=torch.randn(q.shape,device=0,dtype=q.dtype,generator=generator)*.01
        with torch.enable_grad(),sdpa_kernel(backends=[SDPBackend.EFFICIENT_ATTENTION]):
            native=torch.nn.functional.scaled_dot_product_attention(q,k.repeat_interleave(8,1),
                v.repeat_interleave(8,1),attn_mask=mask,dropout_p=0.,scale=1.)
            ng=torch.autograd.grad(native,tensors,incoming)
            candidate=attention(torch,q,k,v,mask,1.)
            cg=torch.autograd.grad(candidate,tensors,incoming)
        ref_inputs=[t.detach().cpu().double().requires_grad_() for t in tensors]
        rq,rk,rv=ref_inputs
        scores=(rq@rk.repeat_interleave(8,1).transpose(-1,-2)).masked_fill(~mask.cpu(),float('-inf'))
        reference=torch.softmax(scores,dim=-1).nan_to_num()@rv.repeat_interleave(8,1)
        rg=torch.autograd.grad(reference,ref_inputs,incoming.cpu().double())
        comparisons=[]
        for label,a,b,r in [('forward',native,candidate,reference),*zip(['query_vjp','key_vjp','value_vjp'],ng,cg,rg)]:
            a,b,r=[x.detach().cpu().double().flatten() for x in (a,b,r)]
            denom=max(float(r.norm()),1e-30);error=(b-r).abs()
            ne=float((a-r).norm())/denom;ce=float(error.norm())/denom
            delta=float((a-b).norm())/max(float(a.norm()),1e-30)
            finite=bool(torch.isfinite(a).all() and torch.isfinite(b).all())
            comparisons.append(dict(name=label,native_vs_fp64=ne,candidate_vs_fp64=ce,
                candidate_vs_native=delta,max_absolute_error=float(error.max()),
                p99_absolute_error=float(torch.quantile(error,.99)),finite=finite,
                passed=finite and ne<=.02 and ce<=.02 and delta<=.02))
        records.append(dict(name=name,batch=batch,query_tokens=n,key_tokens=m,comparisons=comparisons,
            passed=all(c['passed'] for c in comparisons)))
        retained.append(dict(name=name,inputs=[t.detach().cpu() for t in tensors],mask=mask.cpu(),
            incoming=incoming.cpu(),native=native.detach().cpu(),candidate=candidate.detach().cpu(),
            reference=reference.detach(),native_grad=[t.cpu() for t in ng],
            candidate_grad=[t.cpu() for t in cg],reference_grad=[t.detach() for t in rg]))
    torch.save(retained,output/'e2b-local-attention-gate.pt')
    record=dict(passed=all(c['passed'] for c in records),chunk=CHUNK,window=WINDOW,
        tolerances_declared_before_evaluation=dict(native_and_candidate_vs_fp64=.02,candidate_vs_native=.02),cases=records)
    if not record['passed']:raise ValueError('Local attention forward/VJP gate failed: '+str(record))
    record['near32k_forward_screen']=screen(torch,generator,output)
    return record


def screen(torch,generator,output):
    """Same long inputs/mask: time native versus tiled work before training."""
    from torch.nn.attention import SDPBackend,sdpa_kernel
    n=31488
    with torch.no_grad():
        q,k,v=[torch.randn(1,h,n,256,device=0,dtype=torch.bfloat16,generator=generator)*.1 for h in (8,1,1)]
        positions=torch.arange(n,device=0)
        mask=((positions[None,:]<=positions[:,None])&
              (positions[None,:]>positions[:,None]-WINDOW))[None,None]
        def timed(call):
            torch.cuda.synchronize();start=torch.cuda.Event(enable_timing=True);stop=torch.cuda.Event(enable_timing=True)
            start.record();result=call();stop.record();torch.cuda.synchronize()
            return result,float(start.elapsed_time(stop))
        with sdpa_kernel(backends=[SDPBackend.EFFICIENT_ATTENTION]):
            native,nt=timed(lambda:torch.nn.functional.scaled_dot_product_attention(q,k.repeat_interleave(8,1),
                v.repeat_interleave(8,1),attn_mask=mask,dropout_p=0.,scale=1.))
            candidate,ct=timed(lambda:attention(torch,q,k,v,mask,1.))
        selected=[0,511,512,513,n//2,n-2,n-1]
        rq=q[:,:,selected].cpu().double();rk=k.cpu().double();rv=v.cpu().double()
        allowed=mask[:,:,selected].cpu()
        reference=torch.softmax((rq@rk.repeat_interleave(8,1).transpose(-1,-2)).masked_fill(~allowed,float('-inf')),dim=-1)@rv.repeat_interleave(8,1)
        a=native[:,:,selected].cpu().double();b=candidate[:,:,selected].cpu().double()
        ne=float((a-reference).norm()/reference.norm());ce=float((b-reference).norm()/reference.norm())
        a=native.cpu().double();b=candidate.cpu().double();delta=float((a-b).norm()/a.norm())
        finite=bool(torch.isfinite(a).all() and torch.isfinite(b).all())
        record=dict(tokens=n,query_heads=8,kv_heads=1,head_dim=256,window=WINDOW,
            native_cuda_ms=nt,candidate_cuda_ms=ct,single_call_timing=True,
            native_vs_fp64_selected_rows=ne,candidate_vs_fp64_selected_rows=ce,
            candidate_vs_native_all_rows=delta,finite=finite,passed=finite and ne<=.02 and ce<=.02 and delta<=.02)
        torch.save(dict(query=q.cpu(),key=k.cpu(),value=v.cpu(),selected_rows=selected,
            native=native.cpu(),candidate=candidate.cpu(),reference_selected=reference,record=record),
            output/'e2b-local-attention-near32k.pt')
        if not record['passed']:raise ValueError('Near32K local attention gate failed: '+str(record))
    return record


def install(torch,audit,output):
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    audit['e2b_local_attention_gate']=qualify(torch,output)
    original=ALL_ATTENTION_FUNCTIONS['sdpa'];statistics=dict(calls=0,query_tokens=0)
    def routed(module,query,key,value,attention_mask,dropout=0.,scaling=None,is_causal=None,**kwargs):
        if not (type(module).__name__.startswith('Gemma4TextAttention') and module.is_sliding
                and query.shape[1]==8 and key.shape[1]==value.shape[1]==1
                and query.shape[-1]==256 and module.sliding_window==WINDOW):
            return original(module,query,key,value,attention_mask,dropout=dropout,
                scaling=scaling,is_causal=is_causal,**kwargs)
        if dropout!=0. or scaling!=1.:
            raise ValueError('Qualified local E2B attention requires native scale1/dropout0')
        statistics['calls']+=1;statistics['query_tokens']+=query.shape[-2]
        return attention(torch,query,key,value,attention_mask,scaling).transpose(1,2).contiguous(),None
    ALL_ATTENTION_FUNCTIONS['sdpa']=routed
    audit['e2b_local_attention']=statistics
    def restore():
        ALL_ATTENTION_FUNCTIONS['sdpa']=original
    return restore
