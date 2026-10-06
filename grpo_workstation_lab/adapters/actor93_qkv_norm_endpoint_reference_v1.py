"""Diagnostic actual93 Q/K/V normalizer endpoints; no policy mutation."""
import torch


def layout(inputs,weight,stem):
    suffix=stem.rsplit('.',1)[-1]
    if suffix not in ('q_norm','k_norm','v_norm') or inputs.ndim!=4 or inputs.shape[0]!=1 or inputs.dtype!=torch.bfloat16:
        raise RuntimeError('Exact one-sequence BF16 Q/K/V norm input required')
    dim=inputs.shape[-1]
    if dim not in (256,512):raise RuntimeError('Actual actor head256/512 required')
    qheads,kheads=32,16 if dim==256 else 4
    heads=qheads if suffix=='q_norm' else kheads
    if inputs.shape[-2]!=heads:raise RuntimeError('Actual Q/K/V head layout differs')
    if suffix=='v_norm':
        if weight is not None:raise RuntimeError('Actual V normalizer has no learned scale')
    elif weight is None or weight.dtype!=torch.bfloat16 or tuple(weight.shape)!=(dim,):
        raise RuntimeError('Exact BF16 weighted Q/K norm scale required')
    start=0 if suffix=='q_norm' else qheads*dim if suffix=='k_norm' else (qheads+kheads)*dim
    return suffix,dim,qheads,kheads,heads,start,(qheads+2*kheads)*dim


def packed_chunk(inputs,weight,stem):
    suffix,dim,qheads,kheads,heads,start,width=layout(inputs,weight,stem)
    rows=inputs.shape[1]
    if not 0<rows<=1024:raise RuntimeError('Packed diagnostic buffer is bounded to1024 tokens')
    packed=inputs.new_zeros((rows,width))
    packed[:,start:start+heads*dim].copy_(inputs.detach().reshape(rows,heads*dim))
    return packed


def native_reference(inputs,weight_or_None,stem):
    suffix,dim,qheads,kheads,heads,start,width=layout(inputs,weight_or_None,stem)
    if not inputs.is_cuda:raise RuntimeError('Literal Triton endpoint execution is GPU-only and root-owned')
    import actor93_qkv_norm_endpoint_kernels_v1 as literal
    red=getattr(literal,f'actor93_sum_v_{dim}');point=getattr(literal,f'actor93_weighted_qk_{dim}')
    pieces=[]
    with torch.no_grad():
        for chunk in inputs.split(1024,dim=1):
            rows=chunk.shape[1];packed=packed_chunk(chunk,weight_or_None,stem)
            sums_q=torch.empty(rows,qheads,1,device=inputs.device,dtype=torch.float32)
            sums_k=torch.empty(rows,kheads,1,device=inputs.device,dtype=torch.float32)
            vout=torch.empty(rows,kheads,dim,device=inputs.device,dtype=torch.bfloat16)
            grid=(lambda meta:(sum((rows*h+meta['XBLOCK']-1)//meta['XBLOCK'] for h in (qheads,kheads,kheads)),))
            red[grid](packed,sums_q,sums_k,vout,rows*qheads,rows*kheads,rows*kheads,
                XBLOCK=2,R0_BLOCK=dim,num_warps=4 if dim==256 else 8,num_stages=1,enable_fp_fusion=False)
            if suffix=='v_norm':pieces.append(vout[None]);continue
            qout=torch.empty(rows,qheads,dim,device=inputs.device,dtype=torch.bfloat16)
            kout=torch.empty(rows,kheads,dim,device=inputs.device,dtype=torch.bfloat16)
            dummy_weight=inputs.new_ones(dim);dummy_positions=torch.zeros(rows,device=inputs.device,dtype=torch.long)
            kw=weight_or_None if suffix=='k_norm' else dummy_weight
            qw=weight_or_None if suffix=='q_norm' else dummy_weight
            xk=rows*kheads*(dim//2);xq=rows*qheads*(dim//2)
            point_grid=lambda meta:((xk+meta['XBLOCK']-1)//meta['XBLOCK']+(xq+meta['XBLOCK']-1)//meta['XBLOCK'],)
            point[point_grid](packed,sums_k,kw,dummy_positions,dummy_weight,sums_q,qw,
                kout,kout[...,dim//2:],qout,qout[...,dim//2:],xk,xq,
                XBLOCK=256,num_warps=4,num_stages=1,enable_fp_fusion=False)
            pieces.append((qout if suffix=='q_norm' else kout)[None])
    return pieces[0] if len(pieces)==1 else torch.cat(pieces,dim=1)
