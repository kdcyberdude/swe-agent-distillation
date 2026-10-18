"""One resource-qualified M64/N16 full-query BF16/F32 primal launch."""
try:
    from .small_sft_query_resident_forward import native,source,kernel
except ImportError:
    from small_sft_query_resident_forward import native,source,kernel

CONFIGS = {'resident_query_fit':(64,16,8,512,False)}


def forward(torch,q,k,v,*,case):
    if case != 'resident_query_fit':
        raise ValueError('Explicit resource-qualified resident-query case required')
    length = q.shape[1]
    output = torch.empty((1,length,8,512),device=q.device,dtype=torch.bfloat16)
    lse = torch.empty((1,8,length),device=q.device,dtype=torch.float32)
    launch = kernel()[((length+63)//64,8)](q,k,v,output,lse,length,
        *q.stride()[1:3],*k.stride()[1:3],*v.stride()[1:3],64,16,64,
        num_warps=8,num_stages=1,enable_fp_fusion=False)
    return output,lse,launch
