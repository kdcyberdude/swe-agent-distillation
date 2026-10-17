"""Exact native Marlin tile API; no imports, allocations or launches on import."""


def native_tile(activation,packed,scales,*,ops,helpers,scalar_types):
    if (tuple(activation.shape),tuple(packed.shape),tuple(scales.shape))!=((1,128),(64,16),(64,4)):
        raise ValueError('Native original-QAT tile shape changed')
    if (str(activation.dtype),str(packed.dtype),str(scales.dtype))!=('torch.bfloat16','torch.int32','torch.bfloat16'):
        raise ValueError('Native original-QAT tile precision changed')
    # Native post-load checkpoint[N,K/8] -> GPTQ[K/8,N] -> Marlin repack.
    repacked=ops.gptq_marlin_repack(packed.t().contiguous(),size_k=128,size_n=64,num_bits=4,is_a_8bit=False)
    permuted=helpers.marlin_permute_scales(scales.t().contiguous(),size_k=128,size_n=64,group_size=32,is_a_8bit=False)
    workspace=helpers.marlin_make_workspace_new(activation.device)
    empty=helpers.marlin_make_empty(activation.device)
    return helpers.apply_gptq_marlin_linear(input=activation,weight=repacked,weight_scale=permuted,
        weight_zp=empty,workspace=workspace,wtype=scalar_types.uint4b8,
        output_size_per_partition=64,input_size_per_partition=128,input_global_scale=None,
        bias=None,use_fp32_reduce=True,input_dtype=None)
