"""BF16-input/FP32-accumulator VJP tiles; no scaling or precision shortcuts.

Reuse the existing grouped Triton GEMM with a BF16 output pointer. Fixed
launch configurations fit SM89 shared memory; all need actual-gradient FP64
and speed screens before model use. CPU import launches no GPU work.
"""
try:
    from . import large_sft_triton_mm_attention as parent
except ImportError:
    import large_sft_triton_mm_attention as parent

CONFIGS = {(64,128,32):(4,3),(128,128,64):(8,2),(128,256,64):(16,1)}


def operand_scale(torch,value):
    # The existing actual-gradient probe passes this token to matmul.
    return None


def matmul(torch,left,right,unused,*,tile):
    assert tuple(tile) in CONFIGS
    assert left.dtype == right.dtype == torch.bfloat16 and right.ndim == 2
    shape = left.shape
    matrix = left.reshape(-1,shape[-1]).unsqueeze(0)
    weight = right.unsqueeze(0)
    rows,inner = matrix.shape[1:]
    assert right.shape[0] == inner
    columns = right.shape[1]
    result = torch.empty((1,rows,columns),device=left.device,dtype=left.dtype)
    bm,bn,bk = tile
    warps,stages = CONFIGS[tuple(tile)]
    parent.kernel()[(((rows+bm-1)//bm)*((columns+bn-1)//bn),1)](
        matrix,weight,result,rows,columns,inner,*matrix.stride(),*weight.stride(),
        BM=bm,NN=bn,KK=bk,GROUP=8,num_warps=warps,num_stages=stages,
        enable_fp_fusion=False,enable_reflect_ftz=False)
    return result.reshape(*shape[:-1],columns)
