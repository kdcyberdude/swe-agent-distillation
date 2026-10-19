"""Keep full FP32 dP products, using cuBLAS before the sparse score replay."""
import ctypes as C
import hashlib
import inspect
from types import ModuleType

import small_sft_gradient_layout as parent
import small_sft_sparse_score as sparse
from small_sft_score_attention import SOURCE, _cublas


def replace(source, edits):
    changed = source
    for before, after in edits:
        if changed.count(before) != 1:
            raise ValueError('Exact current full-dP source required: '+before[:80])
        changed = changed.replace(before, after, 1)
    inverse = changed
    for before, after in reversed(edits):
        inverse = inverse.replace(after, before, 1)
    if inverse != source:
        raise ValueError('Full-dP source inverse failed')
    return changed


def full_dp(torch, output, incoming, value):
    # Row-major O = G @ V.T; cuBLAS sees O.T = V @ G.T.
    assert incoming.shape[0] == value.shape[0] == output.shape[0]
    assert incoming.shape[2] == value.shape[2] == 512
    assert output.shape[1:] == (incoming.shape[1], value.shape[1])
    assert incoming.dtype == value.dtype == torch.bfloat16 and output.dtype == torch.float32
    assert incoming.stride(2) == value.stride(2) == output.stride(2) == 1
    assert output.is_contiguous()
    alpha, beta = C.c_float(1.), C.c_float(0.)
    status = _cublas(torch).cublasGemmStridedBatchedEx(
        torch.cuda.current_blas_handle(), 1, 0,
        value.shape[1], incoming.shape[1], 512,
        C.byref(alpha), value.data_ptr(), 14, value.stride(1), value.stride(0),
        incoming.data_ptr(), 14, incoming.stride(1), incoming.stride(0), C.byref(beta),
        output.data_ptr(), 0, output.stride(1), output.stride(0),
        output.shape[0], 68, 99)
    if status:
        raise RuntimeError(f'Full BF16/F32 dP GEMM failed: {status}')


def rewrite_kernel(source):
    assert source == sparse.rewrite(SOURCE)
    return replace(source, [
        ('LSE,DELTA,P,DS,N:tl.constexpr', 'LSE,DELTA,P,DS,DP,N:tl.constexpr'),
        ('    dp=tl.full((BM,BN),0.,tl.float32)',
         '    offset=head*M*KLEN+rows[:,None]*KLEN+cols[None,:]\n'
         '    dp=tl.load(DP+offset,(rows[:,None]<M)&(cols[None,:]<KLEN),other=0.)'),
        ('        v=tl.load(V+cols[None,:]*VS+head*VH+d[:,None],cols[None,:]<KLEN,other=0)',
         '        # Full dP was computed into FP32 storage before this kernel.'),
        ('        dp=tl.dot(g,v,dp)', '        # Incoming-bit activity scan remains independent of dP values.'),
    ])


def rewrite_vjp(source):
    return replace(source, [
        ('        for head in range(0,8,group_heads):',
         '        dp_workspace=torch.empty((group_heads,2048,length),device=query.device,dtype=torch.float32)\n'
         '        for head in range(0,8,group_heads):'),
        ('                kernel()[((rows+',
         '                dp=dp_workspace.view(-1)[:count].view(group_heads,rows,end)\n'
         '                _full_dp(torch,dp,g[:,start:end],v[:,:end])\n'
         '                kernel()[((rows+'),
        ('qg,kg,vg,gg,local_lse,delta,p,ds,length,rows,end,start,',
         'qg,kg,vg,gg,local_lse,delta,p,ds,dp,length,rows,end,start,'),
    ])


def build(torch, *, column_output=False, arena=None, register=False):
    if column_output is not False or register:
        raise ValueError('Only an isolated original-layout full-dP screen is admitted')
    original = inspect.getsource(parent.build)
    changed = replace(original, [
        ('                linecache.cache[filename] =',
         "                if filename.endswith(':score'):\n"
         '                    text = rewrite_vjp(text)\n'
         '                linecache.cache[filename] ='),
        ('                    result.SOURCE = sparse.rewrite(result.SOURCE)',
         '                    result.SOURCE = rewrite_kernel(sparse.rewrite(result.SOURCE))\n'
         '                    result._full_dp = full_dp'),
    ])
    owned = ModuleType('full_dp_owned_factory')
    owned.__dict__.update(vars(parent), rewrite_vjp=rewrite_vjp,
                          rewrite_kernel=rewrite_kernel, full_dp=full_dp)
    exec(compile(changed, __file__+':factory', 'exec'), owned.__dict__)
    result = owned.build(torch,column_output=False,arena=arena,register=False)
    result.proof.update(full_dp_cublas=True, full_dp_FP32=True,
        DP_workspace_rows=2048, original_head_query_schedule=True,
        kernel_source_sha256=hashlib.sha256(rewrite_kernel(sparse.rewrite(SOURCE)).encode()).hexdigest())
    return result
