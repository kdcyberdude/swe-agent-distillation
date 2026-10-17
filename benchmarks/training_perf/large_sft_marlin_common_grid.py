"""Operation prototype: original Marlin math with the sender's128-CTA grid.

Only complete1024-row gate/up and down projections are supported. A helper
scope must be explicitly selected; this does not replace the helper's own work.
"""
from contextlib import contextmanager
import inspect

try:
    from . import large_sft_marlin_mn_swizzle as parent
except ImportError:
    import large_sft_marlin_mn_swizzle as parent

CUDA_SEAMS = (
    ('    TORCH_CHECK(a.size(0)==1024 && a.size(1)==5376 && a.is_contiguous());',
     '    TORCH_CHECK(output.dim()==2);\n'
     '    const int k=a.size(1),n=output.size(1);\n'
     '    TORCH_CHECK(a.size(0)==1024 && a.is_contiguous());\n'
     '    TORCH_CHECK((k==5376 && n==43008) || (k==21504 && n==5376));'),
    ('    TORCH_CHECK(q.dim()==2 && q.size(0)==336 && q.size(1)==86016);',
     '    TORCH_CHECK(q.dim()==2 && q.size(0)==k/16 && q.size(1)==n*2);'),
    ('    TORCH_CHECK(scales.dim()==2 && scales.size(0)==168 && scales.size(1)==43008);',
     '    TORCH_CHECK(scales.dim()==2 && scales.size(0)==k/32 && scales.size(1)==n);'),
    ('    TORCH_CHECK(output.dim()==2 && output.size(0)==1024 && output.size(1)==43008);',
     '    TORCH_CHECK(output.dim()==2 && output.size(0)==1024 && output.size(1)==n);'),
    ('    TORCH_CHECK(major==8 && minor==9 && sms==128 && shared==101376);',
     '    TORCH_CHECK(((major==8 && minor==9 && sms==128) || (major==12 && minor==0 && sms==170)) && shared==101376);'),
    ('        1024,43008,5376,5376,workspace.data_ptr<int>(),false,false,true,101376);',
     '        1024,n,k,k,workspace.data_ptr<int>(),false,false,true,101376);'))


def cuda_source():
    changed = parent.CUDA
    for before,after in CUDA_SEAMS:
        assert changed.count(before) == 1
        changed = changed.replace(before,after)
    inverse = changed
    for before,after in reversed(CUDA_SEAMS):inverse = inverse.replace(after,before)
    assert inverse == parent.CUDA
    return changed


def builder():
    original = inspect.getsource(parent.bind.__wrapped__)
    seams = (("name='sft_marlin_mn_swizzle_v1'","name='sft_marlin_common_grid_v1'"),
        ("TORCH_CUDA_ARCH_LIST='8.9'","TORCH_CUDA_ARCH_LIST='8.9;12.0'"))
    changed = original
    for before,after in seams:
        assert changed.count(before) == 1
        changed = changed.replace(before,after)
    inverse = changed
    for before,after in reversed(seams):inverse = inverse.replace(after,before)
    assert inverse == original
    namespace = {**vars(parent),'CUDA':cuda_source(),'transform':lambda source:source}
    exec(compile(changed,__file__+':unchanged_kernel_fixed_grid','exec'),namespace)
    return namespace['bind']


bind = builder()


@contextmanager
def scope(torch,marlin,backend):
    original = marlin.ops.marlin_gemm
    stats = dict(gate_up_calls=0,down_calls=0,fallback_calls=0,restored=False)
    def operation(*args,**kwargs):
        shape = kwargs['size_m'],kwargs['size_n'],kwargs['size_k']
        if shape not in ((1024,43008,5376),(1024,5376,21504)):
            stats['fallback_calls'] += 1
            return original(*args,**kwargs)
        assert args[3] is args[5] is args[6] is None
        assert args[7] is None or args[7].numel() == 0
        assert args[9].id == 1125899907892224
        assert kwargs['use_fp32_reduce'] is True and not kwargs['use_atomic_add'] and not kwargs['is_zp_float']
        inputs,output,q,scales,workspace = args[0],args[1],args[2],args[4],args[8]
        if output is None:output = torch.empty((1024,shape[1]),device=inputs.device,dtype=inputs.dtype)
        result = backend.reference(inputs,q,scales,workspace,output)
        stats['gate_up_calls' if shape[1] == 43008 else 'down_calls'] += 1
        return result
    marlin.ops.marlin_gemm = operation
    try:yield stats
    finally:
        assert marlin.ops.marlin_gemm is operation
        marlin.ops.marlin_gemm = original
        stats['restored'] = True
