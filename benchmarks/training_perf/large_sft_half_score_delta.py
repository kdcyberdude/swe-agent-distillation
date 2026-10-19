"""Operation-only scaled FP16 P/dS; native FP32 probabilities and delta.

Single FP16-input/FP32-accumulation products can replace two BF16 products.
No model admission. Numerical references must use the original represented
FP32 P/dS and BF16 right operands, including all conversion/scaling error.
"""
from functools import lru_cache
import hashlib
import os
from pathlib import Path

try:
    from . import large_sft_persistent_score_delta as parent
except ImportError:
    import large_sft_persistent_score_delta as parent


def source():
    original = parent.SOURCE
    before = '''                phi.val[j]=__float2bfloat16_rn(p);
                plo.val[j]=__float2bfloat16_rn(__fsub_rn(p,__bfloat162float(phi.val[j])));
                dhi.val[j]=__float2bfloat16_rn(d);
                dlo.val[j]=__float2bfloat16_rn(__fsub_rn(d,__bfloat162float(dhi.val[j])));
'''
    after = '''                phi.val[j]=__float2half_rn(std::ldexp(p,14));
                dhi.val[j]=__float2half_rn(std::ldexp(d,*derivative_shift));
'''
    seams = [
        ('sft_persistent_pds','sft_half_pds',3),
        ('#include <cuda_bf16.h>','#include <cuda_fp16.h>',1),
        ('__nv_bfloat16','__half',9),
        ('at::BFloat16','at::Half',4),
        ('        float* delta,__half* ph,__half* pl,',
         '        const int* derivative_shift,float* delta,__half* ph,__half* pl,',1),
        ('            Output phi,plo,dhi,dlo;','            Output phi,dhi;',1),
        (before,after,1),
        ('            *reinterpret_cast<Output*>(pl+base+column)=plo;\n','',1),
        ('            *reinterpret_cast<Output*>(dl+base+column)=dlo;\n','',1),
        ('        int query_start,int query_length,bool debug) {',
         '        at::Tensor derivative_shift,int query_start,int query_length,bool debug) {',1),
        ('    auto delta=at::empty({0},scores.options());\n',
         '    TORCH_CHECK(derivative_shift.is_cuda() && derivative_shift.device()==scores.device()\n'
         '        && derivative_shift.scalar_type()==at::kInt && derivative_shift.is_contiguous()\n'
         '        && derivative_shift.numel()==1);\n'
         '    auto delta=at::empty({0},scores.options());\n',1),
        ('scores.options().dtype(at::kBFloat16)','scores.options().dtype(at::kHalf)',1),
        ('    auto pl=at::empty_like(ph),dh=at::empty_like(ph),dl=at::empty_like(ph);',
         '    auto pl=ph,dh=at::empty_like(ph),dl=dh;',1),
        ('statistics.data_ptr<float>(),delta.data_ptr<float>(),',
         'statistics.data_ptr<float>(),derivative_shift.data_ptr<int>(),delta.data_ptr<float>(),',1),
    ]
    changed = original
    for before,after,count in seams:
        assert changed.count(before) == count, (before,changed.count(before))
        changed = changed.replace(before,after)
    # Restore the two intentional store deletions at their unique next stores.
    inverse = changed
    for before,after,_ in reversed(seams):
        if after:inverse = inverse.replace(after,before)
        else:
            anchor = ('            *reinterpret_cast<Output*>(dh+base+column)=dhi;\n' if 'pl+' in before
                else '            if (probability) *reinterpret_cast<Input*>(probability+base+column)=ps;\n')
            assert inverse.count(anchor) == 1
            inverse = inverse.replace(anchor,before+anchor)
    assert inverse == original, 'Only output representation changes; native FP32 P/delta/dS and reduction tree preserved'
    return changed


@lru_cache(maxsize=1)
def bind(torch,build_directory):
    assert torch.version.git_version == parent.parent.parent.TORCH_COMMIT
    header = Path(torch.__file__).parent/'include/ATen/native/cuda/Reduce.cuh'
    assert hashlib.sha256(header.read_bytes()).hexdigest() == parent.REDUCE_SHA
    build = Path(build_directory)
    build.mkdir(parents=True,exist_ok=True)
    path = build/'half_score_delta.cu'
    rendered = source()
    if path.exists():assert path.read_text() == rendered
    else:path.write_text(rendered)
    from torch.utils.cpp_extension import load
    old = {key:os.environ.get(key) for key in ('MAX_JOBS','TORCH_CUDA_ARCH_LIST')}
    try:
        os.environ.update(MAX_JOBS='2',TORCH_CUDA_ARCH_LIST='8.9;12.0')
        return load(name='sft_half_score_delta',sources=[str(path.absolute())],
            build_directory=str(build.absolute()),extra_cuda_cflags=['-O3','--ptxas-options=-v'],verbose=True)
    finally:
        for key,value in old.items():
            if value is None:os.environ.pop(key,None)
            else:os.environ[key] = value


def shift(torch,value):
    minimum,maximum = torch.aminmax(value)
    maximum = torch.maximum(minimum.abs(),maximum.abs())
    _,exponent = torch.frexp(maximum)
    return (15-exponent).to(torch.int32).reshape(1)


def derivative_shift(torch,dp):
    # |P*(dP-delta)| <= about2*max|dP|. Factor4 covers native FP32 rounding.
    return shift(torch,dp)-2


def operand(torch,value):
    exponent = shift(torch,value)
    return torch.ldexp(value.float(),exponent).to(torch.float16),exponent


def product(torch,left,right,left_shift):
    converted,exponent = operand(torch,right)
    result = (torch.bmm(left.float(),converted.float()) if left.device.type == 'cpu'
        else torch.bmm(left,converted,out_dtype=torch.float32))
    return torch.ldexp(result,-left_shift-exponent)
