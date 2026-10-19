"""Experimental cached-statistics delta and joint probability/dS packing.

The native reduction iterator/tree is unchanged. Reconstruct probability in
registers from original scores and saved native max/sum instead of materializing
the full FP32 probability matrix. This operator has no model admission.
"""
from functools import lru_cache
import os
from pathlib import Path

try:
    from . import large_sft_native_delta as parent
except ImportError:
    import large_sft_native_delta as parent

SEAMS = (
    ('#include <c10/cuda/CUDAException.h>\n',
     '#include <c10/cuda/CUDAException.h>\n#include <ATen/cuda/CUDAContext.h>\n'
     '#include <ATen/native/cuda/MemoryAccess.cuh>\n#include <cuda_bf16.h>\n#include <math_constants.h>\n#include <cmath>\n'),
    ('    const float* right;\n',
     '    const float* right;\n    const float* statistics;\n    int query_start,query_length;\n'),
    ('float reduce(float acc,float p,int64_t idx) const {\n'
     '        const int row=config.output_idx<1>();\n',
     'float reduce(float acc,float score,int64_t idx) const {\n'
     '        const int row=config.output_idx<1>();\n'
     '        const float value=idx<=query_start+row%query_length ? score : -CUDART_INF_F;\n'
     '        const float p=std::exp(value-statistics[2*row])/statistics[2*row+1];\n'),
    ('at::Tensor delta(at::Tensor p,at::Tensor dp) {',
     'at::Tensor delta(at::Tensor p,at::Tensor dp,at::Tensor statistics,int query_start,int query_length) {'),
    ('    auto output=at::empty({0},p.options());\n',
     '    const int64_t rows=p.numel()/p.size(-1);\n'
     '    TORCH_CHECK(p.size(-1)>=12288 && p.size(-1)%4==0 && query_start>0\n'
     '        && query_length>0 && query_length<=256 && query_start+query_length==p.size(-1)\n'
     '        && rows%query_length==0);\n'
     '    TORCH_CHECK(statistics.is_cuda() && statistics.device()==p.device()\n'
     '        && statistics.scalar_type()==at::kFloat && statistics.is_contiguous()\n'
     '        && statistics.dim()==2 && statistics.size(0)==rows && statistics.size(1)==2);\n'
     '    auto output=at::empty({0},p.options());\n'),
    ('    ProductSum ops{dp.data_ptr<float>(),p.size(-1),config};',
     '    ProductSum ops{dp.data_ptr<float>(),statistics.data_ptr<float>(),query_start,query_length,p.size(-1),config};'))

PACK_SOURCE = r'''
__global__ void pack_kernel(const float* scores,const float* dp,const float* statistics,
        const float* delta,__nv_bfloat16* ph,__nv_bfloat16* pl,
        __nv_bfloat16* dh,__nv_bfloat16* dl,float* probability,float* derivative,
        int64_t elements,int classes,int query_start,int query_length) {
    using Input=at::native::memory::aligned_vector<float,4>;
    using Output=at::native::memory::aligned_vector<__nv_bfloat16,4>;
    const int64_t vector=int64_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if (vector*4>=elements) return;
    const int row=(vector*4)/classes;
    const int column=(vector*4)%classes;
    const int limit=query_start+row%query_length;
    const float maximum=statistics[2*row],sum=statistics[2*row+1];
    const float reduced=delta[row];
    const Input values=reinterpret_cast<const Input*>(scores)[vector];
    const Input incoming=reinterpret_cast<const Input*>(dp)[vector];
    Input probabilities,derivatives;
    Output phi,plo,dhi,dlo;
    #pragma unroll
    for (int j=0;j<4;++j) {
        const float value=column+j<=limit ? values.val[j] : -CUDART_INF_F;
        const float p=std::exp(value-maximum)/sum;
        const float ds=__fmul_rn(p,__fsub_rn(incoming.val[j],reduced));
        phi.val[j]=__float2bfloat16_rn(p);
        plo.val[j]=__float2bfloat16_rn(__fsub_rn(p,__bfloat162float(phi.val[j])));
        dhi.val[j]=__float2bfloat16_rn(ds);
        dlo.val[j]=__float2bfloat16_rn(__fsub_rn(ds,__bfloat162float(dhi.val[j])));
        probabilities.val[j]=p;derivatives.val[j]=ds;
    }
    reinterpret_cast<Output*>(ph)[vector]=phi;
    reinterpret_cast<Output*>(pl)[vector]=plo;
    reinterpret_cast<Output*>(dh)[vector]=dhi;
    reinterpret_cast<Output*>(dl)[vector]=dlo;
    if (probability) reinterpret_cast<Input*>(probability)[vector]=probabilities;
    if (derivative) reinterpret_cast<Input*>(derivative)[vector]=derivatives;
}
std::vector<at::Tensor> pack(at::Tensor scores,at::Tensor dp,at::Tensor statistics,
        at::Tensor delta,int query_start,int query_length,bool debug) {
    TORCH_CHECK(scores.is_cuda() && scores.device()==dp.device() && scores.device()==statistics.device()
        && scores.device()==delta.device() && scores.scalar_type()==at::kFloat
        && dp.scalar_type()==at::kFloat && statistics.scalar_type()==at::kFloat && delta.scalar_type()==at::kFloat);
    TORCH_CHECK(scores.is_contiguous() && dp.is_contiguous() && statistics.is_contiguous()
        && delta.is_contiguous() && scores.sizes()==dp.sizes() && scores.dim()>=2);
    const int64_t classes=scores.size(-1),elements=scores.numel(),rows=elements/classes;
    TORCH_CHECK(classes>=12288 && classes<=32768 && classes%4==0 && query_start>0
        && query_length>0 && query_length<=256 && query_start+query_length==classes && rows%query_length==0);
    TORCH_CHECK(statistics.dim()==2 && statistics.size(0)==rows && statistics.size(1)==2 && delta.numel()==rows);
    auto ph=at::empty_like(scores,scores.options().dtype(at::kBFloat16));
    auto pl=at::empty_like(ph),dh=at::empty_like(ph),dl=at::empty_like(ph);
    auto p=debug ? at::empty_like(scores) : at::empty({0},scores.options());
    auto ds=debug ? at::empty_like(scores) : at::empty({0},scores.options());
    pack_kernel<<<(elements/4+255)/256,256,0,at::cuda::getCurrentCUDAStream()>>>(
        scores.data_ptr<float>(),dp.data_ptr<float>(),statistics.data_ptr<float>(),delta.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16*>(ph.data_ptr<at::BFloat16>()),
        reinterpret_cast<__nv_bfloat16*>(pl.data_ptr<at::BFloat16>()),
        reinterpret_cast<__nv_bfloat16*>(dh.data_ptr<at::BFloat16>()),
        reinterpret_cast<__nv_bfloat16*>(dl.data_ptr<at::BFloat16>()),
        debug ? p.data_ptr<float>() : nullptr,debug ? ds.data_ptr<float>() : nullptr,
        elements,classes,query_start,query_length);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {ph,pl,dh,dl,p,ds};
}
'''


def source():
    original = parent.SOURCE
    changed = original
    for before,after in SEAMS:
        assert changed.count(before) == 1
        changed = changed.replace(before,after)
    inverse = changed
    for before,after in reversed(SEAMS):inverse = inverse.replace(after,before)
    assert inverse == original, 'Native iterator/config/reduction tree preserved'
    changed = changed.replace('sft_delta','sft_score_delta')
    before = '}\nPYBIND11_MODULE(TORCH_EXTENSION_NAME,m) {m.def("delta",&at::native::sft_score_delta::delta);}'
    after = PACK_SOURCE+'''}
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m) {
    m.def("delta",&at::native::sft_score_delta::delta);
    m.def("pack",&at::native::sft_score_delta::pack);
}'''
    assert changed.count(before) == 1
    return changed.replace(before,after)


@lru_cache(maxsize=1)
def bind(torch,build_directory):
    assert torch.version.git_version == parent.TORCH_COMMIT
    build = Path(build_directory)
    build.mkdir(parents=True,exist_ok=True)
    path = build/'score_delta_pack.cu'
    rendered = source()
    if path.exists():assert path.read_text() == rendered
    else:path.write_text(rendered)
    from torch.utils.cpp_extension import load
    old = {key:os.environ.get(key) for key in ('MAX_JOBS','TORCH_CUDA_ARCH_LIST')}
    try:
        os.environ.update(MAX_JOBS='2',TORCH_CUDA_ARCH_LIST='8.9;12.0')
        return load(name='sft_score_delta_pack',sources=[str(path.absolute())],
            build_directory=str(build.absolute()),extra_cuda_cflags=['-O3'],verbose=True)
    finally:
        for key,value in old.items():
            if value is None:os.environ.pop(key,None)
            else:os.environ[key] = value
