"""Experimental P*dP row sum using the unchanged installed PyTorch reduction.

The native iterator/tree still runs over P. Its reduce functor reads dP at the
same output-row/reduction index and explicitly rounds multiplication before add.
This removes the full intermediate product; full native byte checks are required.
"""
from functools import lru_cache
import os
from pathlib import Path

TORCH_COMMIT = 'cf30153c4c131c8164ee7798e5022d810682e2cb'
SOURCE = r'''
#include <torch/extension.h>
#include <ATen/native/ReduceOpsUtils.h>
#include <ATen/native/cuda/Reduce.cuh>
#include <c10/cuda/CUDAException.h>
namespace at::native::sft_delta {
struct ProductSum {
    const float* right;
    int64_t columns;
    ReduceConfig config;
    __device__ __forceinline__ float reduce(float acc,float p,int64_t idx) const {
        const int row=config.output_idx<1>();
        const float product=__fmul_rn(p,right[int64_t(row)*columns+idx]);
        return acc+product;
    }
    __device__ __forceinline__ float combine(float a,float b) const {return a+b;}
    __device__ __forceinline__ float project(float a) const {return a;}
    __device__ __forceinline__ float translate_idx(float a,int64_t) const {return a;}
    __device__ __forceinline__ float warp_shfl_down(float a,int offset) const {
        return WARP_SHFL_DOWN(a,offset);
    }
};
at::Tensor delta(at::Tensor p,at::Tensor dp) {
    TORCH_CHECK(p.is_cuda() && p.device()==dp.device());
    TORCH_CHECK(p.scalar_type()==at::kFloat && dp.scalar_type()==at::kFloat);
    TORCH_CHECK(p.is_contiguous() && dp.is_contiguous() && p.sizes()==dp.sizes());
    TORCH_CHECK(p.dim()>=2 && p.size(-1)>0 && p.size(-1)<=32768 && p.numel()>0);
    auto output=at::empty({0},p.options());
    const int64_t dim=p.dim()-1;
    auto iter=make_reduction("sft_exact_delta",output,p,at::IntArrayRef(&dim,1),true,at::kFloat);
    TORCH_CHECK(iter.can_use_32bit_indexing());
    const auto config=setReduceConfig<float,float,4,4>(iter);
    TORCH_CHECK(config.output_vec_size==1 && config.vectorize_input);
    // Allocation alignment and row strides equal the native contiguous P*dP temporary.
    ProductSum ops{dp.data_ptr<float>(),p.size(-1),config};
    gpu_reduce_kernel<float,float,4,4>(iter,ops,0.0f);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m) {m.def("delta",&at::native::sft_delta::delta);}
'''


@lru_cache(maxsize=1)
def bind(torch,build_directory):
    assert torch.version.git_version == TORCH_COMMIT
    build = Path(build_directory);build.mkdir(parents=True,exist_ok=True)
    path = build/'native_delta.cu'
    if path.exists():assert path.read_text() == SOURCE
    else:path.write_text(SOURCE)
    from torch.utils.cpp_extension import load
    old = {name:os.environ.get(name) for name in ('MAX_JOBS','TORCH_CUDA_ARCH_LIST')}
    try:
        os.environ.update(MAX_JOBS='2',TORCH_CUDA_ARCH_LIST='8.9;12.0')
        return load(name='sft_native_delta',sources=[str(path.absolute())],
            build_directory=str(build.absolute()),extra_cuda_cflags=['-O3'],verbose=True)
    finally:
        for name,value in old.items():
            if value is None:os.environ.pop(name,None)
            else:os.environ[name] = value
