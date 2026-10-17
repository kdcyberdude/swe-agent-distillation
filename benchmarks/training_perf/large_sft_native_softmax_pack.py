"""Experimental large-row causal mask/native-softmax/dual-BF16 packing fusion.

Reuse the installed-commit PyTorch ILP4 reduction helpers and block tree.
Only large, aligned global rows using its regular1024thread kernel are admitted.
Native byte identity and fixed numerical gates are required before training.
"""
from functools import lru_cache
import hashlib
import os
from pathlib import Path

TORCH_COMMIT = 'cf30153c4c131c8164ee7798e5022d810682e2cb'
SOURCE_SHA = 'e5cd9d7b9d2628058be783eeac0ad859e8fa5f242e940c09dc72dc70f15c45d3'
LICENSE_SHA = 'bd018feef8825e88181c84eb7e3aa4eafb8f08a20d9fd6ef948569610c4a3e43'
SOURCE_URL = f'https://raw.githubusercontent.com/pytorch/pytorch/{TORCH_COMMIT}/aten/src/ATen/native/cuda/SoftMax.cu'


def section(source,start,end):
    assert source.count(start) == source.count(end) == 1
    return source[source.index(start):source.index(end)]


def render(source,license_text):
    assert hashlib.sha256(source.encode()).hexdigest() == SOURCE_SHA
    assert hashlib.sha256(license_text.encode()).hexdigest() == LICENSE_SHA
    helpers = section(source,'template<typename T>\nstruct Add {','// Note that it\'s not a complete block-wide reduction.')
    helpers += section(source,'template <typename T, typename AccumT>\nstruct MaxFloat','template<typename T, typename AccumT>\nstruct SumExpfFloat')
    helpers += section(source,'template <template<typename> class Reduction, typename T>\n__device__ __forceinline__\nT blockReduceWarp(',
        'template <template<typename> class Reduction, typename T>\n__device__ __forceinline__\nT blockReduceWarpInverse(')
    reduction = section(source,'template <template<typename, typename> class Reduction, int ILP, typename T, typename AccumT, typename index_t=int>',
        'int32_t potential_register_count(')
    seams = [('          AccumT defaultVal)','          AccumT defaultVal, int limit)'),
        ('threadVal = r(threadVal, data[offset]);','threadVal = r(threadVal, offset <= limit ? data[offset] : -CUDART_INF_F);'),
        ('threadVal = r(threadVal, v[j]);','threadVal = r(threadVal, offset * ILP + j <= limit ? v[j] : -CUDART_INF_F);')]
    original = reduction
    for before,after in seams:
        assert reduction.count(before) == (2 if 'data[offset]' in before else 1)
        reduction = reduction.replace(before,after)
    inverse = reduction
    for before,after in reversed(seams):inverse = inverse.replace(after,before)
    assert inverse == original
    return '/* Adapted from '+SOURCE_URL+'\n'+license_text+'*/\n'+PREFIX+helpers+reduction+SUFFIX


PREFIX = r'''
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <ATen/native/cuda/MemoryAccess.cuh>
#include <ATen/native/cuda/block_reduce.cuh>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <math_constants.h>
#include <limits>
namespace at::native::sft_softmax_pack {
'''

SUFFIX = r'''
__global__ void fused(const float* input, __nv_bfloat16* high, __nv_bfloat16* low,
                      float* probability, int classes, int query_start, int query_length) {
    extern __shared__ float shared[];
    const int limit = query_start + blockIdx.x % query_length;
    const int64_t base = int64_t(blockIdx.x) * classes;
    input += base; high += base; low += base;
    if (probability) probability += base;
    const float thread_max = ilpReduce<MaxFloat,4,float,float>(0,input,classes,
        MaxFloat<float,float>(),std::numeric_limits<float>::lowest(),limit);
    const float maximum = blockReduceWarp<Max,float>(shared,thread_max,
        Max<float>(),std::numeric_limits<float>::lowest());
    const float thread_exp = ilpReduce<SumExpFloat,4,float,float>(0,input,classes,
        SumExpFloat<float,float>(maximum),0.0f,limit);
    const float sum = blockReduceWarp<Add,float>(shared,thread_exp,Add<float>(),0.0f);
    using Input = at::native::memory::aligned_vector<float,4>;
    using Packed = at::native::memory::aligned_vector<__nv_bfloat16,4>;
    for (int offset = threadIdx.x; offset*4 < classes; offset += blockDim.x) {
        Input values = reinterpret_cast<const Input*>(input)[offset];
        Packed hi,lo;
        #pragma unroll
        for (int j=0;j<4;++j) {
            const int column = offset*4+j;
            const float value = column <= limit ? values.val[j] : -CUDART_INF_F;
            const float p = std::exp(value-maximum)/sum;
            hi.val[j] = __float2bfloat16_rn(p);
            lo.val[j] = __float2bfloat16_rn(__fsub_rn(p,__bfloat162float(hi.val[j])));
            if (probability) probability[column] = p;
        }
        reinterpret_cast<Packed*>(high)[offset] = hi;
        reinterpret_cast<Packed*>(low)[offset] = lo;
    }
}
std::vector<at::Tensor> pack(at::Tensor input,int query_start,int query_length,bool debug) {
    TORCH_CHECK(input.is_cuda() && input.scalar_type()==at::kFloat && input.is_contiguous());
    const int64_t classes = input.size(-1), rows = input.numel()/classes;
    TORCH_CHECK(classes >= 12288 && classes <= 32768 && classes%4 == 0);
    TORCH_CHECK(query_length>0 && query_length<=256 && rows%query_length==0);
    TORCH_CHECK(query_start>=0 && query_start+query_length==classes);
    TORCH_CHECK(at::cuda::getCurrentDeviceProperties()->sharedMemPerBlock == 49152);
    auto high=at::empty_like(input,input.options().dtype(at::kBFloat16));
    auto low=at::empty_like(high);
    auto p=debug ? at::empty_like(input) : at::empty({0},input.options());
    fused<<<rows,1024,128,at::cuda::getCurrentCUDAStream()>>>(input.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16*>(high.data_ptr<at::BFloat16>()),
        reinterpret_cast<__nv_bfloat16*>(low.data_ptr<at::BFloat16>()),
        debug ? p.data_ptr<float>() : nullptr,classes,query_start,query_length);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {high,low,p};
}
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m) {m.def("pack",&at::native::sft_softmax_pack::pack);}
'''


@lru_cache(maxsize=1)
def bind(torch,upstream,license_path,build_directory):
    assert torch.version.git_version == TORCH_COMMIT
    source = render(Path(upstream).read_text(),Path(license_path).read_text())
    build = Path(build_directory);build.mkdir(parents=True,exist_ok=True)
    path = build/'native_softmax_pack.cu'
    if path.exists():assert path.read_text() == source
    else:path.write_text(source)
    from torch.utils.cpp_extension import load
    old = {name:os.environ.get(name) for name in ('MAX_JOBS','TORCH_CUDA_ARCH_LIST')}
    try:
        os.environ.update(MAX_JOBS='2',TORCH_CUDA_ARCH_LIST='8.9;12.0')
        return load(name='sft_native_softmax_pack',sources=[str(path.absolute())],
            build_directory=str(build.absolute()),extra_cuda_cflags=['-O3'],verbose=True)
    finally:
        for name,value in old.items():
            if value is None:os.environ.pop(name,None)
            else:os.environ[name] = value
