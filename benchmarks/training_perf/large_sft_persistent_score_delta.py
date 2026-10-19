"""Single-pass P/dS packing with the pinned native512-thread reduction tree.

Retain represented probabilities in registers until the row sum is ready;
reload incoming derivatives to fit the512-thread block's register budget.
This is an operation experiment, without model admission.
The vector4 accumulation and warp/block reduction follow PyTorch Reduce.cuh
at cf30153c4c131c8164ee7798e5022d810682e2cb (BSD-3-Clause).
"""
from functools import lru_cache
import hashlib
import os
from pathlib import Path

try:
    from . import large_sft_score_delta_pack as parent
except ImportError:
    import large_sft_score_delta_pack as parent

REDUCE_SHA = 'ef9bea8fdfd03cec2d7e7421cbe75d98fddfdaafddb4f25a1ed655c5861dfb65'
SOURCE = r'''
#include <torch/extension.h>
#include <ATen/native/ReduceOpsUtils.h>
#include <ATen/native/cuda/Reduce.cuh>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <math_constants.h>
#include <cmath>
namespace at::native::sft_persistent_pds {
__global__ void fused_kernel(const float* scores,const float* dp,const float* statistics,
        float* delta,__nv_bfloat16* ph,__nv_bfloat16* pl,
        __nv_bfloat16* dh,__nv_bfloat16* dl,float* probability,float* derivative,
        int classes,int query_start,int query_length) {
    // Native config: block=(32,16), one CTA per output, input stride512.
    const int row=blockIdx.x,lane=threadIdx.x,warp=threadIdx.y;
    const int tid=warp*32+lane,limit=query_start+row%query_length;
    const int64_t base=int64_t(row)*classes;
    const float maximum=statistics[2*row],sum=statistics[2*row+1];
    float probabilities[64];
    float accumulator[4]={0.0f,0.0f,0.0f,0.0f};
    #pragma unroll
    for (int tile=0;tile<16;++tile) {
        const int column=tid*4+tile*2048;
        if (column<classes) {
            using Input=at::native::memory::aligned_vector<float,4>;
            const Input values=*reinterpret_cast<const Input*>(scores+base+column);
            const Input gradients=*reinterpret_cast<const Input*>(dp+base+column);
            #pragma unroll
            for (int j=0;j<4;++j) {
                const float value=column+j<=limit ? values.val[j] : -CUDART_INF_F;
                const float p=std::exp(value-maximum)/sum;
                probabilities[4*tile+j]=p;
                accumulator[j]=accumulator[j]+__fmul_rn(p,gradients.val[j]);
            }
        }
    }
    float reduced=((accumulator[0]+accumulator[1])+accumulator[2])+accumulator[3];
    // Native block_x_reduce: descending shuffles, followed by block_y_reduce.
    #pragma unroll
    for (int offset=16;offset>0;offset>>=1)
        reduced=reduced+__shfl_down_sync(0xffffffff,reduced,offset);
    __shared__ float shared[512];
    shared[tid]=reduced;
    #pragma unroll
    for (int offset=8;offset>0;offset>>=1) {
        __syncthreads();
        if (warp<offset) {
            reduced=reduced+shared[tid+offset*32];
            shared[tid]=reduced;
        }
    }
    if (tid==0) delta[row]=reduced;
    __syncthreads();
    reduced=shared[0];
    #pragma unroll
    for (int tile=0;tile<16;++tile) {
        const int column=tid*4+tile*2048;
        if (column<classes) {
            using Output=at::native::memory::aligned_vector<__nv_bfloat16,4>;
            using Input=at::native::memory::aligned_vector<float,4>;
            Output phi,plo,dhi,dlo;
            Input ps,ds;
            Input gradients;
            // Force a reload instead of keeping another64 floats live.
            asm volatile("ld.global.v4.f32 {%0,%1,%2,%3},[%4];"
                : "=f"(gradients.val[0]),"=f"(gradients.val[1]),
                  "=f"(gradients.val[2]),"=f"(gradients.val[3])
                : "l"(dp+base+column) : "memory");
            #pragma unroll
            for (int j=0;j<4;++j) {
                const float p=probabilities[4*tile+j];
                const float d=__fmul_rn(p,__fsub_rn(gradients.val[j],reduced));
                phi.val[j]=__float2bfloat16_rn(p);
                plo.val[j]=__float2bfloat16_rn(__fsub_rn(p,__bfloat162float(phi.val[j])));
                dhi.val[j]=__float2bfloat16_rn(d);
                dlo.val[j]=__float2bfloat16_rn(__fsub_rn(d,__bfloat162float(dhi.val[j])));
                ps.val[j]=p;ds.val[j]=d;
            }
            *reinterpret_cast<Output*>(ph+base+column)=phi;
            *reinterpret_cast<Output*>(pl+base+column)=plo;
            *reinterpret_cast<Output*>(dh+base+column)=dhi;
            *reinterpret_cast<Output*>(dl+base+column)=dlo;
            if (probability) *reinterpret_cast<Input*>(probability+base+column)=ps;
            if (derivative) *reinterpret_cast<Input*>(derivative+base+column)=ds;
        }
    }
}
std::vector<at::Tensor> fused(at::Tensor scores,at::Tensor dp,at::Tensor statistics,
        int query_start,int query_length,bool debug) {
    TORCH_CHECK(scores.is_cuda() && scores.device()==dp.device() && scores.device()==statistics.device()
        && scores.scalar_type()==at::kFloat && dp.scalar_type()==at::kFloat
        && statistics.scalar_type()==at::kFloat && scores.is_contiguous()
        && dp.is_contiguous() && statistics.is_contiguous() && scores.sizes()==dp.sizes()
        && scores.dim()>=2);
    const int classes=scores.size(-1),rows=scores.numel()/classes;
    TORCH_CHECK(classes>=12288 && classes<=32768 && classes%4==0 && query_start>0
        && query_length>0 && query_length<=256 && query_start+query_length==classes
        && rows%query_length==0 && statistics.dim()==2
        && statistics.size(0)==rows && statistics.size(1)==2);
    auto delta=at::empty({0},scores.options());
    const int64_t dim=scores.dim()-1;
    auto iter=make_reduction("sft_persistent_pds",delta,scores,at::IntArrayRef(&dim,1),true,at::kFloat);
    const auto config=setReduceConfig<float,float,4,4>(iter);
    TORCH_CHECK(config.vectorize_input && config.output_vec_size==1 && config.block_width==32
        && config.block_height==16 && config.step_input==512 && config.step_output==1
        && config.input_mult[0]==1 && config.input_mult[1]==32 && config.input_mult[2]==0
        && config.output_mult[0]==0 && config.output_mult[1]==0 && config.ctas_per_output==1);
    cudaFuncAttributes attributes;
    C10_CUDA_CHECK(cudaFuncGetAttributes(&attributes,fused_kernel));
    TORCH_CHECK(attributes.numRegs<=128,"Persistent512-thread kernel exceeds register budget: ",attributes.numRegs);
    auto ph=at::empty_like(scores,scores.options().dtype(at::kBFloat16));
    auto pl=at::empty_like(ph),dh=at::empty_like(ph),dl=at::empty_like(ph);
    auto p=debug ? at::empty_like(scores) : at::empty({0},scores.options());
    auto ds=debug ? at::empty_like(scores) : at::empty({0},scores.options());
    fused_kernel<<<rows,dim3(32,16),0,at::cuda::getCurrentCUDAStream()>>>(
        scores.data_ptr<float>(),dp.data_ptr<float>(),statistics.data_ptr<float>(),delta.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16*>(ph.data_ptr<at::BFloat16>()),
        reinterpret_cast<__nv_bfloat16*>(pl.data_ptr<at::BFloat16>()),
        reinterpret_cast<__nv_bfloat16*>(dh.data_ptr<at::BFloat16>()),
        reinterpret_cast<__nv_bfloat16*>(dl.data_ptr<at::BFloat16>()),
        debug ? p.data_ptr<float>() : nullptr,debug ? ds.data_ptr<float>() : nullptr,
        classes,query_start,query_length);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {delta,ph,pl,dh,dl,p,ds};
}
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m) {m.def("fused",&at::native::sft_persistent_pds::fused);}
'''


@lru_cache(maxsize=1)
def bind(torch,build_directory):
    assert torch.version.git_version == parent.parent.TORCH_COMMIT
    header = Path(torch.__file__).parent/'include/ATen/native/cuda/Reduce.cuh'
    assert hashlib.sha256(header.read_bytes()).hexdigest() == REDUCE_SHA
    build = Path(build_directory)
    build.mkdir(parents=True,exist_ok=True)
    path = build/'persistent_score_delta.cu'
    if path.exists():assert path.read_text() == SOURCE
    else:path.write_text(SOURCE)
    from torch.utils.cpp_extension import load
    old = {key:os.environ.get(key) for key in ('MAX_JOBS','TORCH_CUDA_ARCH_LIST')}
    try:
        os.environ.update(MAX_JOBS='2',TORCH_CUDA_ARCH_LIST='8.9;12.0')
        return load(name='sft_persistent_score_delta',sources=[str(path.absolute())],
            build_directory=str(build.absolute()),extra_cuda_cflags=['-O3','--ptxas-options=-v'],verbose=True)
    finally:
        for key,value in old.items():
            if value is None:os.environ.pop(key,None)
            else:os.environ[key] = value
