"""Joint frozen RMSNorm statistics with the pinned Torch FP32 reduction tree.

Keep the BF16 incoming-times-weight boundary and original pointwise VJP.
This is an opt-in operation experiment; native bytes require separate gates.
"""
from functools import lru_cache
import hashlib
import inspect
import os
from pathlib import Path

try:
    from . import large_sft_rmsnorm_native_reductions as parent
except ImportError:
    import large_sft_rmsnorm_native_reductions as parent

TORCH_COMMIT = 'cf30153c4c131c8164ee7798e5022d810682e2cb'
REDUCE_SHA = 'ef9bea8fdfd03cec2d7e7421cbe75d98fddfdaafddb4f25a1ed655c5861dfb65'
SOURCE = r'''
#include <torch/extension.h>
#include <ATen/native/ReduceOpsUtils.h>
#include <ATen/native/cuda/Reduce.cuh>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
namespace at::native::sft_norm_stats {
__global__ void statistics(const __nv_bfloat16* x,const __nv_bfloat16* g,
        const __nv_bfloat16* w,float* r,float* dr,int rows,int tokens,int dim,
        int64_t xh,int64_t xt,int64_t gh,int64_t gt,int64_t gd) {
    const int row=blockIdx.x*16+threadIdx.y,lane=threadIdx.x;
    if (row>=rows) return;
    const int64_t xo=(row/tokens)*xh+(row%tokens)*xt;
    const int64_t go=(row/tokens)*gh+(row%tokens)*gt;
    float square[4]={0,0,0,0},dot[4]={0,0,0,0};
    for (int column=lane*4;column<dim;column+=128) {
        #pragma unroll
        for (int j=0;j<4;++j) {
            const float a=__bfloat162float(x[xo+column+j]);
            float b=__bfloat162float(g[go+int64_t(column+j)*gd]);
            if (w) b=__bfloat162float(__float2bfloat16_rn(
                __fmul_rn(b,__bfloat162float(w[column+j]))));
            square[j]=square[j]+__fmul_rn(a,a);
            dot[j]=dot[j]+__fmul_rn(b,a);
        }
    }
    float s=((square[0]+square[1])+square[2])+square[3];
    float d=((dot[0]+dot[1])+dot[2])+dot[3];
    #pragma unroll
    for (int offset=16;offset>0;offset>>=1) {
        s=s+__shfl_down_sync(0xffffffff,s,offset);
        d=d+__shfl_down_sync(0xffffffff,d,offset);
    }
    if (lane==0) {
        const float factor=float(rows)/int64_t(rows*int64_t(dim));
        r[row]=rsqrtf(__fadd_rn(__fmul_rn(s,factor),1e-6f));
        dr[row]=d;
    }
}
std::vector<at::Tensor> stats(at::Tensor x,at::Tensor g,c10::optional<at::Tensor> w) {
    TORCH_CHECK(x.is_cuda() && x.device()==g.device() && x.scalar_type()==at::kBFloat16
        && g.scalar_type()==at::kBFloat16 && x.sizes()==g.sizes()
        && (x.dim()==3 || x.dim()==4) && x.size(0)==1 && x.stride(-1)==1);
    const int dim=x.size(-1),tokens=x.size(-2),rows=x.numel()/dim;
    TORCH_CHECK((dim==256 || dim==512 || dim==5376) && rows>=16);
    TORCH_CHECK(!w || (w->device()==x.device() && w->scalar_type()==at::kBFloat16
        && w->is_contiguous() && w->numel()==dim && !w->requires_grad()));
    // Validate the native contiguous FP32 temporary's exact reduction geometry
    // without allocating its potentially multi-GiB storage.
    auto model=at::empty({rows,dim},x.options().dtype(at::kFloat).device(at::kMeta));
    auto reduced=at::empty({0},model.options());
    const int64_t axis=1;
    auto iter=make_reduction("sft_norm_stats",reduced,model,at::IntArrayRef(&axis,1),true,at::kFloat);
    const auto config=setReduceConfig<float,float,4,4>(iter);
    TORCH_CHECK(config.vectorize_input && config.output_vec_size==1 && config.block_width==32
        && config.block_height==16 && config.step_input==32 && config.step_output==16
        && config.input_mult[0]==1 && config.input_mult[1]==0 && config.input_mult[2]==0
        && config.output_mult[0]==0 && config.output_mult[1]==1 && config.ctas_per_output==1);
    auto shape=x.sizes().vec();shape.back()=1;
    auto r=at::empty(shape,x.options().dtype(at::kFloat)),dr=at::empty_like(r);
    const int64_t xh=x.dim()==4 ? x.stride(1) : 0,gh=g.dim()==4 ? g.stride(1) : 0;
    statistics<<<(rows+15)/16,dim3(32,16),0,at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(g.data_ptr<at::BFloat16>()),
        w ? reinterpret_cast<const __nv_bfloat16*>(w->data_ptr<at::BFloat16>()) : nullptr,
        r.data_ptr<float>(),dr.data_ptr<float>(),rows,tokens,dim,
        xh,x.stride(-2),gh,g.stride(-2),g.stride(-1));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {r,dr};
}
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m) {m.def("stats",&at::native::sft_norm_stats::stats);}
'''


@lru_cache(maxsize=1)
def bind(torch,build_directory):
    assert torch.version.git_version == TORCH_COMMIT
    header = Path(torch.__file__).parent/'include/ATen/native/cuda/Reduce.cuh'
    assert hashlib.sha256(header.read_bytes()).hexdigest() == REDUCE_SHA
    build = Path(build_directory)
    build.mkdir(parents=True,exist_ok=True)
    path = build/'native_norm_stats.cu'
    if path.exists():assert path.read_text() == SOURCE
    else:path.write_text(SOURCE)
    from torch.utils.cpp_extension import load
    old = {key:os.environ.get(key) for key in ('MAX_JOBS','TORCH_CUDA_ARCH_LIST')}
    try:
        os.environ.update(MAX_JOBS='2',TORCH_CUDA_ARCH_LIST='8.9;12.0')
        return load(name='sft_native_norm_stats',sources=[str(path.absolute())],
            build_directory=str(build.absolute()),extra_cuda_cflags=['-O3','--ptxas-options=-v'],verbose=True)
    finally:
        for key,value in old.items():
            if value is None:os.environ.pop(key,None)
            else:os.environ[key] = value


OLD = '''        x = part.float()
        g = (go*weight).float() if weight is not None else go.float()
        r = torch.rsqrt(x.square().mean(-1,keepdim=True)+1e-6)
        dr = (g*x).sum(-1,keepdim=True)
'''
NEW = '''        r,dr = _statistics(part,go,weight)
'''


def create_vjp(statistics):
    source = inspect.getsource(parent.vjp)
    assert source.count(OLD) == 1
    namespace = {**vars(parent),'_statistics':statistics}
    exec(compile(source.replace(OLD,NEW),str(Path(__file__).resolve())+':vjp','exec'),namespace)
    return namespace['vjp']
