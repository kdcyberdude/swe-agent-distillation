"""Fuse native tanh-GELU/BF16 multiply; save only gate/up for its VJP.

Extract unchanged scalar formulas from the pinned PyTorch CUDA source. All
native BF16 boundaries are explicit, including incoming*up before GELU VJP.
No model admission; require native full-coordinate bits and FP64 stage gates.
"""
from functools import lru_cache
import hashlib
import os
from pathlib import Path

TORCH_COMMIT = 'cf30153c4c131c8164ee7798e5022d810682e2cb'
GELU_SHA = '1a9977ab66af25d999c7ab54feb1afb1a44973ca9fce01b07707b117330bb5f8'
LICENSE_SHA = 'bd018feef8825e88181c84eb7e3aa4eafb8f08a20d9fd6ef948569610c4a3e43'

BODY = r'''
using Vector=at::native::memory::aligned_vector<at::BFloat16,4>;
__global__ void forward_kernel(const at::BFloat16* gate,const at::BFloat16* up,
        at::BFloat16* output,at::BFloat16* activation,int64_t n,int width,int gs,int us) {
    const int64_t index=(int64_t(blockIdx.x)*blockDim.x+threadIdx.x)*4;
    if (index>=n) return;
    const int row=index/width,column=index%width;
    const Vector g=*reinterpret_cast<const Vector*>(gate+int64_t(row)*gs+column);
    const Vector u=*reinterpret_cast<const Vector*>(up+int64_t(row)*us+column);
    Vector y,a;
    #pragma unroll
    for (int j=0;j<4;++j) {
        a.val[j]=native_gelu(g.val[j]);
        y.val[j]=a.val[j]*u.val[j];
    }
    *reinterpret_cast<Vector*>(output+index)=y;
    if (activation) *reinterpret_cast<Vector*>(activation+index)=a;
}
__global__ void backward_kernel(const at::BFloat16* gate,const at::BFloat16* up,
        const at::BFloat16* incoming,at::BFloat16* gg,at::BFloat16* gu,
        at::BFloat16* activation_gradient,int64_t n,int width,int gs,int us,int hs) {
    const int64_t index=(int64_t(blockIdx.x)*blockDim.x+threadIdx.x)*4;
    if (index>=n) return;
    const int row=index/width,column=index%width;
    const Vector g=*reinterpret_cast<const Vector*>(gate+int64_t(row)*gs+column);
    const Vector u=*reinterpret_cast<const Vector*>(up+int64_t(row)*us+column);
    const Vector h=*reinterpret_cast<const Vector*>(incoming+int64_t(row)*hs+column);
    Vector dg,du,da;
    #pragma unroll
    for (int j=0;j<4;++j) {
        const auto activated=native_gelu(g.val[j]);
        da.val[j]=h.val[j]*u.val[j];
        dg.val[j]=native_gelu_backward(da.val[j],g.val[j]);
        du.val[j]=h.val[j]*activated;
    }
    *reinterpret_cast<Vector*>(gg+index)=dg;
    *reinterpret_cast<Vector*>(gu+index)=du;
    if (activation_gradient) *reinterpret_cast<Vector*>(activation_gradient+index)=da;
}
void validate(const at::Tensor& gate,const at::Tensor& up) {
    TORCH_CHECK(gate.is_cuda() && up.device()==gate.device()
        && gate.scalar_type()==at::kBFloat16 && up.scalar_type()==at::kBFloat16
        && gate.sizes()==up.sizes() && (gate.dim()==2 || (gate.dim()==3 && gate.size(0)==1))
        && gate.stride(-1)==1 && up.stride(-1)==1 && gate.numel()>0 && gate.size(-1)==21504
        && gate.stride(-2)%4==0 && up.stride(-2)%4==0);
}
std::vector<at::Tensor> forward(at::Tensor gate,at::Tensor up,bool debug) {
    validate(gate,up);
    auto output=at::empty(gate.sizes(),gate.options());
    auto activation=debug ? at::empty_like(output) : at::empty({0},gate.options());
    forward_kernel<<<(gate.numel()/4+255)/256,256,0,at::cuda::getCurrentCUDAStream()>>>(
        gate.data_ptr<at::BFloat16>(),up.data_ptr<at::BFloat16>(),output.data_ptr<at::BFloat16>(),
        debug ? activation.data_ptr<at::BFloat16>() : nullptr,
        gate.numel(),gate.size(-1),gate.stride(-2),up.stride(-2));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {output,activation};
}
std::vector<at::Tensor> backward(at::Tensor gate,at::Tensor up,at::Tensor incoming,bool debug) {
    validate(gate,up);validate(gate,incoming);
    auto gg=at::empty(gate.sizes(),gate.options()),gu=at::empty_like(gg);
    auto ga=debug ? at::empty_like(gg) : at::empty({0},gate.options());
    backward_kernel<<<(gate.numel()/4+255)/256,256,0,at::cuda::getCurrentCUDAStream()>>>(
        gate.data_ptr<at::BFloat16>(),up.data_ptr<at::BFloat16>(),incoming.data_ptr<at::BFloat16>(),
        gg.data_ptr<at::BFloat16>(),gu.data_ptr<at::BFloat16>(),
        debug ? ga.data_ptr<at::BFloat16>() : nullptr,
        gate.numel(),gate.size(-1),gate.stride(-2),up.stride(-2),incoming.stride(-2));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {gg,gu,ga};
}
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m) {
    m.def("forward",&native_gelu_product::forward);
    m.def("backward",&native_gelu_product::backward);
}
'''


def source(native_path,license_path):
    native,license_text = Path(native_path).read_text(),Path(license_path).read_text()
    assert hashlib.sha256(native.encode()).hexdigest() == GELU_SHA
    assert hashlib.sha256(license_text.encode()).hexdigest() == LICENSE_SHA
    first = '      gpu_kernel(it, [] GPU_LAMBDA(scalar_t x) -> scalar_t {\n'
    second = '          gpu_kernel(it, [] GPU_LAMBDA(scalar_t dy, scalar_t x) -> scalar_t {\n'
    assert native.count(first) == native.count(second) == 2
    forward = native.split(first,1)[1].split('      });',1)[0]
    backward = native.split(second,1)[1].split('        });',1)[0]
    assert 'c10::cuda::compat::tanh(inner)' in forward and 'tanh_derivative' in backward
    assert '*/' not in license_text
    return ('/* PyTorch native GELU formulas, '+TORCH_COMMIT+'; original license:\n'+license_text+'\n*/\n'
        '#define _USE_MATH_DEFINES\n#include <torch/extension.h>\n#include <ATen/OpMathType.h>\n'
        '#include <ATen/cuda/CUDAContext.h>\n#include <ATen/native/cuda/MemoryAccess.cuh>\n'
        '#include <c10/cuda/CUDAMathCompat.h>\n#include <c10/cuda/CUDAException.h>\n#include <cmath>\n'
        'namespace native_gelu_product {\nusing scalar_t=at::BFloat16;\n'
        '__device__ __forceinline__ scalar_t native_gelu(scalar_t x) {\n'+forward+'}\n'
        '__device__ __forceinline__ scalar_t native_gelu_backward(scalar_t dy,scalar_t x) {\n'+backward+'}\n'+BODY)


@lru_cache(maxsize=1)
def bind(torch,native_path,license_path,build_directory):
    assert torch.version.git_version == TORCH_COMMIT
    build = Path(build_directory)
    build.mkdir(parents=True,exist_ok=True)
    path = build/'native_gelu_product.cu'
    rendered = source(native_path,license_path)
    if path.exists():assert path.read_text() == rendered
    else:path.write_text(rendered)
    from torch.utils.cpp_extension import load
    old = {key:os.environ.get(key) for key in ('MAX_JOBS','TORCH_CUDA_ARCH_LIST')}
    try:
        os.environ.update(MAX_JOBS='2',TORCH_CUDA_ARCH_LIST='8.9;12.0')
        return load(name='sft_native_gelu_product',sources=[str(path.absolute())],
            build_directory=str(build.absolute()),extra_cuda_cflags=['-O3','--ptxas-options=-v'],verbose=True)
    finally:
        for key,value in old.items():
            if value is None:os.environ.pop(key,None)
            else:os.environ[key] = value


def create(torch,backend):
    class Product(torch.autograd.Function):
        @staticmethod
        def forward(ctx,gate,up):
            ctx.save_for_backward(gate,up)
            return backend.forward(gate,up,False)[0]

        @staticmethod
        def backward(ctx,incoming):
            assert not torch.is_grad_enabled(), 'First-order native frozen MLP only'
            gate,up = ctx.saved_tensors
            return tuple(backend.backward(gate,up,incoming,False)[:2])
    return Product.apply
