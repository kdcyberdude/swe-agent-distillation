"""Change only output-tile visitation for one no-split-K SM89 Marlin shape.

Both the original and reordered kernels compile from the exact installed
vLLM commit. Full native output bytes must pass before any model admission.
"""
from functools import lru_cache
import hashlib
import os
from pathlib import Path

COMMIT = 'ced6857afa0ea7b2e3f0846a62e1394e90f15607'
UPSTREAM_SHA = {
    'marlin_template.h':'972ffd66fdfb6781dad13daea1167981821a78b86a93d865baa2b3c3ed11cd19',
    'marlin.cuh':'8a129f1f3086d83c7f33ee8fdb38a0d68c0b167c99c9cef60394c3219ede86b7',
    'marlin_dtypes.cuh':'15b90a65eadb200a3f7165e2e0d7d899f36d4993b20dbd89093ef2cea274da71',
    'dequant.h':'39c4640d2de39374ef5d96e7fa27701a675922113c3f5b05d45369321090e728',
    'marlin_mma.h':'bf863d252bfc468eaff42b2c1bda583c5e6ab97ceacf0ac248c164564ddcce9b',
    'core/scalar_type.hpp':'8d3671759c43a0219f51e3a1f32c94ef5d70ecc99e264100f4015a781d94bb99',
    'LICENSE':'c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4',
}
SEAMS = (
    ('      par_id = slice_col_par / n_tiles;\n      slice_col = slice_col_par % n_tiles;\n',
     '      par_id = slice_col_par % parallel;\n      slice_col = slice_col_par / parallel;\n'),
    ('      slice_col = (slice_col_par + global_mn_tiles - part2_mn_tiles) % n_tiles;\n'
     '      par_id = (slice_col_par + global_mn_tiles - part2_mn_tiles) / n_tiles;\n',
     '      slice_col = (slice_col_par + global_mn_tiles - part2_mn_tiles) / parallel;\n'
     '      par_id = (slice_col_par + global_mn_tiles - part2_mn_tiles) % parallel;\n'))


def transform(original):
    changed = original
    for before,after in SEAMS:
        assert changed.count(before) == 1
        changed = changed.replace(before,after)
    inverse = changed
    for before,after in reversed(SEAMS):inverse = inverse.replace(after,before)
    assert inverse == original, 'Only full-K output tile visitation changes'
    return changed


CUDA = r'''
#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>
#define MARLIN_NAMESPACE_NAME KERNEL_NAMESPACE
#include "HEADER_NAME"
namespace {
auto selected_kernel() {
    return KERNEL_NAMESPACE::Marlin<vllm::kBFloat16.id(),vllm::kU4B8.id(),
        vllm::kBFloat16.id(),vllm::kBFloat16.id(),256,4,16,4,false,4,2,false>;
}
}
at::Tensor FUNCTION_NAME(at::Tensor a,at::Tensor q,at::Tensor scales,
                         at::Tensor workspace,at::Tensor output) {
    TORCH_CHECK(a.is_cuda() && a.scalar_type()==at::kBFloat16 && a.dim()==2);
    TORCH_CHECK(a.size(0)==1024 && a.size(1)==5376 && a.is_contiguous());
    TORCH_CHECK(q.device()==a.device() && q.scalar_type()==at::kInt && q.is_contiguous());
    TORCH_CHECK(q.dim()==2 && q.size(0)==336 && q.size(1)==86016);
    TORCH_CHECK(scales.device()==a.device() && scales.scalar_type()==at::kBFloat16 && scales.is_contiguous());
    TORCH_CHECK(scales.dim()==2 && scales.size(0)==168 && scales.size(1)==43008);
    TORCH_CHECK(workspace.device()==a.device() && workspace.scalar_type()==at::kInt && workspace.numel()>=128 && workspace.is_contiguous());
    TORCH_CHECK(output.device()==a.device() && output.scalar_type()==at::kBFloat16 && output.is_contiguous());
    TORCH_CHECK(output.dim()==2 && output.size(0)==1024 && output.size(1)==43008);
    c10::cuda::CUDAGuard guard(a.device());
    int major,minor,sms,shared;
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&major,cudaDevAttrComputeCapabilityMajor,a.get_device()));
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&minor,cudaDevAttrComputeCapabilityMinor,a.get_device()));
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&sms,cudaDevAttrMultiProcessorCount,a.get_device()));
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&shared,cudaDevAttrMaxSharedMemoryPerBlockOptin,a.get_device()));
    TORCH_CHECK(major==8 && minor==9 && sms==128 && shared==101376);
    auto temporary=at::empty({128*64*256},a.options().dtype(at::kFloat));
    auto kernel=selected_kernel();
    C10_CUDA_CHECK(cudaFuncSetAttribute(kernel,cudaFuncAttributeMaxDynamicSharedMemorySize,101376));
    kernel<<<128,256,101376,c10::cuda::getCurrentCUDAStream(a.get_device())>>>(
        reinterpret_cast<const int4*>(a.data_ptr()),reinterpret_cast<const int4*>(q.data_ptr()),
        reinterpret_cast<int4*>(output.data_ptr()),reinterpret_cast<int4*>(temporary.data_ptr()),
        nullptr,nullptr,reinterpret_cast<const int4*>(scales.data_ptr()),nullptr,nullptr,
        1024,43008,5376,5376,workspace.data_ptr<int>(),false,false,true,101376);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}
std::vector<int64_t> EVIDENCE_NAME(int device) {
    c10::cuda::CUDAGuard guard(device);
    int sms,l2,shared;
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&sms,cudaDevAttrMultiProcessorCount,device));
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&l2,cudaDevAttrL2CacheSize,device));
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&shared,cudaDevAttrMaxSharedMemoryPerBlockOptin,device));
    cudaFuncAttributes attributes;
    C10_CUDA_CHECK(cudaFuncGetAttributes(&attributes,selected_kernel()));
    return {sms,l2,shared,attributes.numRegs,static_cast<int64_t>(attributes.localSizeBytes)};
}
'''
CPP = r'''
#include <torch/extension.h>
at::Tensor original_forward(at::Tensor,at::Tensor,at::Tensor,at::Tensor,at::Tensor);
at::Tensor swizzled_forward(at::Tensor,at::Tensor,at::Tensor,at::Tensor,at::Tensor);
std::vector<int64_t> original_evidence(int);
std::vector<int64_t> swizzled_evidence(int);
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m) {
    m.def("reference",&original_forward);m.def("forward",&swizzled_forward);
    m.def("original_evidence",&original_evidence);m.def("swizzled_evidence",&swizzled_evidence);
}
'''


@lru_cache(maxsize=1)
def bind(torch,upstream_directory,build_directory):
    assert torch.version.git_version == 'cf30153c4c131c8164ee7798e5022d810682e2cb'
    upstream,build = Path(upstream_directory),Path(build_directory)
    for name,digest in UPSTREAM_SHA.items():
        assert hashlib.sha256((upstream/name).read_bytes()).hexdigest() == digest,name
    build.mkdir(parents=True,exist_ok=True)
    original = (upstream/'marlin_template.h').read_text()
    files = {'original_template.h':original,'swizzled_template.h':transform(original),'binding.cpp':CPP}
    for label in ('original','swizzled'):
        files[label+'.cu'] = CUDA.replace('KERNEL_NAMESPACE','sft_marlin_'+label+'_v1').replace(
            'HEADER_NAME',label+'_template.h').replace('FUNCTION_NAME',label+'_forward').replace(
            'EVIDENCE_NAME',label+'_evidence')
    for name,data in files.items():
        path = build/name
        if path.exists():assert path.read_text() == data,'Immutable compiled source'
        else:path.write_text(data)
    prior = {name:os.environ.get(name) for name in ('MAX_JOBS','TORCH_CUDA_ARCH_LIST')}
    os.environ.update(MAX_JOBS='2',TORCH_CUDA_ARCH_LIST='8.9')
    try:
        from torch.utils.cpp_extension import load
        return load(name='sft_marlin_mn_swizzle_v1',sources=[str((build/name).absolute())
            for name in ('binding.cpp','original.cu','swizzled.cu')],build_directory=str(build.absolute()),
            extra_include_paths=[str(upstream.absolute())],extra_cuda_cflags=['-O3'],verbose=True)
    finally:
        for name,value in prior.items():
            if value is None:os.environ.pop(name,None)
            else:os.environ[name] = value
