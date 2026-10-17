"""Cache-local score/dP subtiles; original256-query packed output layout.

Only temporary QK/dP row count and output indexing change. Original classes,
represented FP32 reduction order and final full-query gradient GEMMs remain.
Require full native intermediate bytes before any integration.
"""
from functools import lru_cache
import hashlib
import os
from pathlib import Path

try:
    from . import large_sft_persistent_score_delta as parent
except ImportError:
    import large_sft_persistent_score_delta as parent

HOST = r'''
void into(at::Tensor scores,at::Tensor dp,at::Tensor statistics,
        at::Tensor delta,at::Tensor ph,at::Tensor pl,at::Tensor dh,at::Tensor dl,
        at::Tensor probability,at::Tensor derivative,
        int query_start,int full_length,int offset,int query_length) {
    TORCH_CHECK(scores.is_cuda() && scores.scalar_type()==at::kFloat && scores.is_contiguous()
        && dp.device()==scores.device() && dp.scalar_type()==at::kFloat
        && dp.is_contiguous() && dp.sizes()==scores.sizes() && scores.dim()==3);
    const int classes=scores.size(-1),heads=scores.size(0),rows=scores.numel()/classes;
    TORCH_CHECK(classes>=12288 && classes<=32768 && classes%4==0 && query_start>0
        && full_length>0 && full_length<=256 && query_start+full_length==classes
        && offset>=0 && query_length>=2 && query_length<=128
        && offset+query_length<=full_length && scores.size(1)==query_length && heads==8);
    const int full_rows=heads*full_length;
    TORCH_CHECK(statistics.device()==scores.device() && statistics.scalar_type()==at::kFloat
        && statistics.is_contiguous() && statistics.dim()==2
        && statistics.size(0)==full_rows && statistics.size(1)==2);
    for (const auto& output:{delta,ph,pl,dh,dl,probability,derivative})
        TORCH_CHECK(output.device()==scores.device() && output.is_contiguous());
    TORCH_CHECK(delta.scalar_type()==at::kFloat && delta.numel()==full_rows);
    for (const auto& output:{ph,pl,dh,dl})
        TORCH_CHECK(output.scalar_type()==at::kBFloat16 && output.dim()==3
            && output.size(0)==heads && output.size(1)==full_length && output.size(2)==classes);
    for (const auto& output:{probability,derivative})
        TORCH_CHECK(output.scalar_type()==at::kFloat &&
            (output.numel()==0 || output.sizes()==ph.sizes()));
    auto temporary=at::empty({0},scores.options());
    const int64_t dim=scores.dim()-1;
    auto iter=make_reduction("sft_subtile_pds",temporary,scores,at::IntArrayRef(&dim,1),true,at::kFloat);
    const auto config=setReduceConfig<float,float,4,4>(iter);
    TORCH_CHECK(config.vectorize_input && config.output_vec_size==1 && config.block_width==32
        && config.block_height==16 && config.step_input==512 && config.step_output==1
        && config.input_mult[0]==1 && config.input_mult[1]==32 && config.input_mult[2]==0
        && config.output_mult[0]==0 && config.output_mult[1]==0 && config.ctas_per_output==1);
    cudaFuncAttributes attributes;
    C10_CUDA_CHECK(cudaFuncGetAttributes(&attributes,fused_kernel));
    TORCH_CHECK(attributes.numRegs<=128);
    fused_kernel<<<rows,dim3(32,16),0,at::cuda::getCurrentCUDAStream()>>>(
        scores.data_ptr<float>(),dp.data_ptr<float>(),statistics.data_ptr<float>(),delta.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16*>(ph.data_ptr<at::BFloat16>()),
        reinterpret_cast<__nv_bfloat16*>(pl.data_ptr<at::BFloat16>()),
        reinterpret_cast<__nv_bfloat16*>(dh.data_ptr<at::BFloat16>()),
        reinterpret_cast<__nv_bfloat16*>(dl.data_ptr<at::BFloat16>()),
        probability.numel() ? probability.data_ptr<float>() : nullptr,
        derivative.numel() ? derivative.data_ptr<float>() : nullptr,
        classes,query_start,query_length,full_length,offset);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m) {m.def("into",&at::native::sft_subtile_pds::into);}
'''


def source():
    original = parent.SOURCE.split('std::vector<at::Tensor> fused(')[0]
    seams = [
        ('namespace at::native::sft_persistent_pds {','namespace at::native::sft_subtile_pds {',1),
        ('        int classes,int query_start,int query_length) {',
         '        int classes,int query_start,int query_length,int full_length,int offset) {',1),
        ('    const int tid=warp*32+lane,limit=query_start+row%query_length;',
         '    const int tid=warp*32+lane,limit=query_start+offset+row%query_length;\n'
         '    const int destination=(row/query_length)*full_length+offset+row%query_length;\n'
         '    const int64_t output_base=int64_t(destination)*classes;',1),
        ('statistics[2*row],sum=statistics[2*row+1]',
         'statistics[2*destination],sum=statistics[2*destination+1]',1),
        ('delta[row]=reduced','delta[destination]=reduced',1),
    ]
    for name in ('ph','pl','dh','dl','probability','derivative'):
        seams.append((name+'+base+column',name+'+output_base+column',1))
    changed = original
    for before,after,count in seams:
        assert changed.count(before) == count
        changed = changed.replace(before,after)
    inverse = changed
    for before,after,_ in reversed(seams):inverse = inverse.replace(after,before)
    assert inverse == original, 'Every native FP32 operation and BF16 rounding preserved'
    return changed+HOST


@lru_cache(maxsize=1)
def bind(torch,build_directory):
    assert torch.version.git_version == parent.parent.parent.TORCH_COMMIT
    header = Path(torch.__file__).parent/'include/ATen/native/cuda/Reduce.cuh'
    assert hashlib.sha256(header.read_bytes()).hexdigest() == parent.REDUCE_SHA
    build = Path(build_directory)
    build.mkdir(parents=True,exist_ok=True)
    path = build/'subtile_score_delta.cu'
    rendered = source()
    if path.exists():assert path.read_text() == rendered
    else:path.write_text(rendered)
    from torch.utils.cpp_extension import load
    old = {key:os.environ.get(key) for key in ('MAX_JOBS','TORCH_CUDA_ARCH_LIST')}
    try:
        os.environ.update(MAX_JOBS='2',TORCH_CUDA_ARCH_LIST='8.9;12.0')
        return load(name='sft_subtile_score_delta',sources=[str(path.absolute())],
            build_directory=str(build.absolute()),extra_cuda_cflags=['-O3','--ptxas-options=-v'],verbose=True)
    finally:
        for key,value in old.items():
            if value is None:os.environ.pop(key,None)
            else:os.environ[key] = value
