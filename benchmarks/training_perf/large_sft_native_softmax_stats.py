"""Separate native softmax build exporting its actual FP32 max and sum.

The original1024-thread ILP4 reductions and probability/packing expressions
are unchanged. This module does not modify or replace an admitted provider.
"""
from functools import lru_cache
import os
from pathlib import Path

try:
    from . import large_sft_native_softmax_pack as parent
except ImportError:
    import large_sft_native_softmax_pack as parent

SEAMS = (
    ('float* probability, int classes, int query_start, int query_length)',
     'float* probability, float* statistics, int classes, int query_start, int query_length)'),
    ('    const float sum = blockReduceWarp<Add,float>(shared,thread_exp,Add<float>(),0.0f);\n',
     '    const float sum = blockReduceWarp<Add,float>(shared,thread_exp,Add<float>(),0.0f);\n'
     '    if (threadIdx.x == 0) {\n'
     '        statistics[2*blockIdx.x] = maximum;\n'
     '        statistics[2*blockIdx.x+1] = sum;\n'
     '    }\n'),
    ('    auto p=debug ? at::empty_like(input) : at::empty({0},input.options());\n',
     '    auto p=debug ? at::empty_like(input) : at::empty({0},input.options());\n'
     '    auto statistics=at::empty({rows,2},input.options());\n'),
    ('debug ? p.data_ptr<float>() : nullptr,classes,query_start,query_length);',
     'debug ? p.data_ptr<float>() : nullptr,statistics.data_ptr<float>(),classes,query_start,query_length);'),
    ('    return {high,low,p};','    return {high,low,p,statistics};'))


def render_export(upstream,license_text):
    original = parent.render(upstream,license_text)
    changed = original
    for before,after in SEAMS:
        assert changed.count(before) == 1
        changed = changed.replace(before,after,1)
    inverse = changed
    for before,after in reversed(SEAMS):inverse = inverse.replace(after,before,1)
    assert inverse == original
    assert changed.count('sft_softmax_pack') == 2
    return changed.replace('sft_softmax_pack','sft_softmax_stats')


def cached_source():
    original = parent.SUFFIX
    kernel = original[:original.index('std::vector<at::Tensor> pack(')]
    begin = kernel.index('    const float thread_max =')
    end = kernel.index('    using Input =')
    changed = kernel[:begin]+'''    const float maximum = statistics[2*blockIdx.x];
    const float sum = statistics[2*blockIdx.x+1];
'''+kernel[end:]
    changed = changed.replace('__global__ void fused(','__global__ void cached(',1)
    changed = changed.replace('float* probability, int classes,',
        'float* probability, const float* statistics, int classes,',1)
    wrapper = parent.section(original,'std::vector<at::Tensor> pack(',
        '\n}\nPYBIND11_MODULE')
    wrapper = wrapper.replace('pack(at::Tensor input,',
        'cached_pack(at::Tensor input,at::Tensor statistics,',1)
    before = '    auto high=at::empty_like(input,input.options().dtype(at::kBFloat16));'
    after = '''    TORCH_CHECK(statistics.is_cuda() && statistics.device()==input.device()
        && statistics.scalar_type()==at::kFloat && statistics.is_contiguous()
        && statistics.dim()==2 && statistics.size(0)==rows && statistics.size(1)==2);
'''+before
    assert wrapper.count(before) == 1
    wrapper = wrapper.replace(before,after,1)
    wrapper = wrapper.replace('fused<<<rows,1024,128,','cached<<<rows,256,0,',1)
    wrapper = wrapper.replace('debug ? p.data_ptr<float>() : nullptr,classes,',
        'debug ? p.data_ptr<float>() : nullptr,statistics.data_ptr<float>(),classes,',1)
    return changed+wrapper+'\n'


def render(upstream,license_text):
    exported = render_export(upstream,license_text)
    before = '}\nPYBIND11_MODULE(TORCH_EXTENSION_NAME,m) {m.def("pack",&at::native::sft_softmax_stats::pack);}'
    after = cached_source()+'''\n}
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m) {
    m.def("pack",&at::native::sft_softmax_stats::pack);
    m.def("cached",&at::native::sft_softmax_stats::cached_pack);
}'''
    assert exported.count(before) == 1
    return exported.replace(before,after,1)


@lru_cache(maxsize=1)
def bind(torch,upstream,license_path,build_directory):
    assert torch.version.git_version == parent.TORCH_COMMIT
    source = render(Path(upstream).read_text(),Path(license_path).read_text())
    build = Path(build_directory)
    build.mkdir(parents=True,exist_ok=True)
    path = build/'native_softmax_stats.cu'
    if path.exists():assert path.read_text() == source
    else:path.write_text(source)
    from torch.utils.cpp_extension import load
    old = {name:os.environ.get(name) for name in ('MAX_JOBS','TORCH_CUDA_ARCH_LIST')}
    try:
        os.environ.update(MAX_JOBS='2',TORCH_CUDA_ARCH_LIST='8.9;12.0')
        return load(name='sft_native_softmax_stats',sources=[str(path.absolute())],
            build_directory=str(build.absolute()),extra_cuda_cflags=['-O3'],verbose=True)
    finally:
        for name,value in old.items():
            if value is None:os.environ.pop(name,None)
            else:os.environ[name] = value
