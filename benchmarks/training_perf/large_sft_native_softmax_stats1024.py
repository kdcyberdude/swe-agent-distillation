"""Same cached probability expression at the original1024-thread row width."""
from functools import lru_cache
import os
from pathlib import Path

try:
    from . import large_sft_native_softmax_stats as parent
except ImportError:
    import large_sft_native_softmax_stats as parent


def render(upstream,license_text):
    source = parent.render(upstream,license_text)
    before,after = 'cached<<<rows,256,0,','cached<<<rows,1024,0,'
    assert source.count(before) == 1
    changed = source.replace(before,after,1)
    assert changed.replace(after,before,1) == source
    return changed.replace('sft_softmax_stats','sft_softmax_stats1024')


@lru_cache(maxsize=1)
def bind(torch,upstream,license_path,build_directory):
    assert torch.version.git_version == parent.parent.TORCH_COMMIT
    source = render(Path(upstream).read_text(),Path(license_path).read_text())
    build = Path(build_directory)
    build.mkdir(parents=True,exist_ok=True)
    path = build/'native_softmax_stats1024.cu'
    if path.exists():assert path.read_text() == source
    else:path.write_text(source)
    from torch.utils.cpp_extension import load
    old = {name:os.environ.get(name) for name in ('MAX_JOBS','TORCH_CUDA_ARCH_LIST')}
    try:
        os.environ.update(MAX_JOBS='2',TORCH_CUDA_ARCH_LIST='8.9;12.0')
        return load(name='sft_native_softmax_stats1024',sources=[str(path.absolute())],
            build_directory=str(build.absolute()),extra_cuda_cflags=['-O3'],verbose=True)
    finally:
        for name,value in old.items():
            if value is None:os.environ.pop(name,None)
            else:os.environ[name] = value
