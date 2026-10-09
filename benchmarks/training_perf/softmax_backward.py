"""Load the source-pinned experimental CUDA softmax backward extension."""
from functools import lru_cache
import os
from pathlib import Path


@lru_cache(maxsize=1)
def extension():
    os.environ.setdefault("CUDA_HOME", "/usr/local/cuda-13")
    os.environ.setdefault("MAX_JOBS", "2")
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "8.9;12.0")
    from torch.utils.cpp_extension import load
    return load(name="e2b_softmax_backward", sources=[str(Path(__file__).with_suffix(".cu"))],
                extra_cuda_cflags=["-O3", "-lineinfo"], extra_cflags=["-O2"], verbose=False)
