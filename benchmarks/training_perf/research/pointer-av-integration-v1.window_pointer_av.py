"""Frozen SM89 pointer-array AV primitive; no runtime compilation."""
from functools import lru_cache
import hashlib
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import torch


@lru_cache(maxsize=1)
def extension():
    path = Path(__file__).parent / "research/pointer-av-binaries-v2/e2b_pointer_av_research_v1.so"
    if hashlib.sha256(path.read_bytes()).hexdigest() != "9bee0106724b0b4c739b97e08d2b10a492c33c9143e2c0ffd1cdf2f9c96d0bcb":
        raise ValueError("Frozen pointer AV binary changed")
    spec = spec_from_file_location("e2b_pointer_av_research_v1", str(path))
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@torch.library.custom_op("gpu_setup::pointer_av", mutates_args=())
def pointer_av(probability32: torch.Tensor, value: torch.Tensor, tokens: int) -> torch.Tensor:
    return extension().forward(probability32, value, tokens)
