"""Default-off SM89 attention candidate; inherited backward is unchanged."""
from functools import lru_cache
import os
from pathlib import Path

import torch
from window_attention import WindowPackedAV, packed, validate


@lru_cache(maxsize=1)
def extension():
    os.environ.setdefault("CUDA_HOME", "/usr/local/cuda-13")
    os.environ.setdefault("MAX_JOBS", "1")
    if os.environ.get("TORCH_CUDA_ARCH_LIST", "8.9") != "8.9":
        raise RuntimeError("Compile this candidate for SM89 only")
    os.environ["TORCH_CUDA_ARCH_LIST"] = "8.9"
    from torch.utils.cpp_extension import load
    return load(name="e2b_av_softmax_pack_fusion_resume_20261009_v1",
                sources=[str(Path(__file__).with_suffix(".cu"))],
                extra_cuda_cflags=["-O3", "-lineinfo"], extra_cflags=["-O2"], verbose=False)


class WindowFusedSoftmaxPackAV(WindowPackedAV):
    @staticmethod
    def forward(ctx, query, key, value, mask):
        tokens = query.shape[-2]
        if not 7168 < tokens <= 8192:
            raise ValueError("This candidate requires the retained 7–8k attention contract")
        ctx.packed_vjp = True
        ctx.packed_dp = True
        ctx.packed_av = True
        scores, unused_values, packed_mask, tail = packed(query, key, value, mask, 577)
        probability32, av_probability, av_values = extension().forward_av(
            scores.contiguous(), packed_mask.contiguous(), value, tokens)
        output = torch.matmul(av_probability, av_values)
        output = output.reshape(1, 8, tokens + tail, 256)[:, :, :tokens]
        ctx.save_for_backward(query, key, value, probability32)
        return output.transpose(1, 2).contiguous()


def attention_fused_softmax_pack_av_4090(module, query, key, value, attention_mask,
                                       *, scaling, dropout=0., softcap=None, **kwargs):
    if not module.is_sliding or torch.cuda.get_device_capability(query.device) != (8, 9):
        from fused_softmax import attention_recompute
        return attention_recompute(module, query, key, value, attention_mask,
                                   scaling=scaling, dropout=dropout, softcap=softcap, **kwargs)
    validate(module, query, key, value, attention_mask, scaling, dropout, softcap)
    return WindowFusedSoftmaxPackAV.apply(query, key, value, attention_mask), None
