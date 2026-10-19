"""Install operation-screened native q5 segmentation inside the PP6 worker."""
from functools import wraps

import torch
from vllm.v1.attention.backends import triton_attn

from inference_31b_mtp4_lanes12 import TwelveLaneWitness
from inference_31b_query5_segments import build

NATIVE = triton_attn.unified_attention
CANDIDATE = build(NATIVE)
SELECTED = 0
SHAPES = set()


def eligible(kwargs):
    if (kwargs.get('max_seqlen_q') != 5 or tuple(kwargs.get('window_size',())) != (-1,-1)
            or kwargs.get('causal') is not True): return False
    q,k,v = (kwargs[x] for x in ('q','k','v'))
    return (len(kwargs['seqused_k']) == 1 and tuple(q.shape[1:]) == (32,512)
        and tuple(k.shape[1:]) == (32,4,512) and k.shape == v.shape
        and all(x.dtype == torch.bfloat16 for x in (q,k,v))
        and kwargs.get('q_descale') is None
        and kwargs.get('kv_quant_mode',triton_attn.KVQuantMode.NONE) == triton_attn.KVQuantMode.NONE)


@wraps(NATIVE)
def forward(**kwargs):
    global SELECTED
    if not eligible(kwargs): return NATIVE(**kwargs)
    segments = kwargs.get('num_par_softmax_segments')
    threshold = kwargs.get('seq_threshold_3D')
    buffers = [kwargs.get(name) for name in ('softmax_segm_output','softmax_segm_max','softmax_segm_expsum')]
    if (segments != 16 or threshold is None or threshold < 1
            or any(x is None or x.dtype != torch.float32 for x in buffers)
            or buffers[0].numel() < 5*32*16*512 or any(x.numel() < 5*32*16 for x in buffers[1:])):
        raise ValueError('Native five-query FP32 segment scratch is insufficient')
    SELECTED += 1
    SHAPES.add((tuple(kwargs['q'].shape),tuple(kwargs['k'].shape),tuple(buffers[0].shape)))
    return CANDIDATE(**kwargs)


triton_attn.unified_attention = forward


class AttentionMTP4Witness(TwelveLaneWitness):
    def gemma31b_attention_witness(self):
        return dict(rank=self.rank,installed=triton_attn.unified_attention is forward,
            native_delegate=forward.__wrapped__ is NATIVE,selected_host_launches=SELECTED,
            selected_shapes=sorted(SHAPES),kernel_bodies_unchanged=True,
            scope='Host launches include CUDA graph capture, not replay counts or accepted useful work. All q5 singleton contexts select the same kernel; no CPU-length guard that could freeze the wrong choice into a CUDA graph.')
