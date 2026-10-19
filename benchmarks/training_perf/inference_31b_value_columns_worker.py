"""Fixed four-column native2D attention in the screened paired CPU-feedback worker."""
from functools import wraps
import hashlib

from vllm.v1.attention.backends import triton_attn

from inference_31b_mtp4_lanes12_cpu_feedback import TwelveLaneCPUFeedbackWitness
from inference_31b_value_columns_pairs import build

NATIVE=triton_attn.unified_attention
CANDIDATE=build(NATIVE,4)
SHAPES=set()


@wraps(NATIVE)
def forward(**kwargs):
    router=CANDIDATE.value_columns_router;before=router.selected
    result=CANDIDATE(**kwargs)
    if router.selected>before:
        SHAPES.add((tuple(kwargs['q'].shape),tuple(kwargs['k'].shape),len(kwargs['seqused_k'])))
    return result


triton_attn.unified_attention=forward


class ColumnCPUFeedbackWitness(TwelveLaneCPUFeedbackWitness):
    def gemma31b_value_columns_witness(self):
        router=CANDIDATE.value_columns_router
        return dict(rank=self.rank,installed=triton_attn.unified_attention is forward,
            native_delegate=forward.__wrapped__ is NATIVE,value_parts=4,
            selected_host_launches=router.selected,kernel_fallback=router.fallback,
            host_fallback=CANDIDATE.native_fallback_calls,selected_shapes=sorted(SHAPES),
            candidate_kernel_source_sha256=hashlib.sha256(router.candidate.src.encode()).hexdigest(),
            compiled_kernels=list(router.compiled.values()),fixed_for_entire_engine=True,
            scope='Host launch counts include graph capture and are not replay counts or accepted useful work. Fixed installation avoids pretending a Python toggle changes previously captured CUDA graphs. Native2D QK/KV traversal/softmax stays; only disjoint V/output columns are partitioned.')
