"""NEW BF16 E2B body with FP32 shared-KV reduction and nativeV3 head.

An outer arithmetic_context must span scoring, loss, backward and checkpoint
replay. Source preparation does not admit a model/runtime/GRPO cycle.
"""
from contextlib import contextmanager

import e2b_grpo_native_v3 as _native
import e2b_attention_candidate_v2_integration as _attention

ARITHMETIC = 'default_BF16_body_FP32_attention_sharedKV_reduction_FP32_head_stable_selected_VJP_v2'
make_policy = _native.make_policy
objective = _native.objective
PRECISION_FLAGS = _native.PRECISION_FLAGS


def require_arithmetic_context(incoming=None):
    from transformers.models.gemma4 import modeling_gemma4 as gemma
    if _native.torch.backends.cuda.matmul.allow_tf32:
        raise ValueError('FP32 attention requires TF32 disabled throughout execution')
    if _attention._active_calls is None or gemma.eager_attention_forward is not _attention.attention_forward:
        raise ValueError('Outer FP32 attention context must span backward/checkpoint replay')
    return incoming


@contextmanager
def arithmetic_context():
    if _native.torch.backends.cuda.matmul.allow_tf32:
        raise ValueError('FP32 attention context rejects TF32 enabled')
    with _attention.installed_attention() as calls:
        require_arithmetic_context()
        yield calls
        require_arithmetic_context()


def guarded(result):
    # The first loss/score gradient must check lifetime before checkpoint replay.
    if result.requires_grad:
        result.register_hook(require_arithmetic_context)
    return result


def score_selected_actions(policy, segment, *, chunk_size=128):
    require_arithmetic_context()
    return guarded(_native.score_selected_actions(policy, segment, chunk_size=chunk_size))


def segment_loss(policy, segment, advantage, *, compaction_action_count,
                 compaction_count, chunk_size=128):
    require_arithmetic_context()
    return guarded(_native.segment_loss(policy, segment, advantage,
        compaction_action_count=compaction_action_count,
        compaction_count=compaction_count, chunk_size=chunk_size))
