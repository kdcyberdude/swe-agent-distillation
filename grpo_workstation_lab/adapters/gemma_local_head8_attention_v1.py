"""Attention8 forward; local GQA2 backward batches eight query heads.

Global attention and other GQA ratios retain four heads. FP32 CPU accumulation,
tile/mask arithmetic and released-input ordering are unchanged. This component
candidate does not claim exact native attention derivatives or policy parity.
"""
import ast
import inspect
import textwrap
from torch.autograd.function import once_differentiable

import gemma_tiled_efficient_training_v8 as previous

NAME = 'gemma_local_head8_attention_v1'
TrainingMask, training_mask = previous.TrainingMask, previous.training_mask
QUERY_CHUNK = previous.QUERY_CHUNK
LOCAL_QUERY_HEAD_CHUNK = 8
FALLBACK_QUERY_HEAD_CHUNK = 4

_original_backward = inspect.unwrap(previous._ReleasedInputsBackward.backward)
_tree = ast.parse(textwrap.dedent(inspect.getsource(_original_backward)))
_tree.body[0].decorator_list = []
_tree.body[0].name = '_local_backward'
_head_refs = _insertions = 0
for node in ast.walk(_tree):
    if isinstance(node, ast.Name) and node.id == 'BACKWARD_QUERY_HEAD_CHUNK':
        node.id = 'head_chunk'
        _head_refs += 1
for index, node in enumerate(_tree.body[0].body):
    if isinstance(node, ast.Assign) and ast.unparse(node) == 'groups = query.shape[1] // key.shape[1]':
        _tree.body[0].body.insert(index + 1, ast.parse(
            'head_chunk = 8 if ctx.window is not None and groups == 2 else 4').body[0])
        _insertions += 1
        break
if (_head_refs, _insertions) != (3, 1):
    raise ValueError('Exact attention8 head-batch boundary changed')
_scope = dict(_original_backward.__globals__)
exec(compile(ast.fix_missing_locations(_tree), __file__, 'exec'), _scope)


class _LocalHead8Backward(previous._ReleasedInputsBackward):
    backward = staticmethod(once_differentiable(_scope['_local_backward']))


def tiled_attention_forward(module, query, key, value, attention_mask, dropout=0.0,
                            scaling=None, is_causal=None, position_bias=None, **kwargs):
    return _LocalHead8Backward.apply(query, key, value, module, attention_mask,
        dropout, scaling, is_causal, position_bias, kwargs), None


def register_training_backend():
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS
    ALL_ATTENTION_FUNCTIONS.register(NAME, tiled_attention_forward)
    ALL_MASK_ATTENTION_FUNCTIONS.register(NAME, training_mask)
    return NAME
