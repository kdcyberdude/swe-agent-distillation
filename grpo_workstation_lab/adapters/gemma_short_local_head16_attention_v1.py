"""Short local GQA2 outer head16 VJP; original inner8 kernels and V8 fallbacks."""
import ast
import copy
from torch.autograd.function import once_differentiable

import gemma_short_local_head8_attention_v1 as head8

NAME = 'gemma_short_local_head16_attention_v1'
TrainingMask, training_mask = head8.TrainingMask, head8.training_mask
require_common_determinism, eligible = head8.require_common_determinism, head8.eligible

_tree = copy.deepcopy(head8.local._tree)
_tree.body[0].name = '_short_head16_backward'
_changes = 0
for node in ast.walk(_tree):
    if (isinstance(node, ast.Assign) and ast.unparse(node) ==
            'head_chunk = 8 if ctx.window is not None and groups == 2 else 4'):
        node.value.body.value = 16
        _changes += 1
if _changes != 1:
    raise ValueError('Exact inherited local head8 outer VJP boundary changed')
_scope = dict(head8.local._scope)
exec(compile(ast.fix_missing_locations(_tree), __file__, 'exec'), _scope)


class _GuardedLocalHead16Backward(head8.local._LocalHead8Backward):
    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        require_common_determinism()
        return _scope['_short_head16_backward'](ctx, grad_output)


def tiled_attention_forward(module, query, key, value, attention_mask, dropout=0.0,
                            scaling=None, is_causal=None, position_bias=None, **kwargs):
    if eligible(module, query, key):
        require_common_determinism()
        return _GuardedLocalHead16Backward.apply(query, key, value, module, attention_mask,
            dropout, scaling, is_causal, position_bias, kwargs), None
    return head8.baseline.tiled_attention_forward(module, query, key, value, attention_mask,
        dropout=dropout, scaling=scaling, is_causal=is_causal, position_bias=position_bias, **kwargs)
