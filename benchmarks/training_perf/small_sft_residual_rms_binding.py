"""Reversible SM89 decoder residual/RMS fusion, preserving the root fan-out."""
from contextlib import contextmanager
import inspect
import textwrap

import small_sft_residual_rms as candidate


EDITS = [
    ('    residual = hidden_states\n\n    hidden_states = self.input_layernorm(hidden_states)',
     '''    if self.enable_moe_block or self.hidden_size != 1536 or not self.hidden_size_per_layer_input:
        raise ValueError('Fixed non-MoE D1536 PLE decoder required')
    if self.layer_idx == 0:
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
    else:
        hidden_states, residual = _residual_pre(self.input_layernorm, hidden_states, 'attention')'''),
    ('    hidden_states = self.post_attention_layernorm(hidden_states)\n    hidden_states = residual + hidden_states',
     "    hidden_states = _residual_post(self.post_attention_layernorm, hidden_states, residual, 'attention')"),
    ('    residual = hidden_states\n    hidden_states = self.pre_feedforward_layernorm(hidden_states)',
     "    hidden_states, residual = _residual_pre(self.pre_feedforward_layernorm, hidden_states, 'MLP')"),
    ('    hidden_states = self.post_feedforward_layernorm(hidden_states)\n    hidden_states = residual + hidden_states',
     "    hidden_states = _residual_post(self.post_feedforward_layernorm, hidden_states, residual, 'MLP')"),
    ('        hidden_states = self.post_per_layer_input_norm(hidden_states)\n        hidden_states = residual + hidden_states',
     "        hidden_states = _residual_post(self.post_per_layer_input_norm, hidden_states, residual, 'PLE')"),
]


def rewrite(source):
    changed = source
    for before,after in EDITS:
        assert changed.count(before)==1,before
        changed = changed.replace(before,after,1)
    inverse = changed
    for before,after in reversed(EDITS):inverse = inverse.replace(after,before,1)
    assert inverse==source
    return changed


@contextmanager
def binding(torch,gemma,*,rank):
    assert rank in range(6)
    state = dict(rank=rank,enabled=rank in (2,3,4),pre={},post={},root_pre_attention_fused=False)
    if not state['enabled']:
        yield state
        state['restored'] = True
        return
    operation = candidate.create(torch,enabled=True)
    def pre(module,x,role):
        assert module.eps==1e-6
        state['pre'][role] = state['pre'].get(role,0)+1
        return operation(x,module.weight)
    def post(module,x,residual,role):
        assert module.eps==1e-6
        state['post'][role] = state['post'].get(role,0)+1
        return operation(x,module.weight,residual=residual)
    original = gemma.Gemma4TextDecoderLayer.forward
    scope = dict(original.__globals__,_residual_pre=pre,_residual_post=post)
    exec(compile(rewrite(textwrap.dedent(inspect.getsource(original))),__file__+':decoder','exec'),scope)
    replacement = scope['forward']
    gemma.Gemma4TextDecoderLayer.forward = replacement
    try:
        yield state
    finally:
        assert gemma.Gemma4TextDecoderLayer.forward is replacement
        gemma.Gemma4TextDecoderLayer.forward = original
        state['restored'] = True
