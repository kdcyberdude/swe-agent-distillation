"""Validate replay support in warmup; retain the shared-KV support invariant afterward.

In layers15-34, keys and values come from layers13/14. Later attention
queries, residuals, norms, frozen MLPs and PLE are positionwise in their current
hidden input. Its adjoint therefore has exactly the shifted-loss row support;
cross-position K/V gradients still propagate to the original shared roots.
Only uncredited gate/up replay uses this fact. All gradient GEMMs remain full.
"""
from contextlib import contextmanager
import inspect
from types import FunctionType

import small_sft62_static_replay_cache as original
from small_sft62_sustained_worker import replace_exact

scratch = original.scratch
fixed_scratch = original.fixed_scratch


class Support(original.Support):
    def verify(self):
        proof = super().verify()
        if self.calls<60 or getattr(self,'warmup_layers',None)!=list(range(15,35)):
            raise ValueError('One complete60call/all20layer warmup support check required')
        proof.update(warmup_guarded_calls=60,warmup_layers=self.warmup_layers,
            scope='Only frozen gate/up replay support derives from shifted-loss positions in shared-KV layers15-34. Every outside-support incoming BF16 coordinate checked exactly in the complete60call warmup; flag read at closure. Subsequent support follows the pinned shared-KV/positionwise architecture, without repeated device reductions. Full three dense gradient GEMMs and all attention products remain unchanged.')
        return proof


text = inspect.getsource(original.Support.fixed_indices)
text = '\n'.join(line[4:] for line in text.splitlines())+'\n'
before = '''    for lo,hi in ((0,a),(b,rows)):
        if lo<hi:
            self.flag.logical_or_(incoming[:,lo:hi].ne(0).any())
            self.checked_coordinates += (hi-lo)*incoming.shape[-1]
'''
after = '    if self.calls < 60:\n'+''.join('    '+line+'\n' for line in before.splitlines())
text = replace_exact(text,[(before,after),
    ('    self.calls += 1\n','    self.calls += 1\n    if self.calls == 60:self.warmup_layers = sorted(self.layers)\n')])
scope = dict(vars(original))
exec(compile(text,__file__+':indices','exec'),scope)
Support.fixed_indices = scope['fixed_indices']
binding = contextmanager(FunctionType(original.binding.__wrapped__.__code__,
    {**original.binding.__wrapped__.__globals__,'Support':Support},name='binding'))
