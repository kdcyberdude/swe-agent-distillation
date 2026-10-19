"""Selective original-owner BF16/FP32 VJP GEMM dispatch on4090s.

Clone the native owner factory with one matrix-call substitution. All owner,
packing, dtype, shape, generation and lease checks remain. The original Function
object and forward stay installed; restore its backward at quiescence.
"""
from contextlib import contextmanager
import inspect

try:
    from . import large_sft_bf16_linear as mm
    from . import large_sft_run as base
except ImportError:
    import large_sft_bf16_linear as mm
    import large_sft_run as base

BEFORE = '            grad_input = grad_output.reshape(-1, weight.shape[0]).matmul(weight)\n'
AFTER = '            grad_input = _matmul(torch, grad_output.reshape(-1, weight.shape[0]), weight, ctx.spec)\n'


def selected(spec,rows):
    stem = spec['stem']
    return rows <= 1024 and (stem.endswith(('.mlp.gate_proj','.mlp.up_proj'))
        or (spec['layer'] % 6 == 5 and stem.endswith('.self_attn.q_proj')))


@contextmanager
def binding(policy,weights,*,rank,enabled=False):
    assert enabled is True
    stats = dict(rank=rank,fast_calls=0,native_calls=0,restored=False,
        input_dtype='original_BF16',accumulator_dtype='FP32',tile=[64,128,32])
    if rank not in (2,3,4):
        try:yield stats
        finally:stats['restored'] = True
        return
    module = policy.text_model.layers[-1].mlp.down_proj
    function = inspect.getclosurevars(module.forward).nonlocals['function']
    owner = weights.backend.owner
    assert inspect.getclosurevars(function.forward).nonlocals['owner'] is owner
    original = function.__dict__['backward']
    native = base.load(base.RESEARCH/'sft31-current-packed-frozen-owner-resume-20261009-owner-v1.py','bf16_vjp_owner')
    source = inspect.getsource(native.owner_function)
    assert inspect.getsource(original.__func__) in source and source.count(BEFORE) == 1
    changed = source.replace(BEFORE,AFTER,1)
    assert changed.replace(AFTER,BEFORE,1) == source
    def matmul(torch,incoming,weight,spec):
        if selected(spec,incoming.shape[0]):
            stats['fast_calls'] += 1
            return mm.matmul(torch,incoming,weight,None,tile=(64,128,32))
        stats['native_calls'] += 1
        return incoming.matmul(weight)
    namespace = {**vars(native),'_matmul':matmul}
    exec(compile(changed,__file__+':owner_factory','exec'),namespace)
    sibling = namespace['owner_function'](owner)
    replacement = sibling.__dict__['backward']
    assert inspect.getclosurevars(replacement.__func__).nonlocals['owner'] is owner
    function.backward = replacement
    try:yield stats
    finally:
        if weights.failed:
            stats['failed_binding_retained'] = True
        else:
            assert function.__dict__['backward'] is replacement
            function.backward = original
            stats['restored'] = True
