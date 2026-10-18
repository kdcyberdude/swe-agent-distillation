"""Current R12288/selective cache with storage-only wide-MLP scratch changes."""
from contextlib import contextmanager
from types import FunctionType,SimpleNamespace
try:
    from . import small_sft_selective_schedule as current
    from . import small_sft_compressed_mlp_scratch as scratch
except ImportError:
    import small_sft_selective_schedule as current
    import small_sft_compressed_mlp_scratch as scratch


def configure_math(module,torch,cache):
    native = module.input_vjp
    original = SimpleNamespace(input_vjp=native,product=module.product,gate=module.gate)
    def vjp(t,x,incoming,wg,wu,wd):
        if wg.shape[0]!=12288:return native(t,x,incoming,wg,wu,wd)
        import small_sft_compressed_mlp_scratch_binding as owner
        if owner._active is None:raise RuntimeError('Owned compressed MLP storage required')
        arena,state = owner._active
        capacity = 8192 if t.cuda.get_device_capability()[0]==8 else 16384
        weights = (wg,wu,wd)
        actual = scratch.input_vjp(t,original,x,incoming,weights,arena=arena,capacity=capacity)
        state['MLP_capacity'] = capacity
        state['MLP_calls'] += 1
        state['MLP_rows'] += x.shape[1]
        if cache.verifier is not None:
            mlp = SimpleNamespace(**{name:SimpleNamespace(weight=weight) for name,weight in
                                  zip(('gate_proj','up_proj','down_proj'),weights)})
            cache.verifier(mlp,x,incoming,actual,original)
        return actual
    module.input_vjp = vjp
    return module


def build():
    parent = current.build()
    parent._configure_math = configure_math
    return parent


binding = contextmanager(FunctionType(current.binding.__wrapped__.__code__,
                                     {**vars(current),'build':build}))
