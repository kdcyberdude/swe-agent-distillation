"""Operation-only global attention with one BF16 probability/dS product.

Keep native FP32 scores, softmax, delta, masks, query256 order and FP32 KV
accumulation. Omit the residual-BF16 product for global PV/dQ/dK/dV only.
This changes represented arithmetic and requires fresh fixed FP64/quality gates.
"""
try:
    from . import large_sft_native_backward_kv_attention as current
    from . import large_sft_fused_local_vjp as native
except ImportError:
    import large_sft_native_backward_kv_attention as current
    import large_sft_fused_local_vjp as native

LENGTHS=current.LENGTHS
BEFORE='    def product(high, low, value):\n'
AFTER=BEFORE+'        if window is None:return mm(high,value)\n'


def source():
    original=current.source();assert original.count(BEFORE)==1 and AFTER not in original
    changed=original.replace(BEFORE,AFTER,1)
    assert changed.replace(AFTER,BEFORE,1)==original
    return changed


def _create(torch,single):
    core=native.create(torch,enabled=True)
    raw=current.packing.parent.packed.create(torch,enabled=True)
    operation,stats,empty_fill=current.compute(torch,raw)
    if single:
        namespace=dict(operation.__globals__)
        exec(compile(source(),__file__+':global_high_part_only','exec'),namespace)
        operation=namespace['_compute']
    original_forward,original_vjp=core.forward,core.vjp
    def forward(q,k,v,window):
        if window is not None:return original_forward(q,k,v,window)
        core.validate(q,k,v,window=window)
        with empty_fill(torch,core.flags),torch.no_grad():return operation(torch,q,k,v,None)
    def vjp(q,k,v,incoming,window):
        if window is not None:return original_vjp(q,k,v,incoming,window)
        core.validate(q,k,v,incoming,window=window)
        with empty_fill(torch,core.flags),torch.no_grad():return operation(torch,q,k,v,None,incoming)
    core.forward,core.vjp=forward,vjp
    core.global_product_stats=stats
    core.candidate_arithmetic='Native FP32 global scores/softmax/delta and query256/FP32KV accumulation; '+('single BF16 high-part PV/dQ/dK/dV products' if single else 'current dual BF16 products')+'; local forward/VJP unchanged'
    return core


def create(torch,*,enabled=False):
    if enabled is not True:raise ValueError('Explicit single-BF16 operation admission required')
    return _create(torch,True)


def create_control(torch):return _create(torch,False)
