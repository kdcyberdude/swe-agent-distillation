"""Native BF16/FP32 global forward with a1024-query plane; same VJPs."""
import inspect

try:
    from . import large_sft_fused_local_vjp as local
    from . import large_sft_native_pack_forward as native
except ImportError:
    import large_sft_fused_local_vjp as local
    import large_sft_native_pack_forward as native

LENGTHS=local.LENGTHS
BEFORE='    chunk = 256 if window is None else 1024\n'
AFTER='    chunk = 1024 if window is None else 1024\n'


def transform(source):
    source=native.transform(source)
    assert source.count(BEFORE)==1 and AFTER not in source
    changed=source.replace(BEFORE,AFTER,1)
    assert changed.replace(AFTER,BEFORE,1)==source
    return changed


def create(torch,*,enabled=False):
    if enabled is not True:raise ValueError('Explicit nativeglobal1024-forward admission required')
    core=local.create(torch,enabled=True)
    source=inspect.getsource(native.create);namespace={**vars(native),'transform':transform}
    exec(compile(source,__file__+':native_forward_factory','exec'),namespace)
    wider=namespace['create'](torch,enabled=True);original=core.forward
    core.forward=lambda q,k,v,w:(wider.forward if w is None else original)(q,k,v,w)
    core.candidate_arithmetic='NativeBF16mm/FP32score-softmax/dualBF16probabilityforward; globalqueryplane256->1024 changes GEMMgeometry/softmaxzero-tail reduction. Native localforward andsamequalifiedVJPs. Freshbyte/numerical/trainingchecks required.'
    return core
