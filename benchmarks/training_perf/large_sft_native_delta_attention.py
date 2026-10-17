"""Native packing fusions plus native-tree delta in large global VJP planes."""
import ast
import inspect

try:
    from . import large_sft_native_pack_fusion_attention as forward
    from . import large_sft_native_delta as delta
    from . import large_sft_joined_pack256_attention as packed
except ImportError:
    import large_sft_native_pack_fusion_attention as forward
    import large_sft_native_delta as delta
    import large_sft_joined_pack256_attention as packed

LENGTHS = forward.LENGTHS
BEFORE = '            delta = (p * dp).sum(-1, keepdim=True)'
AFTER = '            delta = _native_delta(p,dp) if window is None and nkeys >= 12288 else (p * dp).sum(-1, keepdim=True)'


def source():
    whole = packed.source()
    node = next(n for n in ast.parse(whole).body if isinstance(n,ast.FunctionDef) and n.name == '_compute')
    original = ast.get_source_segment(whole,node)
    assert original.count(BEFORE) == 1
    changed = original.replace(BEFORE,AFTER,1)
    assert changed.replace(AFTER,BEFORE,1) == original
    return changed


def compute(torch,core):
    original = inspect.getclosurevars(core.vjp).globals['_compute']
    backend = delta.bind(torch,str(forward.parent.ARTIFACTS/'native_delta_build_v2'))
    stats = dict(delta_calls=0,elements=0,small_planes_native=True)
    def operation(p,dp):
        result = backend.delta(p,dp)
        stats['delta_calls'] += 1;stats['elements'] += p.numel()
        return result
    namespace = {**original.__globals__,'_native_delta':operation}
    exec(compile(source(),__file__+':compute','exec'),namespace)
    return namespace['_compute'],stats,original.__globals__['_empty_fill']


def create(torch,*,enabled=False):
    assert enabled is True
    core = forward.create(torch,enabled=True)
    operation,stats,empty_fill = compute(torch,packed.create(torch,enabled=True))
    original_vjp = core.vjp
    def vjp(q,k,v,incoming,window):
        if window is not None:return original_vjp(q,k,v,incoming,window)
        core.validate(q,k,v,incoming,window=window)
        with empty_fill(torch,core.flags),torch.no_grad():
            return operation(torch,q,k,v,None,incoming)
    core.vjp = vjp
    core.native_delta_stats = stats
    core.candidate_arithmetic += '; large-global P*dP product fused into unchangednative delta reduction, otherglobalVJPcontractions/order unchanged'
    return core
