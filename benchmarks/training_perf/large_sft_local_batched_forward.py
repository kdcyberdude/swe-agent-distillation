"""Batch four local KV heads, retaining the admitted native warp softmax pack."""
import ast
import inspect
from types import SimpleNamespace

try:
    from . import large_sft_joined_pack256_attention as packed
    from . import large_sft_native_backward_kv_attention as current
    from . import large_sft_native_warp_pack as warp
    from . import large_sft_native_softmax_attention as native
except ImportError:
    import large_sft_joined_pack256_attention as packed
    import large_sft_native_backward_kv_attention as current
    import large_sft_native_warp_pack as warp
    import large_sft_native_softmax_attention as native

LENGTHS = current.LENGTHS
SEAMS = (
    ('            p = p.masked_fill_(~mask, -float("inf")).softmax(-1)\n',
     '            native_local = not backward and window == 1024 and 1024 <= nkeys <= 2048\n'
     '            if native_local:\n'
     '                high,low = _native_local_pack(p,start,length,key_start)\n'
     '            else:\n'
     '                p = p.masked_fill_(~mask, -float("inf")).softmax(-1)\n'),
    ('                high, low = pack(p.reshape(batch, groups * length, nkeys))\n',
     '                if not native_local:high, low = pack(p.reshape(batch, groups * length, nkeys))\n'))


def source():
    original = packed.source()
    changed = original
    for before,after in SEAMS:
        assert changed.count(before) == 1
        changed = changed.replace(before,after,1)
    inverse = changed
    for before,after in reversed(SEAMS):inverse = inverse.replace(after,before,1)
    assert inverse == original
    node = next(n for n in ast.parse(changed).body if isinstance(n,ast.FunctionDef) and n.name == '_compute')
    return ast.get_source_segment(changed,node)


def create(torch,*,enabled=False):
    assert enabled is True
    core = current.create(torch,enabled=True)
    operation = inspect.getclosurevars(packed.create(torch,enabled=True).vjp).globals['_compute']
    artifacts = native.ARTIFACTS
    backend = warp.bind(torch,str(artifacts/'research_sources/SoftMax.cu'),
        str(artifacts/'research_sources/pytorch-LICENSE'),str(artifacts/'native_warp_build_v1'))
    def probability(logits,start,length,key_start):
        high,low,_ = backend.warp_pack(logits,start,length,key_start,1024,False)
        batch,groups,_,keys = logits.shape
        return high.reshape(batch,groups*length,keys),low.reshape(batch,groups*length,keys)
    namespace = {**operation.__globals__,'_native_local_pack':probability}
    exec(compile(source(),__file__+':local_compute','exec'),namespace)
    compute = namespace['_compute']
    empty_fill = operation.__globals__['_empty_fill']
    original = core.forward
    def forward(q,k,v,window):
        if window != 1024:return original(q,k,v,window)
        core.validate(q,k,v,window=window)
        with empty_fill(torch,core.flags),torch.no_grad():
            return compute(torch,q,k,v,window)
    core.forward = forward
    core.candidate_arithmetic += '; local forward KVbatch4 bmm at original query1024 with unchanged native warp softmax/dualpack; native VJP unchanged'
    return SimpleNamespace(**vars(core))
