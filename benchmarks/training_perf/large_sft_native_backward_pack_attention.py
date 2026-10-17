"""Reuse exact native softmax/packing in large global backward planes."""
from types import FunctionType

try:
    from . import large_sft_native_delta_attention as parent
    from . import large_sft_native_warp_pack as warp
except ImportError:
    import large_sft_native_delta_attention as parent
    import large_sft_native_warp_pack as warp

LENGTHS = parent.LENGTHS
SEAMS = (
    ('            p = p.masked_fill_(~mask, -float("inf")).softmax(-1)',
     '            fused_probability = window is None and 12288 <= nkeys <= 32768 and nkeys % 4 == 0\n'
     '            if fused_probability:\n'
     '                ph,pl,p = _native_probability(p,start,length)\n'
     '            else:\n'
     '                p = p.masked_fill_(~mask, -float("inf")).softmax(-1)'),
    ('            ph, pl = pack(p)',
     '            if not fused_probability:ph, pl = pack(p)'))


def source():
    original = parent.source()
    changed = original
    for before,after in SEAMS:
        assert changed.count(before) == 1
        changed = changed.replace(before,after,1)
    inverse = changed
    for before,after in reversed(SEAMS):inverse = inverse.replace(after,before,1)
    assert inverse == original
    return changed


def compute(torch,core):
    original,stats,empty_fill = parent.compute(torch,core)
    artifacts = parent.forward.parent.ARTIFACTS
    backend = warp.bind(torch,str(artifacts/'research_sources/SoftMax.cu'),
        str(artifacts/'research_sources/pytorch-LICENSE'),str(artifacts/'native_warp_build_v1'))
    stats['backward_softmax_pack_calls'] = 0
    def probability(logits,start,length):
        stats['backward_softmax_pack_calls'] += 1
        return backend.pack(logits,start,length,True)
    namespace = {**original.__globals__,'_native_probability':probability}
    exec(compile(source(),__file__+':compute','exec'),namespace)
    return namespace['_compute'],stats,empty_fill


def create(torch,*,enabled=False):
    factory = FunctionType(parent.create.__code__,{**vars(parent),'compute':compute},'create')
    factory.__kwdefaults__ = parent.create.__kwdefaults__
    core = factory(torch,enabled=enabled)
    core.candidate_arithmetic += '; same native softmax tree outputs FP32P and bothBF16parts together in large alignedglobalVJPplanes'
    return core
