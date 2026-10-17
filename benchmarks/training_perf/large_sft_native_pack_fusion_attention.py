"""Native local/large-global mask-softmax-packing fusions, same current VJPs."""
from types import FunctionType,SimpleNamespace

try:
    from . import large_sft_native_softmax_attention as parent
    from . import large_sft_native_warp_pack as warp
except ImportError:
    import large_sft_native_softmax_attention as parent
    import large_sft_native_warp_pack as warp

LENGTHS = parent.LENGTHS


def admitted(window,keys):
    return parent.admitted(window,keys) or (window == 1024 and 1024 <= keys <= 2048)


def create(torch,*,enabled=False):
    assert enabled is True
    def bind(_torch,upstream,license_path,ignored):
        backend = warp.bind(_torch,upstream,license_path,str(parent.ARTIFACTS/'native_warp_build_v1'))
        def pack(logits,start,length,debug):
            if logits.shape[0] == 2:
                return backend.warp_pack(logits,start,length,max(0,start-1023),1024,debug)
            assert logits.shape[0] == 8
            return backend.pack(logits,start,length,debug)
        return SimpleNamespace(pack=pack)
    factory = FunctionType(parent.create.__code__,{**vars(parent),'admitted':admitted,
        'fused':SimpleNamespace(bind=bind)},'create')
    factory.__kwdefaults__ = parent.create.__kwdefaults__
    core = factory(torch,enabled=True)
    before = '; native1024threadILP4 global mask/softmax/pack fusion, unchangedFP32tree/exp/division andallGEMMs; local/smallrow fallback unchanged'
    assert core.candidate_arithmetic.count(before) == 1
    core.candidate_arithmetic = core.candidate_arithmetic.replace(before,
        '; nativewarp local and1024threadILP4 large-global mask/softmax/dualpack fusions; originalFP32trees/exp/division andallGEMMs, currentVJPs unchanged',1)
    return core
