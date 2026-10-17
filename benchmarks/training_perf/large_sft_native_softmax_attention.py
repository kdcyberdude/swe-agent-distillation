"""Native global forward with large-row mask/softmax/pack fusion only.

All GEMMs, small-row/local forward and current backward remain unchanged.
Full forward byte identity is required before a model pilot.
"""
from pathlib import Path
from types import FunctionType,ModuleType

try:
    from . import large_sft_native_pack_forward as parent
    from . import large_sft_native_softmax_pack as fused
    from . import large_sft_fused_local_vjp as current
except ImportError:
    import large_sft_native_pack_forward as parent
    import large_sft_native_softmax_pack as fused
    import large_sft_fused_local_vjp as current

LENGTHS = current.LENGTHS
ARTIFACTS = Path(__file__).parent.parent/'results/training_perf/large_sft_mfu40_20261015'
SEAMS = (
    ('        qi = torch.arange(start,end,device=q.device)[:,None]\n',
     '        if phase == "forward" and _admit(window,nkeys):\n'
     '            return logits,groupq,groupk\n'
     '        qi = torch.arange(start,end,device=q.device)[:,None]\n'),
    ('                part = dual(p.reshape(groups*length,nkeys),gv,"forward").reshape(groups,length,dim)\n',
     '                if _admit(window,nkeys):\n'
     '                    high,low = _native_softmax_pack(p,start,length)\n'
     '                    part = (mm(high.reshape(groups*length,nkeys),gv,"forward")+mm(low.reshape(groups*length,nkeys),gv,"forward")).reshape(groups,length,dim)\n'
     '                    del high,low\n'
     '                else:\n'
     '                    part = dual(p.reshape(groups*length,nkeys),gv,"forward").reshape(groups,length,dim)\n'))


def admitted(window,keys):
    return window is None and 12288 <= keys <= 32768 and keys%4 == 0


def transform(original):
    source = parent.transform(original)
    changed = source
    for before,after in SEAMS:
        assert changed.count(before) == 1
        changed = changed.replace(before,after,1)
    inverse = changed
    for before,after in reversed(SEAMS):inverse = inverse.replace(after,before,1)
    assert inverse == source
    return changed


def create(torch,*,enabled=False):
    assert enabled is True
    backend = fused.bind(torch,str(ARTIFACTS/'research_sources/SoftMax.cu'),
        str(ARTIFACTS/'research_sources/pytorch-LICENSE'),str(ARTIFACTS/'native_softmax_build_v2'))
    ledger = dict(calls=0,elements=0,native_GEMM_shapes_and_orders_preserved=True)
    def pack(logits,start,length):
        high,low,_ = backend.pack(logits,start,length,False)
        ledger['calls'] += 1;ledger['elements'] += logits.numel()
        return high,low
    def module(name):
        value = ModuleType(name)
        value.__dict__.update(_admit=admitted,_native_softmax_pack=pack)
        return value
    factory = FunctionType(parent.create.__code__,{**vars(parent),'transform':transform,'ModuleType':module},'create')
    factory.__kwdefaults__ = parent.create.__kwdefaults__
    forward = factory(torch,enabled=True)
    core = current.create(torch,enabled=True)
    core.forward = forward.forward
    core.native_forward_ledger = forward.ledger
    core.softmax_pack_ledger = ledger
    core.candidate_arithmetic += '; native1024threadILP4 global mask/softmax/pack fusion, unchangedFP32tree/exp/division andallGEMMs; local/smallrow fallback unchanged'
    return core
