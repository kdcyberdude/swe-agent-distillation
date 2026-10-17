"""Test padded per-head storage without changing natural-token attention.

Each head stays contiguous; only its leading offset uses32768-token spacing.
This is a feasibility check for later virtual-memory paging without a gather
scratch buffer. Ordinary Torch storage is used here; no VMM or paging claim.
"""
import inspect
import textwrap
from types import FunctionType,SimpleNamespace

try:
    from . import large_sft_single_bf16_high_frame as high
except ImportError:
    import large_sft_single_bf16_high_frame as high

parent=high.parent
single=high.single
global_layer=high.global_layer
PAD=32768
original=global_layer.attention.Frame


def padded_KV(torch,total,device):
    assert 0<total<=PAD
    return tuple(torch.full((1,4,PAD,512),float('nan'),device=device,dtype=torch.bfloat16)[:,:,:total]
        for _ in range(2))


BEFORE="""    shape=(1,4,total,512)
    self.k=torch.full(shape,float('nan'),device=device,dtype=torch.bfloat16)
    self.v=torch.full_like(self.k,float('nan'))
"""
AFTER='    self.k,self.v=_padded_KV(torch,total,device)\n'


def source():
    original_source=textwrap.dedent(inspect.getsource(original.__init__))
    assert original_source.count(BEFORE)==1
    changed=original_source.replace(BEFORE,AFTER,1)
    assert changed.replace(AFTER,BEFORE,1)==original_source
    return changed


_scope={**original.__init__.__globals__,'_padded_KV':padded_KV}
exec(compile(source(),__file__+':padded_head_leading_stride','exec'),_scope)


class Frame(original):
    __init__=_scope['__init__']


_attention=SimpleNamespace(**{**vars(global_layer.attention),'Frame':Frame})
_provider=FunctionType(high._provider.__code__,{**high._provider.__globals__,'attention':_attention},'provider')


def provider(layer,torch,total,device):
    _,frame=_provider(layer,torch,total,device)
    return single.create(torch,enabled=True),frame
