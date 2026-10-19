"""Single-product token frame with unused persistent low planes removed."""
from types import SimpleNamespace

try:
    from . import large_sft_single_bf16_token_frame as single_frame
    from . import large_sft_single_bf16_high_PDS as high
except ImportError:
    import large_sft_single_bf16_token_frame as single_frame
    import large_sft_single_bf16_high_PDS as high

parent=single_frame.parent
single=single_frame.single
global_layer=parent.global_layer
_persistent=SimpleNamespace(**{**vars(global_layer.persistent),'kernel':high})
_scope={**single_frame._scope,'persistent':_persistent}
exec(compile(single_frame.source(),__file__+':same_token_frame_high_PDS_backend','exec'),_scope)
_provider=_scope['provider']


def provider(layer,torch,total,device):
    _,frame=_provider(layer,torch,total,device)
    # A dual-product control must never read the aliased low planes. Full
    # controls use the independently screened standalone single operation.
    return single.create(torch,enabled=True),frame
