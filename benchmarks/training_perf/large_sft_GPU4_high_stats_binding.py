"""GPU4-only static-KV composition foundation; no model launch or admission."""
from contextlib import contextmanager
from types import FunctionType,SimpleNamespace
try:
    from . import large_sft_static_KV_frame as static
    from . import large_sft_shared_mixed_stage as mixed
    from . import large_sft_fresh_GPU4_high_stats_frame as operation
except ImportError:
    import large_sft_static_KV_frame as static
    import large_sft_shared_mixed_stage as mixed
    import large_sft_fresh_GPU4_high_stats_frame as operation
assert static.high is operation.parent
high=SimpleNamespace(**{**vars(static.high),'_provider':operation._provider})
static_provider=FunctionType(static.provider.__code__,{**static.provider.__globals__,'high':high},'provider')
BOUND=False


def provider(layer,torch,total,device):
    assert layer.index in (41,47) and device.index==torch.cuda.current_device()==4
    core,frame=static_provider(layer,torch,total,device)
    assert frame.alias_site is layer.alias_site and frame.alias_document==layer.alias_document
    namespace={**frame.backward_operation.__globals__,'_accumulate':operation.pending.accumulate}
    exec(compile(operation.pending.source(),__file__+':same_pending_math_static_aliases','exec'),namespace)
    frame.backward_operation=namespace['_compute']
    return core,frame


@contextmanager
def binding(rank):
    global BOUND
    assert rank in range(6) and not BOUND
    proof=dict(rank=rank,enabled=rank==4,created=[],restored=False,failed=True,model_integration_admitted=False)
    if rank!=4:
        try:yield proof;proof['failed']=False
        finally:proof['restored']=True
        return
    BOUND=True
    original=static.provider;reset=mixed.global_stage._global.provider
    def selected(layer,torch,total,device):
        core,frame=provider(layer,torch,total,device)
        proof['created'].append(dict(layer=layer.index,document=layer.alias_document,total=total,
            original_static_alias_owner_retained=True,single_product_high_stats_and_pending_epilogue=True))
        return core,frame
    static.provider=mixed.global_stage._global.provider=selected
    try:yield proof;proof['failed']=False
    finally:
        assert static.provider is selected and mixed.global_stage._global.provider is selected
        static.provider=original;mixed.global_stage._global.provider=reset
        BOUND=False;proof['restored']=True
