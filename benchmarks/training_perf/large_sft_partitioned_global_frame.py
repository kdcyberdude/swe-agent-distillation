"""Partition global token backward into KV0 and KV1..3 on one device.

Keep native forward, query256 contractions and per-head FP32 accumulation.
KV0 uses the existing native probability fallback; the other heads retain
their original cached statistics and persistent P/dS operation. No transport.
"""
try:
    from . import large_sft_global_native_pack_layer as parent
except ImportError:
    import large_sft_global_native_pack_layer as parent


def split_step(torch,local,helper):
    ledger=dict(calls=0,tokens=0,helper_KV_heads=1,local_KV_heads=3,query_heads_per_KV=8)
    def operation(torch,q,k,v,window,incoming=None,*,_state,_start,_end):
        assert window is None and incoming is not None and _state is not None
        assert q.shape[1]==32 and k.shape[1]==v.shape[1]==4 and incoming.shape[2]==32
        assert q.shape[-1]==k.shape[-1]==v.shape[-1]==incoming.shape[-1]==512
        assert q.shape[2]==incoming.shape[1]==_end-_start
        assert len(_state)==2 and all(x.shape==k.shape and x.dtype==torch.float32 for x in _state)
        # Each KV head has disjoint outputs/accumulators. Within each head,
        # both operations retain the original reverse query256 traversal.
        remote=helper(torch,q[:,:8],k[:,:1],v[:,:1],None,incoming[:,:,:8],
            _state=tuple(x[:,:1] for x in _state),_start=_start,_end=_end)
        own=local(torch,q[:,8:],k[:,1:],v[:,1:],None,incoming[:,:,8:],
            _state=tuple(x[:,1:] for x in _state),_start=_start,_end=_end)
        result=tuple(torch.cat((a,b),dim=1) for a,b in zip(remote,own))
        assert [tuple(x.shape) for x in result]==[tuple(q.shape),(1,4,_end-_start,512),(1,4,_end-_start,512)]
        ledger['calls']+=1;ledger['tokens']+=_end-_start
        return result
    operation.ledger=ledger
    return operation


SEAMS=(
    ('    control,stream=state(),state()\n',
     '    control=state()\n'
     '    stream=current.ownership.State(torch,cursor,total,(1,2,3),32140)\n'),
    ('    native,_,_=current.backward.compute(torch,core)\n',
     '    native,_,_=current.backward.compute(torch,core)\n'
     '    fallback_step=attention.compile_step(current.backward.source(),native.__globals__)\n'
     '    step=_partition_step(torch,step,fallback_step)\n'
     '    layer.partitioned_step=step\n'),
    ('self.context=stream.compute(total,4);self.context.__enter__()',
     'self.context=stream.compute(total,3);self.context.__enter__()'),
)


def source():
    original=parent.provider_source();changed=original
    for before,after in SEAMS:
        assert changed.count(before)==1 and after not in changed
        changed=changed.replace(before,after,1)
    inverse=changed
    for before,after in reversed(SEAMS):inverse=inverse.replace(after,before,1)
    assert inverse==original,'Native forward/control and per-KV arithmetic source inverse'
    return changed


_scope={**parent._scope,'_partition_step':split_step}
exec(compile(source(),__file__+':three_head_statistics_and_native_helper','exec'),_scope)
provider=_scope['provider']
