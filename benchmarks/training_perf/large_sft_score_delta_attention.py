"""Native-statistics reuse and score-derived global VJP packing experiment."""
import inspect
from types import FunctionType,SimpleNamespace

try:
    from . import large_sft_async_cache_run as upstream
    from . import large_sft_local_launch_tuned as local
    from . import large_sft_native_softmax_attention as forward
    from . import large_sft_native_softmax_stats as exporter
    from . import large_sft_native_backward_kv_attention as backward
    from . import large_sft_score_delta_pack as fused
    from . import large_sft_softmax_stats_cache as ownership
except ImportError:
    import large_sft_async_cache_run as upstream
    import large_sft_local_launch_tuned as local
    import large_sft_native_softmax_attention as forward
    import large_sft_native_softmax_stats as exporter
    import large_sft_native_backward_kv_attention as backward
    import large_sft_score_delta_pack as fused
    import large_sft_softmax_stats_cache as ownership

LENGTHS = backward.LENGTHS
STATES = {}
WARM = []


def state(torch):
    active = upstream.cache.ACTIVE
    assert active is not None
    index,rank = active.objective,active.rank
    if index not in STATES:
        pair = next(pair for pair in ((2,0),(3,1),(4,5)) if rank in pair)
        other = pair[1] if rank == pair[0] else pair[0]
        # Natural document lengths are fixed by the unchanged training plan.
        lengths = (32140,32101,32212,32142,32078,32157)
        assert active.tokens == lengths[rank]
        STATES[index] = ownership.State(torch,active.weights.cursor,active.tokens,
            (1,2,3) if rank == pair[0] else (0,1,2,3),lengths[other])
        WARM.append(dict(objective=index,global_forward_calls_checked=0,global_forward_elements_checked=0,
            joint_calls=0,warm_joint_calls_checked=0,warm_joint_elements_checked=0))
    current = STATES[index]
    assert current.cursor is active.weights.cursor
    return current,WARM[index]


def create(torch,*,enabled=False):
    assert enabled is True
    core = local.create(torch,enabled=True)
    control = local.forward.current.create(torch,enabled=True)
    artifacts = forward.ARTIFACTS
    backend = exporter.bind(torch,str(artifacts/'research_sources/SoftMax.cu'),
        str(artifacts/'research_sources/pytorch-LICENSE'),str(artifacts/'native_softmax_stats_build_v1'))
    def bind(*args):
        def pack(logits,start,length,debug):
            high,low,p,statistics = backend.pack(logits,start,length,debug)
            state(torch)[0].export(statistics,start,length)
            return high,low,p
        return SimpleNamespace(pack=pack)
    factory = FunctionType(forward.create.__code__,{**vars(forward),'fused':SimpleNamespace(bind=bind)},'create')
    global_forward = factory(torch,enabled=True).forward
    original = core.forward
    def call(q,k,v,window):
        if window is not None:return original(q,k,v,window)
        result = global_forward(q,k,v,window)
        _,row = state(torch)
        if row['objective'] == 0:
            expected = control.forward(q,k,v,window)
            assert torch.equal(result.view(torch.int16),expected.view(torch.int16)), 'Warm global forward bytes differ'
            row['global_forward_calls_checked'] += 1
            row['global_forward_elements_checked'] += result.numel()
        return result
    core.forward = call
    return core


SEAMS = (
    ('            if fused_probability:\n                ph,pl,p = _native_probability(p,start,length)\n',
     '            statistics = _statistics(start,length) if fused_probability else None\n'
     '            if statistics is not None:\n                pass  # Keep raw scores until dP is ready.\n'
     '            elif fused_probability:\n                ph,pl,p = _native_probability(p,start,length)\n'),
    ('            delta = _native_delta(p,dp) if window is None and nkeys >= 12288 else (p * dp).sum(-1, keepdim=True)\n'
     '            dh, dl = _fused_pack(torch, p, dp, delta, start == 0, packing_ledger)\n',
     '            if statistics is not None:\n'
     '                delta,ph,pl,dh,dl = _joint(p,dp,statistics,start,length)\n'
     '            else:\n'
     '                delta = _native_delta(p,dp) if window is None and nkeys >= 12288 else (p * dp).sum(-1, keepdim=True)\n'
     '                dh, dl = _fused_pack(torch, p, dp, delta, start == 0, packing_ledger)\n'))


def source():
    original = backward.source()
    changed = original
    for before,after in SEAMS:
        assert changed.count(before) == 1
        changed = changed.replace(before,after)
    inverse = changed
    for before,after in reversed(SEAMS):inverse = inverse.replace(after,before)
    assert inverse == original, 'All native GEMMs, order, KV epilogues and peer fallback preserved'
    return changed


def compute(torch,core):
    original,stats,empty_fill = backward.compute(torch,core)
    backend = fused.bind(torch,str(forward.ARTIFACTS/'score_delta_pack_build_v1'))
    native = exporter.parent.bind(torch,str(forward.ARTIFACTS/'research_sources/SoftMax.cu'),
        str(forward.ARTIFACTS/'research_sources/pytorch-LICENSE'),str(forward.ARTIFACTS/'native_softmax_build_v2'))
    delta = fused.parent.bind(torch,str(forward.ARTIFACTS/'native_delta_build_v2'))
    def take(start,length):return state(torch)[0].take(start,length)
    def joint(scores,dp,statistics,start,length):
        _,row = state(torch)
        reduced = backend.delta(scores,dp,statistics,start,length)
        result = backend.pack(scores,dp,statistics,reduced,start,length,False)[:4]
        row['joint_calls'] += 1
        if row['objective'] == 0:
            ph,pl,p = native.pack(scores,start,length,True)
            expected_delta = delta.delta(p,dp)
            dh,dl = original.__globals__['_fused_pack'](torch,p,dp,expected_delta,False,None)
            assert torch.equal(reduced.view(torch.int32),expected_delta.view(torch.int32)), 'Warm delta bytes differ'
            for actual,expected in zip(result,(ph,pl,dh,dl)):
                assert torch.equal(actual.view(torch.int16),expected.view(torch.int16)), 'Warm joint P/dS pack bytes differ'
            row['warm_joint_calls_checked'] += 1
            row['warm_joint_elements_checked'] += sum(v.numel() for v in result)+reduced.numel()
        return (reduced,*result)
    namespace = {**original.__globals__,'_statistics':take,'_joint':joint}
    exec(compile(source(),__file__+':native_inverse','exec'),namespace)
    operation = namespace['_compute']
    def scoped(*args,**kwargs):
        q,k = args[1:3]
        current,_ = state(torch)
        with current.compute(q.shape[2],k.shape[1]):return operation(*args,**kwargs)
    scoped = FunctionType(scoped.__code__,{**scoped.__globals__,'_empty_fill':empty_fill},
        'scoped',scoped.__defaults__,scoped.__closure__)
    return scoped,stats,empty_fill


def finish():
    assert set(STATES) == {0,1,2} and len(WARM) == 3
    for index,current in STATES.items():
        current.finish()
        expected = 10*ownership.planes(current.total)*len(current.owned_heads)
        assert current.stored == current.consumed == WARM[index]['joint_calls'] == expected
        assert current.duplicates == (expected if index == 0 else 0)
        assert current.peak_bytes <= 54*2**20
        remote = 0 if len(current.owned_heads) == 3 else 10*ownership.planes(current.peer_total)
        assert current.peer_fallbacks == remote
        assert WARM[index]['warm_joint_calls_checked'] == (expected if index == 0 else 0)
        assert WARM[index]['global_forward_calls_checked'] == (20 if index == 0 else 0)


def reports():return [dict(objective=i,**current.report(),**{k:v for k,v in WARM[i].items() if k!='objective'})
    for i,current in STATES.items()]
