"""Replay native-order attention forward per KV group, plus global VJP replay.

Independent head geometry and query visitation change in the private source.
Largest query/key planes run first to bound captured allocator fragmentation.
Native tiles, masks, probability decomposition and matrix expressions remain.
"""
import inspect

try:
    from . import large_sft_graph_attention as backward
    from . import large_sft_native_pack_forward as native
    from . import large_sft_batched_attention as lifecycle
except ImportError:
    import large_sft_graph_attention as backward
    import large_sft_native_pack_forward as native
    import large_sft_batched_attention as lifecycle

LENGTHS = backward.LENGTHS
SEAMS = (
    ('q.shape[1] != 32','q.shape[1] not in (2,8)',1),
    ('(16,2) if window == 1024 and dim == 256 else (4,8) if window is None and dim == 512',
     '(1,2) if window == 1024 and dim == 256 and q.shape[1] == 2 else (1,8) if window is None and dim == 512 and q.shape[1] == 8',1),
    ('(1,total,32,dim)','(1,total,q.shape[1],dim)',1),
    ('for start,end,kstart in blocks(total,window):',
     'for start,end,kstart in blocks(total,window,reverse=True):',1),
    ('range(0,32,groups)','range(0,q.shape[1],groups)',2))


def one_kv_source(source):
    original = source
    for before,after,count in SEAMS:
        assert source.count(before) == count,(before,source.count(before))
        source = source.replace(before,after,count)
    inverse = source
    for before,after,count in reversed(SEAMS):
        inverse = inverse.replace(after,before,count)
    assert inverse == original
    return source


def one_kv_forward(torch):
    factory = inspect.getsource(native.create)
    before = 'exec(compile(transform(core),'
    after = 'exec(compile(_one_kv_source(transform(core)),'
    assert factory.count(before) == 1
    namespace = {**vars(native),'_one_kv_source':one_kv_source}
    exec(compile(factory.replace(before,after,1),__file__+':one_kv_factory','exec'),namespace)
    return namespace['create'](torch,enabled=True).forward


def partitioned_forward(torch,operation,q,k,v):
    groups = q.shape[1] // k.shape[1]
    output = torch.empty((1,q.shape[2],q.shape[1],q.shape[3]),device=q.device,dtype=q.dtype)
    for head in range(k.shape[1]):
        first,last = head*groups,(head+1)*groups
        output[:,:,first:last].copy_(operation(q[:,first:last],k[:,head:head+1],v[:,head:head+1]))
    return output


def create(torch,*,enabled=False):
    if enabled is not True:
        raise ValueError('Explicit native forward CUDA-graph experiment required')
    core = backward.create(torch,enabled=True)
    single = one_kv_forward(torch)
    engines = {}
    stats = {}
    def forward(q,k,v,window):
        core.validate(q,k,v,window=window)
        with lifecycle._empty_fill(torch,core.flags),torch.no_grad():
            if window not in engines:
                def compute(_torch,query,key,value,_window,ignored,_kind=window):
                    return (single(query,key,value,_kind),)
                replay = backward.Replay(torch,compute)
                placeholder = torch.zeros(1,device=q.device,dtype=q.dtype)
                engines[window] = (replay,placeholder)
                stats['global' if window is None else 'local'] = replay.stats
            replay,placeholder = engines[window]
            return partitioned_forward(torch,lambda a,b,c:replay(a,b,c,placeholder)[0],q,k,v)
    core.current_eager_forward = core.forward
    core.forward = forward
    core.forward_graph_stats = stats
    core.candidate_arithmetic += '; native-order per-KV forward CUDA replay with original query tiles and separate-rounding pack'
    return core
