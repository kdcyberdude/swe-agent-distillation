"""Independent H7/H1 attention screens retaining the original per-head math."""
import hashlib
import linecache
from types import SimpleNamespace
import textwrap

import small_sft_gradient_layout as current


def rewrite_vjp(source, heads):
    if heads not in (1,7):
        raise ValueError('Only the bounded one-head transfer split is tested')
    edits = [
        ('        length=query.shape[1]',
         f'        length=query.shape[1]\n        head_count={heads}\n        assert query.shape[2]==head_count'),
        ('        for head in range(0,8,group_heads):',
         '        for head in range(0,head_count,group_heads):\n            batch_heads=min(group_heads,head_count-head)'),
    ]
    changed = source
    for before,after in edits:
        if changed.count(before)!=1:
            raise ValueError('Exact current per-head VJP source required')
        changed = changed.replace(before,after,1)
    prefix,loop = changed.split('        for head in range',1)
    # The one scratch allocation retains the original maximum batch. Every
    # group-local shape, grid and packed view uses the actual remainder size.
    old_loop = loop
    loop = loop.replace('group_heads','batch_heads')
    loop = loop.replace('(0,head_count,batch_heads):','(0,head_count,group_heads):',1)
    loop = loop.replace('batch_heads=min(batch_heads,','batch_heads=min(group_heads,',1)
    if loop.replace('batch_heads','group_heads').replace('group_heads=min(group_heads,','batch_heads=min(group_heads,',1) != old_loop:
        raise ValueError('Partial-head batch source inverse failed')
    changed = prefix+'        for head in range'+loop
    if '_compressible_arena' in changed:
        # Allocate the maximum batch once; the final three-head group owns
        # a disjoint prefix view. Buffers never escape as returned gradients.
        for name in ('dk','dv'):
            before = f"{name}=_compressible_arena.get(torch,'{name}',(batch_heads,length,512),torch.float32,zero=True)"
            after = f"{name}=_compressible_arena.get(torch,'{name}',(group_heads,length,512),torch.float32,zero=True)[:batch_heads]"
            if changed.count(before)!=1:
                raise ValueError('Exact compressed per-group allocation required')
            changed = changed.replace(before,after,1)
    return changed


def build(torch, *, heads, arena=None):
    base = current.build(torch,column_output=False,arena=arena)
    source = rewrite_vjp(base.source,heads)
    key = __file__+':vjp:'+str(heads)+':'+str(base.proof['group_heads'])
    linecache.cache[key] = (len(source),None,source.splitlines(True),key)
    scope = dict(base.vjp.__globals__)
    closure = __import__('inspect').getclosurevars(base.vjp).nonlocals
    scope.update(closure)
    scope['group_heads'] = min(scope['group_heads'],heads)
    exec(compile(textwrap.dedent(source),key,'exec'),scope)
    vjp = scope['vjp']
    # Use the same streamed kernel, changing only the physical head stride
    # and output extents. All per-head dot/softmax instructions are unchanged.
    stream = current.load(current.HERE/'research/small_sft50_bf16_stream_forward.py','partial_head_primal')
    before = 'M:tl.constexpr,N:tl.constexpr,R:tl.constexpr):'
    after = 'M:tl.constexpr,N:tl.constexpr,R:tl.constexpr,H:tl.constexpr):'
    if stream.SOURCE.count(before)!=1 or stream.SOURCE.count('rows[:,None]*(8*512)')!=1:
        raise ValueError('Exact original streamed output indexing required')
    stream.SOURCE = stream.SOURCE.replace(before,after,1).replace('rows[:,None]*(8*512)','rows[:,None]*(H*512)',1)

    def forward(q,k,v):
        assert q.shape[2]==heads and q.shape==k.shape==v.shape
        length = q.shape[1]
        output = torch.empty((1,length,heads,512),device=q.device,dtype=torch.bfloat16)
        lse = torch.empty((1,heads,length),device=q.device,dtype=torch.float32)
        stream.kernel()[((length+63)//64,heads)](q,k,v,output,lse,length,
            *q.stride()[1:3],*k.stride()[1:3],*v.stride()[1:3],64,64,64,heads,
            num_warps=8,num_stages=1,enable_fp_fusion=False)
        return output,lse

    def backward(incoming,q,k,v,y,lse):
        return vjp(torch,incoming,q,k,v,y,lse)
    proof = dict(base.proof,heads=heads,group_heads=scope['group_heads'],remainder_group=True,
                 VJP_source_sha256=hashlib.sha256(source.encode()).hexdigest(),
                 primal_source_sha256=hashlib.sha256(stream.SOURCE.encode()).hexdigest())
    return SimpleNamespace(forward=forward,backward=backward,vjp=vjp,source=source,
                           primal_source=stream.SOURCE,proof=proof)
