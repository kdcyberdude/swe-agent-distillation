"""Compute zero-gradient row flags once with delta, retaining every VJP product."""
from functools import lru_cache
import inspect
import linecache

try:
    from . import small_sft_gradient_layout as parent
except ImportError:
    import small_sft_gradient_layout as parent


def replace(source, edits):
    changed = source
    for before, after in edits:
        if changed.count(before) != 1:
            raise ValueError('Exact current activity source required')
        changed = changed.replace(before, after, 1)
    inverse = changed
    for before, after in reversed(edits):
        inverse = inverse.replace(after, before, 1)
    if inverse != source:
        raise ValueError('Activity source inverse failed')
    return changed


def delta_source(source):
    return replace(source, [
        ('def delta(O,G,DELTA,N:tl.constexpr,', 'def delta(O,G,DELTA,ACTIVE,N:tl.constexpr,'),
        ('    tl.store(DELTA+h*N+rows,tl.sum(o*g,1),rows<N)',
         '    tl.store(DELTA+h*N+rows,tl.sum(o*g,1),rows<N)\n'
         '    tl.store(ACTIVE+h*N+rows,tl.sum((g!=0).to(tl.int32),1)>0,rows<N)'),
    ])


def pack_source(source):
    return replace(source, [
        ('LSE,DELTA,P,DS,N:tl.constexpr,', 'LSE,DELTA,P,DS,ACTIVE,N:tl.constexpr,'),
        ('    active=tl.full((BM,),False,tl.int1)',
         '    active=tl.load(ACTIVE+head*N+START+rows,rows<M,other=0)!=0'),
        ('        dp=tl.dot(g,v,dp)\n'
         '        active=active | (tl.sum((g!=0).to(tl.int32),1)>0)',
         '        dp=tl.dot(g,v,dp)'),
    ])


def factory(function):
    source = replace(inspect.getsource(function), [
        ('            delta=torch.empty((group_heads,length),device=query.device,dtype=torch.float32)',
         '            delta=torch.empty((group_heads,length),device=query.device,dtype=torch.float32)\n'
         '            active=torch.empty((group_heads,length),device=query.device,dtype=torch.uint8)'),
        ('(og,gg,delta,length,', '(og,gg,delta,active,length,'),
        ('qg,kg,vg,gg,local_lse,delta,p,ds,length,',
         'qg,kg,vg,gg,local_lse,delta,p,ds,active,length,'),
        ('del dk,dv,delta', 'del dk,dv,delta,active'),
    ])
    name = __file__+':factory'
    linecache.cache[name] = (len(source),None,source.splitlines(True),name)
    scope = dict(function.__globals__)
    exec(compile(source,name,'exec'),scope)
    return scope[function.__name__]


@lru_cache(maxsize=1)
def owned_build():
    source = replace(inspect.getsource(parent.build), [
        ('                result = original_load(path, name)',
         '                result = original_load(path, name)\n'
         "                if path.name == 'small_sft_bmm_attention.py':\n"
         '                    result.KERNELS = _activity_delta(result.KERNELS)'),
        ('                    result.SOURCE = sparse.rewrite(result.SOURCE)',
         '                    result.SOURCE = _activity_pack(sparse.rewrite(result.SOURCE))\n'
         '                    result.create = _activity_factory(result.create)'),
    ])
    name = __file__+':build'
    linecache.cache[name] = (len(source),None,source.splitlines(True),name)
    scope = {**vars(parent),'_activity_delta':delta_source,
             '_activity_pack':pack_source,'_activity_factory':factory}
    exec(compile(source,name,'exec'),scope)
    return scope['build']


def build(torch, *, arena=None, register=False):
    result = owned_build()(torch,column_output=False,arena=arena,register=register)
    result.proof['activity_prepass'] = True
    return result
