"""Elide only backward QK replay for exactly zero incoming query tiles.

The primal and all four credited gradient products remain full sized. The
separate dP loop must be checked in compiled control flow before GPU admission.
"""
import importlib.util
from pathlib import Path


def rewrite(source):
    before = '''    score=tl.full((BM,BN),0.,tl.float32)
    dp=tl.full((BM,BN),0.,tl.float32)
    for block in range(512//BK):
        d=block*BK+features
        q=tl.load(Q+(START+rows[:,None])*QS+head*QH+d[None,:],rows[:,None]<M,other=0)
        k=tl.load(K+cols[None,:]*KS+head*KH+d[:,None],cols[None,:]<KLEN,other=0)
        g=tl.load(G+(START+rows[:,None])*GS+head*GH+d[None,:],rows[:,None]<M,other=0)
        v=tl.load(V+cols[None,:]*VS+head*VH+d[:,None],cols[None,:]<KLEN,other=0)
        score=tl.dot(q,k,score)
        dp=tl.dot(g,v,dp)
'''
    after = '''    dp=tl.full((BM,BN),0.,tl.float32)
    active=tl.full((BM,),False,tl.int1)
    for block in range(512//BK):
        d=block*BK+features
        g=tl.load(G+(START+rows[:,None])*GS+head*GH+d[None,:],rows[:,None]<M,other=0)
        v=tl.load(V+cols[None,:]*VS+head*VH+d[:,None],cols[None,:]<KLEN,other=0)
        dp=tl.dot(g,v,dp)
        active=active | (tl.sum((g!=0).to(tl.int32),1)>0)
    score=tl.full((BM,BN),0.,tl.float32)
    if tl.sum(active.to(tl.int32),0)>0:
        for block in range(512//BK):
            d=block*BK+features
            q=tl.load(Q+(START+rows[:,None])*QS+head*QH+d[None,:],rows[:,None]<M,other=0)
            k=tl.load(K+cols[None,:]*KS+head*KH+d[:,None],cols[None,:]<KLEN,other=0)
            score=tl.dot(q,k,score)
'''
    mask = ('    p=tl.where(cols[None,:]<=START+rows[:,None],p,0.)',
            '    p=tl.where((cols[None,:]<=START+rows[:,None]) & active[:,None],p,0.)')
    edits = [(before, after), mask]
    changed = source
    for old, new in edits:
        if changed.count(old) != 1:
            raise ValueError('Exact original score packing kernel required')
        changed = changed.replace(old, new, 1)
    inverse = changed
    for old, new in reversed(edits):
        inverse = inverse.replace(new, old, 1)
    if inverse != source:
        raise ValueError('Sparse score source inverse failed')
    return changed


def module():
    path = Path(__file__).with_name('small_sft_score_attention.py')
    spec = importlib.util.spec_from_file_location('sparse_score_parent', path)
    parent = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(parent)
    parent.SOURCE = rewrite(parent.SOURCE)
    return parent


def create(torch, *, enabled=False, tile=0):
    if enabled is not True or tile not in (0, 1):
        raise ValueError('Explicit sparse score operation screen required')
    path = Path(__file__).with_name('small_sft_attention_schedule.py')
    spec = importlib.util.spec_from_file_location('sparse_score_schedule', path)
    schedule = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(schedule)
    if tile == 1:
        original = schedule.from_source

        def selected(path, name, source):
            loaded = original(path, name, source)
            if path.name == 'small_sft50_cached_scheduled_attention.py':
                original_load = loaded.load

                def score(path, name):
                    result = original_load(path, name)
                    if path.name == 'small_sft_score_attention.py':
                        result.SOURCE = rewrite(result.SOURCE)
                    return result
                loaded.load = score
            return loaded
        schedule.from_source = selected
    return schedule.create(torch, enabled=True, tile=0)
