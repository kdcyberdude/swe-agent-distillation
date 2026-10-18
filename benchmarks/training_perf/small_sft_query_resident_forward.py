"""Load full BF16 query tiles once; compile-only D512 resource hypothesis."""
from functools import lru_cache

try:
    from . import small_sft_forward_resources as parent
except ImportError:
    import small_sft_forward_resources as parent

native = parent.native
EDITS = [
    ('    maximum=tl.full((M,),-float(\'inf\'),tl.float32)',
     '    resident_query=tl.load(Q+rows[:,None]*QS+head*QH+all_features[None,:],rows[:,None]<T,other=0)\n'
     '    maximum=tl.full((M,),-float(\'inf\'),tl.float32)'),
    ('''        for part in range(512//R):
            d=part*R+feature
            q=tl.load(Q+rows[:,None]*QS+head*QH+d[None,:],rows[:,None]<T,other=0)
            k=tl.load(K+keys[None,:]*KS+head*KH+d[:,None],keys[None,:]<T,other=0)
            score=tl.dot(q,k,score)''',
     '''        key=tl.load(K+keys[None,:]*KS+head*KH+all_features[:,None],keys[None,:]<T,other=0)
        score=tl.dot(resident_query,key,score)'''),
    ('    feature=tl.arange(0,R)\n    all_features=tl.arange(0,512)',
     '    all_features=tl.arange(0,512)'),
]


def rewrite(source):
    changed = source
    for before,after in EDITS:
        if changed.count(before) != 1:
            raise ValueError('Exact original streamed BF16/F32 primal required')
        changed = changed.replace(before,after,1)
    restored = changed
    for before,after in reversed(EDITS):
        restored = restored.replace(after,before,1)
    if restored != source:
        raise ValueError('Retained-query source inverse failed')
    return changed


def source():
    return rewrite(native().SOURCE)


@lru_cache(maxsize=1)
def module():
    result = native()
    result.SOURCE = rewrite(result.SOURCE)
    return result


def kernel():
    return module().kernel()


def forward(torch,q,k,v):
    return module().forward(torch,q,k,v,tile=64,columns=32,warps=8)
