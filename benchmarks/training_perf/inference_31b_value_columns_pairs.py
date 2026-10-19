"""Extend the exact native2D column kernel to pure pairs of five queries."""
import ast
import inspect
import textwrap
from functools import wraps
from types import FunctionType

import inference_31b_value_columns as base


def paired_selector():
    source=textwrap.dedent(inspect.getsource(base.ColumnRouter.__getitem__))
    changes=(("tuple(q.shape)==(5,32,512)","tuple(q.shape[1:])==(32,512) and q.shape[0]==5*kwargs.get('num_seqs',0)"),
        ("kwargs.get('num_seqs')==1","kwargs.get('num_seqs') in (1,2)"))
    changed=source
    for before,after in changes:
        assert changed.count(before)==1;changed=changed.replace(before,after)
    restored=changed
    for before,after in reversed(changes):restored=restored.replace(after,before)
    assert ast.dump(ast.parse(restored))==ast.dump(ast.parse(source))
    namespace=base.ColumnRouter.__getitem__.__globals__.copy()
    exec(compile(changed,'<paired-five-query-column-selector>','exec'),namespace)
    return namespace['__getitem__']


PAIRED=paired_selector()


class PairColumnRouter(base.ColumnRouter):
    def __getitem__(self,grid):return PAIRED(self,grid)


def build(native,parts=4):
    if type(parts) is not int or parts!=4:raise ValueError('Only screened four-column split')
    host=base.build(native,parts);old=host.value_columns_router
    router=PairColumnRouter(old.native,old.candidate,parts,old.dtype)
    host.__globals__['kernel_unified_attention']=router
    fallback=FunctionType(native.__code__,native.__globals__.copy(),native.__name__,native.__defaults__,native.__closure__)
    fallback.__kwdefaults__=native.__kwdefaults__
    @wraps(native)
    def forward(*args,**kwargs):
        if not args and kwargs.get('max_seqlen_q')==5:return host(**kwargs)
        forward.native_fallback_calls+=1
        return fallback(*args,**kwargs)
    forward.native_fallback_calls=0
    forward.value_columns_router=router
    forward.value_columns_host=host
    forward.native_fallback=fallback
    return forward
