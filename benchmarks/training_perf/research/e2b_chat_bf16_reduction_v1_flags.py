"""One explicit body precision permission, restored on every exit."""
from contextlib import contextmanager


@contextmanager
def disabled_bf16_reduction(flags):
    original=[getattr(owner,name) for owner,name in flags]
    if original!=[False,True,True,True] or flags[3][1]!='allow_bf16_reduced_precision_reduction':
        raise ValueError('Bind original native body flags and actual BF16 descriptor')
    owner,name=flags[3];setattr(owner,name,False)
    try:
        if [getattr(obj,key) for obj,key in flags]!=[False,True,True,False]:
            raise ValueError('Exactly one BF16 reduction permission must change')
        yield
    finally:
        active=[getattr(obj,key) for obj,key in flags]
        for (obj,key),value in zip(flags,original):setattr(obj,key,value)
        if active!=[False,True,True,False]:
            raise ValueError('Unrelated body precision flag changed during scoring')
