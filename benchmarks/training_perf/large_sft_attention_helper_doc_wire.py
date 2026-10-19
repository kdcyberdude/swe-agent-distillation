"""Coalesce helper KV preload at the completed document boundary.

Owner must join all preload ACKs before any backward can retire aliased KV
pages. Native KV ownership still prevents other document writes from reusing
those pages. No delayed raw-alias read is permitted after that join boundary.
Backward packets, kernels, progress streams and EOF fencing stay unchanged.
"""
import inspect
import textwrap
from types import FunctionType

try:
    from . import large_sft_attention_helper_wire as parent
except ImportError:
    import large_sft_attention_helper_wire as parent

OWNER=parent.OWNER;HEADS=parent.HEADS
PRELOAD=parent.PRELOAD;BACKWARD=parent.BACKWARD;EOF=parent.EOF;ECHO=parent.ECHO
ECHO_PRELOAD=4
frame=parent.frame;byte_count=parent.byte_count;allocation_lock=parent.allocation_lock;groups=parent.groups


def shapes(header,reply=False):
    _,op,_,_,_,_,_,total,start,end=header
    if op==ECHO_PRELOAD or op==PRELOAD:
        assert start==0 and end==total,'Whole KV preload only at completed document'
        check=list(header);check[1]=PRELOAD;check[-1]=min(1024,total)
        parent.shapes(check,reply)
        shape=(1,1,total,512)
        return () if reply and op==PRELOAD else (shape,shape)
    return parent.shapes(header,reply)


def method(original,changes=(),**namespace):
    source=textwrap.dedent(inspect.getsource(original));changed=source
    for before,after in changes:
        assert changed.count(before)==1,before
        changed=changed.replace(before,after,1)
    restored=changed
    for before,after in reversed(changes):restored=restored.replace(after,before,1)
    assert restored==source
    scope={**original.__globals__,**namespace};exec(compile(changed,__file__+':'+original.__name__,'exec'),scope)
    return scope[original.__name__]


class Ledger(parent.Ledger):
    accept=method(parent.Ledger.accept,[('elif op==ECHO:','elif op in (ECHO,ECHO_PRELOAD):')],
        shapes=shapes,ECHO_PRELOAD=ECHO_PRELOAD)


class Client(parent.Client):
    submit=FunctionType(parent.Client.submit.__code__,{**parent.Client.submit.__globals__,'shapes':shapes},
        'submit',parent.Client.submit.__defaults__,parent.Client.submit.__closure__)
    submit.__kwdefaults__=parent.Client.submit.__kwdefaults__


class Server(parent.Server):
    __init__=FunctionType(parent.Server.__init__.__code__,{**parent.Server.__init__.__globals__,'Ledger':Ledger},'__init__')
    run=method(parent.Server.run,[('elif op==ECHO:result=values','elif op in (ECHO,ECHO_PRELOAD):result=values')],
        shapes=shapes,ECHO_PRELOAD=ECHO_PRELOAD)
