"""Fixed GPU3/head0 helper role using the qualified whole-document byte wire.

Select the otherwise spare 4090 stage after the GPU1/5 model lost throughput.
Payloads, kernels, cursors, two-slot progress and EOF/world-AVG fencing remain.
"""
from types import FunctionType

try:
    from . import large_sft_attention_helper_doc_wire as parent
except ImportError:
    import large_sft_attention_helper_doc_wire as parent

OWNER=4;HEADS={3:0}
PRELOAD=parent.PRELOAD;BACKWARD=parent.BACKWARD;EOF=parent.EOF;ECHO=parent.ECHO;ECHO_PRELOAD=parent.ECHO_PRELOAD
frame=parent.frame;shapes=parent.shapes;byte_count=parent.byte_count;method=parent.method;allocation_lock=parent.allocation_lock


def role(function,**extra):
    result=FunctionType(function.__code__,{**function.__globals__,'HEADS':HEADS,**extra},
        function.__name__,function.__defaults__,function.__closure__)
    result.__kwdefaults__=function.__kwdefaults__
    return result


class Ledger(parent.Ledger):
    __init__=role(parent.parent.Ledger.__init__)
    accept=role(parent.Ledger.accept)


class Client(parent.Client):
    __init__=role(parent.parent.Client.__init__)
    submit=role(parent.Client.submit)


class Server(parent.Server):
    __init__=role(parent.parent.Server.__init__,Ledger=Ledger)
    run=role(parent.Server.run)


groups=role(parent.parent.groups)
