"""Unchanged FA4 seven-FD lifecycle routed to the held pad32 worker."""
from types import FunctionType
worker=__import__('baseline32k-small-sft-fa4-pad32-worker-v1')
base=__import__('baseline32k-small-sft-fa4-local32k-controller-v1')
WORKER=worker.ENTRY
root_identity=FunctionType(base.root_identity.__code__,dict(base.root_identity.__globals__,worker=worker),'root_identity')
main=FunctionType(base.main.__code__,dict(base.main.__globals__,worker=worker,WORKER=WORKER,
    root_identity=root_identity,__file__=__file__,__doc__=__doc__),'main',base.main.__defaults__,base.main.__closure__)
if __name__=='__main__':main()
