"""Unchanged bounded controller, routed to the metadata-key retry."""
from types import FunctionType
worker=__import__('baseline32k-small-sft-window32k-diagnostic-worker-v2')
prior=__import__('baseline32k-small-sft-window32k-diagnostic-controller-v1')
WORKER=worker.ENTRY
root_identity=FunctionType(prior.root_identity.__code__,
    dict(prior.root_identity.__globals__,worker=worker),'root_identity')
main=FunctionType(prior.main.__code__,dict(prior.main.__globals__,worker=worker,
    WORKER=WORKER,root_identity=root_identity,__file__=__file__,__doc__=__doc__),'main')
if __name__=='__main__':main()
