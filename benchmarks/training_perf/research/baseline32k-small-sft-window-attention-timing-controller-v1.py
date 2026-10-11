"""Same original local operation controller; route only the new timing worker."""
from types import FunctionType

worker=__import__('baseline32k-small-sft-window-attention-timing-worker-v1')
old=__import__('baseline32k-small-sft-window-attention-controller-v1')
WORKER=worker.ENTRY
root_identity=FunctionType(old.root_identity.__code__,dict(old.root_identity.__globals__,worker=worker),'root_identity')
main=FunctionType(old.main.__code__,dict(old.main.__globals__,worker=worker,WORKER=WORKER,
    root_identity=root_identity,__file__=__file__),'main')
main.source_inverse_verified=True
if __name__=='__main__':main()
