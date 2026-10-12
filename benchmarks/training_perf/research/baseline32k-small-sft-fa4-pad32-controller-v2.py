"""Actual sampled compiler-cache cap2GiB; all other frozen lifecycle identical."""
from types import FunctionType
worker=__import__('baseline32k-small-sft-fa4-pad32-worker-v2')
base=__import__('baseline32k-small-sft-fa4-local32k-controller-v1')
WORKER=worker.ENTRY
CACHE_BYTES=2*2**30
root_identity=FunctionType(base.root_identity.__code__,dict(base.root_identity.__globals__,worker=worker),'root_identity')
edits=[]
for old,new,count in base.edits:
    if "cache_bytes(output/'fa4-cache')<=3*2**30" in new:
        new=new.replace("<=3*2**30","<=2*2**30").replace('compiler cache3GiB cap','compiler cache2GiB cap')
    edits.append((old,new,count))
main=worker.base.base.observer.private(base.base.main,None,edits,globals_override=dict(worker=worker,WORKER=WORKER,
    root_identity=root_identity,cache_bytes=base.cache_bytes,__file__=__file__,__doc__=__doc__))
if __name__=='__main__':main()
