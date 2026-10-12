"""Original bounded single-child lifecycle; GPU0 actual SM120, all6 reserved."""
worker=__import__('baseline32k-small-sft-fa4-local32k-worker-v1')
prior=__import__('baseline32k-small-sft-window32k-diagnostic-controller-v2')
from types import FunctionType
WORKER=worker.ENTRY
def cache_bytes(directory):
    total=0
    for path in directory.rglob('*'):
        try:
            if path.is_file():total+=path.stat().st_size
        except FileNotFoundError:continue
    return total
root_identity=FunctionType(prior.root_identity.__code__,dict(prior.root_identity.__globals__,worker=worker),'root_identity')
base=prior.prior.old.old
edits=[("=={'full256','tail'}","=={'fa4-local32k'}",1),
    ("['gpus'][2]","['gpus'][0]",4),
    ("plan['GPU_UUIDs'][2]","plan['GPU_UUIDs'][0]",2),
    ('if rank==2 else set()','if rank==0 else set()',1),
    ("receipt['physical_gpu']==2","receipt['physical_gpu']==0",1),
    ('peak_incremental_GPU2_MiB','peak_incremental_GPU0_MiB',1),
    ('4GiB operation device-memory ceiling','8GiB operation device-memory ceiling',1),
    ('8GiB aggregate actual RSS','8GiB aggregate actual RSS for FA4 compilation',1),
    ('GPU2 matched actual full/tail global dK/dV contraction only',
     'GPU0 actualSM120 current32212 local native/FA4 FW/dQ/dK/dV with FP32 reference, no training/timing qualification',1),
    ('                peak_rss=max(peak_rss,rss)',
     "                worker.require(cache_bytes(output/'fa4-cache')<=3*2**30,'Owned FA4 compiler cache3GiB cap')\n                peak_rss=max(peak_rss,rss)",1)]
main=worker.observer.private(base.main,None,edits,globals_override=dict(worker=worker,WORKER=WORKER,
    root_identity=root_identity,cache_bytes=cache_bytes,__file__=__file__,__doc__=__doc__))
if __name__=='__main__':main()
