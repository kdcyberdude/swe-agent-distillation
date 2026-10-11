"""Unchanged seven-FD operation controller, local8166/4GiBhost8GiBdevice."""
from pathlib import Path
from types import FunctionType

worker=__import__('baseline32k-small-sft-window-attention-worker-v1')
old=__import__('baseline32k-large-attention-fused-op-numerical-controller-v1')
WORKER=worker.ENTRY
root_identity=FunctionType(old.root_identity.__code__,dict(old.root_identity.__globals__,worker=worker),'root_identity')
edits=[("=={'full256','tail'}","=={'local8166'}"),
    ('Both actual fixture executions completed under current admission','Actual historical local fixture completed under original admission'),
    ('GPU2 matched actual full/tail global dK/dV contraction only','GPU2 historical8166 native/window local FW+VJP; no32K training claim'),
    ('4GiB operation device-memory ceiling','8GiB operation device-memory ceiling'),
    ('8GiB aggregate actual RSS','4GiB aggregate actual RSS')]
main=worker.private(old.main,edits,dict(worker=worker,WORKER=WORKER,root_identity=root_identity,
    __file__=__file__,__doc__=__doc__))
if __name__=='__main__':main()
