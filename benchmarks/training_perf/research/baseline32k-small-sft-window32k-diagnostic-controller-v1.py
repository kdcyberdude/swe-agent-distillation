"""Original seven-FD bounded controller and cleanup; one current32K case."""
from types import FunctionType
worker=__import__('baseline32k-small-sft-window32k-diagnostic-worker-v1')
old=__import__('baseline32k-small-sft-window-attention-controller-v1')
WORKER=worker.ENTRY
root_identity=FunctionType(old.old.root_identity.__code__,dict(old.old.root_identity.__globals__,worker=worker),'root_identity')
edits=[("=={'full256','tail'}","=={'window32k'}"),
    ('Both actual fixture executions completed under current admission','Actual32K native/windowNone/windowS1 completeVJP captured case closed'),
    ('GPU2 matched actual full/tail global dK/dV contraction only','GPU2 actual32K local completeVJP under originalFalse flags, no qualification promotion'),
    ('4GiB operation device-memory ceiling','8GiB operation device-memory ceiling'),
    ('8GiB aggregate actual RSS','4GiB aggregate actual RSS')]
main=worker.private(old.old.main,edits,dict(worker=worker,WORKER=WORKER,root_identity=root_identity,
    __file__=__file__,__doc__=__doc__))
if __name__=='__main__':main()
