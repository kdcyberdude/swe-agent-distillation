"""Unchanged FA2 lifecycle with new immutable worker and admission paths."""
from types import FunctionType
worker = __import__('baseline32k-small-sft-fa2-local32k-worker-v2')
previous = __import__('baseline32k-small-sft-fa2-local32k-controller-v1')
WORKER = worker.ENTRY
root_identity = FunctionType(previous.root_identity.__code__,
    dict(previous.root_identity.__globals__, worker=worker), 'root_identity')
main = FunctionType(previous.main.__code__,
    dict(previous.main.__globals__, worker=worker, WORKER=WORKER,
         root_identity=root_identity, __file__=__file__, __doc__=__doc__), 'main')
if __name__ == '__main__':
    main()
